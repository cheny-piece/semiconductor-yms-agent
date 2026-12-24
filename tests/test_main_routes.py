from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx

from app.config import BASE_DIR, get_settings
from app.db.sqlite_store import YmsSqliteStore
import app.main as main_mod
from app.main import app


def test_health_degraded_favicon_and_index_serving(tmp_path, monkeypatch) -> None:
    client = TestClient(app)

    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "image/svg+xml" in fav.headers["content-type"]

    if (BASE_DIR / "frontend" / "dist" / "index.html").exists():
        root = client.get("/")
        assert root.status_code == 200
        assert "text/html" in root.headers["content-type"]

    # Degraded health when ONNX / DuckDB / SQLite fails
    bad_cfg = replace(
        get_settings(),
        onnx_model_path=tmp_path / "missing.onnx",
        duckdb_path=tmp_path / "missing.duckdb",
        sqlite_path=tmp_path / "health_degraded.db",
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: bad_cfg)
    monkeypatch.setattr(
        main_mod.WaferOnnxClassifier,
        "get_instance",
        classmethod(lambda _cls, _cfg=None: (_ for _ in ()).throw(FileNotFoundError("no onnx"))),
    )
    degraded = client.get("/health")
    assert degraded.status_code == 200
    body = degraded.json()
    assert body["status"] == "degraded"
    assert body["onnx_ready"] is False


def test_stream_analysis_error_paths_and_report_review_case_boundaries(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "main_routes.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(get_settings(), sqlite_path=db_path, deepseek_api_key="")
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)

    client = TestClient(app)

    # Stream validation boundaries: missing both fields -> 400; missing wafer -> 404
    assert client.post("/api/yms/analyses/stream", json={}).status_code == 400
    assert client.post("/api/yms/analyses/stream", json={"wafer_id": "WAFER-404"}).status_code == 404

    # Unexpected stream exception yields structured SSE error event
    async def _boom_stream(**_kwargs):
        raise RuntimeError("simulated stream crash")
        yield  # pragma: no cover

    monkeypatch.setattr(main_mod, "stream_yms_analysis", _boom_stream)
    with client.stream("POST", "/api/yms/analyses/stream", json={"wafer_id": "LOT-202612-01-W01"}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: error" in body
    assert "simulated stream crash" in body

    # Seed one analysis with unsafe chars in ID to check report.md filename sanitization + status filters
    sdb.save_analysis(
        analysis_id="YMS:BAD@1",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.0,
        status="pending_review",
        report={"defect_pattern": "Edge-Ring", "executive_summary": "summary"},
        trace=[],
        usage={},
    )
    assert len(client.get("/api/yms/analyses?status=pending_review").json()["analyses"]) == 1
    assert len(client.get("/api/yms/analyses?status=confirmed").json()["analyses"]) == 0
    assert len(client.get("/api/yms/analyses?status=unknown_filter").json()["analyses"]) == 1

    # Review 404 + ValueError 422
    assert client.post("/api/yms/analyses/MISSING/review", json={"decision": "confirmed"}).status_code == 404
    monkeypatch.setattr(sdb, "submit_review", lambda **_kw: (_ for _ in ()).throw(ValueError("bad review state")))
    assert client.post("/api/yms/analyses/YMS:BAD@1/review", json={"decision": "confirmed"}).status_code == 422

    # Report 404 + sanitized Content-Disposition
    assert client.get("/api/yms/analyses/MISSING/report.md").status_code == 404
    md_resp = client.get("/api/yms/analyses/YMS:BAD@1/report.md")
    assert md_resp.status_code == 200
    assert 'filename="YMS_BAD_1_8D_report.md"' in md_resp.headers["content-disposition"]

    # Cases filter & revoke/restore 404
    assert client.get("/api/yms/cases?status=revoked").status_code == 200
    assert client.get("/api/yms/cases?status=weird").status_code == 200
    assert client.post("/api/yms/cases/CASE-404/revoke", json={"reason": "test"}).status_code == 404
    assert client.post("/api/yms/cases/CASE-404/restore").status_code == 404


def test_hub_fdc_cases_error_branches_and_benchmarks_resilience(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "hub_fdc_err.db"
    sdb = YmsSqliteStore(db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="adm-key",
            sqlite_path=db_path,
        ),
    )

    mode = "network_error"

    class _MockResp:
        def __init__(self, status_code: int, payload=None, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text

        def json(self):
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, **kwargs):
            if mode == "network_error":
                raise httpx.ConnectError("upstream down")
            if mode == "list_500":
                return _MockResp(500, text="server error")
            return _MockResp(200, payload=[{"chunk_id": "case-other", "title": "other"}])

        async def post(self, url: str, **kwargs):
            if mode == "restore_net_err":
                raise httpx.ReadTimeout("timeout")
            return _MockResp(500, text="restore failed")

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    client = TestClient(app)

    # /api/hub/fdc/cases degrades to empty active list when FDC is down
    cases_down = client.get("/api/hub/fdc/cases")
    assert cases_down.status_code == 200
    assert cases_down.json()["active"] == []

    # Revoke error paths: network error -> 502; list != 200 -> 502; missing chunk -> 404
    assert client.post("/api/hub/fdc/cases/case-1/revoke", json={"reason": "x"}).status_code == 502
    mode = "list_500"
    assert client.post("/api/hub/fdc/cases/case-1/revoke", json={"reason": "x"}).status_code == 502
    mode = "list_missing"
    assert client.post("/api/hub/fdc/cases/case-1/revoke", json={"reason": "x"}).status_code == 404

    # Restore error paths: not in archive -> 404; upstream 500 -> 500; network timeout -> 502
    assert client.post("/api/hub/fdc/cases/case-404/restore").status_code == 404
    sdb.archive_fdc_case(chunk_id="case-arch-1", title="T", subsystem="rf_match", body="B", reason="test")
    assert client.post("/api/hub/fdc/cases/case-arch-1/restore").status_code == 500
    mode = "restore_net_err"
    assert client.post("/api/hub/fdc/cases/case-arch-1/restore").status_code == 502

    # Benchmarks missing/corrupt JSON handling
    fake_base = tmp_path / "fake_base"
    (fake_base / "reports").mkdir(parents=True)
    (fake_base / "reports" / "eval_vision_ablation.json").write_text("{corrupt-json", encoding="utf-8")
    monkeypatch.setattr("app.config.BASE_DIR", fake_base)
    bench = client.get("/api/hub/benchmarks")
    assert bench.status_code == 200
    assert bench.json()["vision"] is None
    assert bench.json()["commonality"] is None


def test_followup_compaction_empty_choices_and_fdc_proxy_hygiene_and_sse(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "followup_proxy.db"
    sdb = YmsSqliteStore(db_path)
    big_rows = [{"wafer_id": f"W-{i}", "note": "N" * 400} for i in range(10)]
    sdb.save_analysis(
        analysis_id="YMS-COMPACT-1",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="vlm_reviewed",
        final_pattern="Edge-Ring",
        yield_pct=77.5,
        status="pending_review",
        report={"defect_pattern": "Edge-Ring", "executive_summary": "S" * 1200},
        trace=[
            {"node": "ingest_and_classify", "data": {"top1_label": "Edge-Ring", "top1_prob": 0.8}},
            {"node": "vlm_review", "data": {"route": "vlm_reviewed", "final_label": "Edge-Ring"}},
            {"node": "commonality_engine", "data": {"total_wafers": 25, "suspects": [{"tool_id": "ETCH-03"}]}},
            {
                "node": "tool_call",
                "data": {
                    "tool": "search_yms_knowledge",
                    "arguments": {},
                    "result": {
                        "ok": True,
                        "documents": [
                            {
                                "evidence_id": f"KB-0{i}",
                                "defect_type": "Edge-Ring",
                                "title": f"T{i}",
                                "mechanism": "M" * 400,
                                "wat_signature": "vt",
                                "recommended_actions": ["a1", "a2", "a3"],
                            }
                            for i in range(4)
                        ],
                    },
                },
            },
            {
                "node": "tool_call",
                "data": {
                    "tool": "run_readonly_sql",
                    "arguments": {"sql": "SELECT * FROM v_wafer_summary"},
                    "result": {"ok": True, "rows": big_rows, "sparklines": [1, 2, 3]},
                },
            },
        ],
        usage={},
    )
    rec = sdb.get_analysis("YMS-COMPACT-1")
    assert rec is not None
    compacted = json.loads(main_mod._build_followup_context(rec, max_chars=2600))
    tool_evs = compacted["evidence_trace"]["tool_evidences"]
    assert len(tool_evs[0]["result"]["documents"]) == 3
    assert len(tool_evs[1]["result"]["rows"]) == 1
    assert "sparklines" not in tool_evs[1]["result"]

    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            deepseek_api_key="test-key",
            deepseek_base_url="https://example.invalid/v1",
            deepseek_model="deepseek-chat",
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="",
            sqlite_path=db_path,
        ),
    )

    seen_urls: list[str] = []
    proxy_mode = "normal"

    class _FakeResp:
        def __init__(self, status_code: int, payload=None) -> None:
            self.status_code = status_code
            self._payload = payload
            self.headers = {"content-type": "application/json"}
            self.content = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else b""

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return self._payload

    class _FakeStreamResp:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_bytes(self):
            if proxy_mode == "stream_boom":
                raise RuntimeError("broken pipe")
            yield b'data: {"stage":"done"}\n\n'

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return _FakeResp(200, {"choices": []})

        async def request(self, method: str, url: str, headers=None, content=None):
            seen_urls.append(url)
            if proxy_mode == "proxy_timeout":
                raise httpx.ReadTimeout("fdc proxy timeout")
            if "api/alarms" in url:
                return _FakeResp(
                    200,
                    [
                        {"wafer_id": "w1", "score": 1},
                        {"wafer_id": "w1", "score": 1},
                        {"wafer_id": "w2", "score": 2},
                    ],
                )
            if "api/wafers/" in url:
                return _FakeResp(
                    200,
                    {
                        "plot_series": {"Pressure": [{"time": 3.0}, {"time": 1.0}]},
                        "series": [{"time": 5.0}, {"time": 2.0}],
                    },
                )
            return _FakeResp(200, [])

        def stream(self, method: str, url: str, headers=None, content=None):
            return _FakeStreamResp()

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    client = TestClient(app)

    # Empty LLM choices degrades gracefully
    fu_empty = client.post("/api/yms/analyses/YMS-COMPACT-1/followup", json={"question": "总结一下"})
    assert fu_empty.status_code == 200
    assert fu_empty.json()["fallback"] is True
    assert "空响应" in fu_empty.json()["answer"]

    # /fdc-proxy query injection, alarm deduplication, and waveform time-sorting
    cases_no_q = client.get("/fdc-proxy/api/knowledge/cases")
    assert cases_no_q.status_code == 200
    assert seen_urls[-1].endswith("/api/knowledge/cases?q=")

    cases_with_param = client.get("/fdc-proxy/api/knowledge/cases?limit=5")
    assert cases_with_param.status_code == 200
    assert seen_urls[-1].endswith("/api/knowledge/cases?limit=5&q=")

    alarms = client.get("/fdc-proxy/api/alarms").json()
    assert [a["wafer_id"] for a in alarms] == ["w1", "w2"]

    wafer = client.get("/fdc-proxy/api/wafers/l3120").json()
    assert [p["time"] for p in wafer["plot_series"]["Pressure"]] == [1.0, 3.0]
    assert [p["time"] for p in wafer["series"]] == [2.0, 5.0]

    # /fdc-proxy SSE happy stream + exception fallback
    sse_ok = client.post("/fdc-proxy/api/analyses/stream", json={"wafer_id": "l3120"})
    assert sse_ok.status_code == 200
    assert '"stage":"done"' in sse_ok.text

    proxy_mode = "stream_boom"
    sse_err = client.post("/fdc-proxy/api/analyses/stream", json={"wafer_id": "l3120"})
    assert sse_err.status_code == 200
    assert '"stage": "error"' in sse_err.text

    proxy_mode = "proxy_timeout"
    assert client.get("/fdc-proxy/api/alarms").status_code == 504
