from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

import app.main as main_mod
from app.db.sqlite_store import YmsSqliteStore
from app.main import app
from app.vision.features import parse_wafer_csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_SRC = PROJECT_ROOT / "frontend" / "src"


def _find_node() -> str | None:
    return shutil.which("node") or (
        r"E:\Nodejs\node.EXE" if Path(r"E:\Nodejs\node.EXE").exists() else None
    )


def _run_parse_wafer_csv_local(csv_text: str, max_dim: int = 128) -> dict | None:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "waferCsv.js").resolve().as_uri()
    script = (
        f"import {{ parseWaferCsvLocal }} from '{util_url}';"
        "const input = JSON.parse(process.argv[1]);"
        "const maxDim = Number(process.argv[2]);"
        "console.log(JSON.stringify(parseWaferCsvLocal(input, maxDim)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(csv_text), str(max_dim)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_parse_wafer_csv_local_matches_backend_across_happy_boundary_and_error() -> None:
    # 1. Happy path: 2D matrix CSV
    matrix_csv = "0,1,2\n1,2,1\n0,1,0\n"
    local_mat = _run_parse_wafer_csv_local(matrix_csv)
    backend_mat = parse_wafer_csv(matrix_csv).tolist()
    assert local_mat is not None
    assert local_mat["waferMap"] == backend_mat
    assert local_mat["yieldPct"] == 66.7  # 4 pass / (4 pass + 2 fail)

    # 2. Happy path: (x, y, status) coordinate CSV with aliases
    coord_csv = "x,y,status\n1,1,pass\n2,1,fail\n1,2,1\n2,2,0\n"
    local_coord = _run_parse_wafer_csv_local(coord_csv)
    backend_coord = parse_wafer_csv(coord_csv).tolist()
    assert local_coord is not None
    assert local_coord["waferMap"] == backend_coord
    assert local_coord["yieldPct"] == 66.7  # 2 pass / 3 active dies

    # 3. Boundary: all-zero map (no active dies) returns null to match backend 422 guard; oversized > maxDim returns null
    assert _run_parse_wafer_csv_local("0,0\n0,0\n") is None
    assert _run_parse_wafer_csv_local("x,y,status\n0,0,0\n1,0,0\n") is None
    assert _run_parse_wafer_csv_local("1,1,1\n1,1,1\n", max_dim=2) is None

    # 4. Negative / user misoperation: empty, FDC sensor CSV, non-numeric matrix
    assert _run_parse_wafer_csv_local("   \n  ") is None
    assert _run_parse_wafer_csv_local("Time,Pressure,RF Pwr\n1,10.2,300\n") is None
    assert _run_parse_wafer_csv_local("\ufeffTime,Pressure,RF Pwr\n1,10.2,300\n") is None
    assert _run_parse_wafer_csv_local("foo,bar\nbaz,qux\n") is None

    # 5. Excel UTF-8 BOM & quoted CSV parity with backend parse_wafer_csv
    bom_mat_csv = '\ufeff"0","1","2"\n"1","2","1"\n'
    local_bom_mat = _run_parse_wafer_csv_local(bom_mat_csv)
    assert local_bom_mat is not None
    assert local_bom_mat["waferMap"] == parse_wafer_csv(bom_mat_csv).tolist()
    assert local_bom_mat["yieldPct"] == 60.0

    bom_coord_csv = '\ufeff"x","y","status"\n"0","0","pass"\n"1","0","fail"\n'
    local_bom_coord = _run_parse_wafer_csv_local(bom_coord_csv)
    assert local_bom_coord is not None
    assert local_bom_coord["waferMap"] == parse_wafer_csv(bom_coord_csv).tolist()
    assert local_bom_coord["yieldPct"] == 50.0


def test_csv_stream_and_followup_error_contracts(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "frontend_reliability.db"
    store = YmsSqliteStore(db_path)

    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            deepseek_api_key="",
            deepseek_base_url="https://api.deepseek.com/v1",
            deepseek_model="deepseek-chat",
            vlm_api_key="",
            vlm_base_url="",
            vlm_model="glm-4v-flash",
            vision_vlm_enabled=False,
            onnx_model_path=PROJECT_ROOT / "models" / "wafer_cnn.onnx",
            duckdb_path=PROJECT_ROOT / "data" / "yms_fab.duckdb",
            sqlite_path=db_path,
            fdc_base_url="http://127.0.0.1:8001",
            fdc_admin_api_key="",
            max_daily_llm_calls=50,
            max_daily_vlm_calls=50,
        ),
    )

    client = TestClient(app)

    # Negative: FDC CSV uploaded to YMS stream returns 422 JSON detail
    bad_resp = client.post(
        "/api/yms/analyses/stream",
        json={"csv_text": "Time,Pressure,RF Pwr\n1,10.2,300\n", "wafer_id": "bad-fdc"},
    )
    assert bad_resp.status_code == 422
    assert "detail" in bad_resp.json()

    # Negative: > 2MB CSV returns 400 JSON detail
    oversized_csv = "1," * (1_100_000) + "1"
    big_resp = client.post(
        "/api/yms/analyses/stream",
        json={"csv_text": oversized_csv, "wafer_id": "too-big"},
    )
    assert big_resp.status_code == 400
    assert "2MB" in big_resp.json()["detail"]

    # Negative: followup for nonexistent analysis returns 404 JSON detail
    nf = client.post("/api/yms/analyses/YMS-NOT-FOUND/followup", json={"question": "test"})
    assert nf.status_code == 404
    assert "detail" in nf.json()


def test_review_write_readback_and_followup_contract(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "review_loop.db"
    store = YmsSqliteStore(db_path)
    store.save_analysis(
        analysis_id="YMS-TEST-001",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.4,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "边缘环良率异常，怀疑 ETCH-03 CH-B 聚焦环磨损。",
            "severity": "high",
            "suspect_step": "ETCH_MAIN",
            "suspect_tool": "ETCH-03",
            "suspect_chamber": "CH-B",
            "root_cause_hypotheses": [
                {
                    "rank": 1,
                    "title": "ETCH-03 CH-B 聚焦环耗损",
                    "confidence": 0.91,
                    "rationale": "边缘环与腔室共性高度一致",
                    "evidence_ids": ["SQL-01"],
                }
            ],
            "eight_d_draft": {
                "d3_containment": ["暂停 CH-B 派工"],
                "d5_corrective_actions": ["更换聚焦环并跑控片验证"],
            },
            "cited_evidence_ids": ["SQL-01"],
        },
        trace=[],
        usage={"llm_calls": 1, "vlm_calls": 0, "total_tokens": 120, "total_latency_ms": 80},
    )

    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            deepseek_api_key="",
            deepseek_base_url="https://api.deepseek.com/v1",
            deepseek_model="deepseek-chat",
            sqlite_path=db_path,
        ),
    )

    client = TestClient(app)

    # Happy path: followup returns non-empty answer field
    fu_resp = client.post(
        "/api/yms/analyses/YMS-TEST-001/followup",
        json={"question": "更换聚焦环前能否调整边缘工艺参数过渡？"},
    )
    assert fu_resp.status_code == 200
    fu_data = fu_resp.json()
    assert fu_data["analysis_id"] == "YMS-TEST-001"
    assert isinstance(fu_data["answer"], str) and len(fu_data["answer"].strip()) > 0

    # Write -> Read-back: confirm review and verify analysis + verified_cases persistence
    rev_resp = client.post(
        "/api/yms/analyses/YMS-TEST-001/review",
        json={"decision": "confirmed"},
    )
    assert rev_resp.status_code == 200

    read_analysis = client.get("/api/yms/analyses/YMS-TEST-001")
    assert read_analysis.status_code == 200
    assert read_analysis.json()["status"] == "confirmed"

    read_cases = client.get("/api/yms/cases?status=active")
    assert read_cases.status_code == 200
    cases = read_cases.json()["cases"]
    assert any(c["analysis_id"] == "YMS-TEST-001" and c["defect_pattern"] == "Edge-Ring" for c in cases)


def test_frontend_reliability_invariants_present() -> None:
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")

    # YMS-P1-01: local CSV preview updates waferDetail + lot/wafer change clears old report
    assert "parseWaferCsvLocal" in app_jsx
    assert "handleLotChange" in app_jsx and "handleWaferChange" in app_jsx
    assert "resetAnalysis();" in app_jsx

    # YMS-P1-02: resp.ok checks and Enter-key double-submit guards
    assert "if (!r.ok)" in app_jsx
    assert "!ymsFollowupBusy" in app_jsx
    assert "if (!resp.ok)" in fdc_view
    assert "!followupBusy" in fdc_view
    assert "JSON.stringify(data)" not in fdc_view
    assert "if (!r.ok)" in fdc_drawer
    assert "AbortController" in fdc_drawer

    # YMS-P1-03: stream abort race guard & review submission lock
    assert "abortRef.current !== controller" in app_jsx
    assert "abortRef.current === controller" in app_jsx
    assert "reviewBusy" in app_jsx


def test_frontend_theme_hidpi_i18n_and_disabled_invariants() -> None:
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    wafer_canvas = (FRONTEND_SRC / "components" / "WaferMapCanvas.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    registry_view = (FRONTEND_SRC / "components" / "AgentRegistryView.jsx").read_text(encoding="utf-8")
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")

    # YMS-P2-02: Light/Dark SQL code block styling (no light-mode black-only pre block)
    assert "bg-slate-100 text-emerald-800 border border-slate-200 dark:bg-slate-900 dark:text-emerald-300" in app_jsx

    # YMS-P2-02: WaferMapCanvas high-DPI devicePixelRatio scaling & zoom reset disabled state
    assert "window.devicePixelRatio" in wafer_canvas
    assert "ctx.setTransform(dpr, 0, 0, dpr, 0, 0)" in wafer_canvas
    assert "canvas.style.width" in wafer_canvas
    assert "disabled={zoom === 1}" in wafer_canvas

    # YMS-P2-02: Chinese severity & FDC mode localization
    assert "SEVERITY_ZH" in app_jsx
    assert "SEVERITY_ZH[report.severity]" in app_jsx
    assert "MODE_ZH" in fdc_view
    assert "MODE_ZH[analysisResult.mode]" in fdc_view

    # YMS-P2-02: Disabled button feedback, FDC Enter guard, reviewBusy lock, and no raw slice(0, 220) trace leak
    assert app_jsx.count("disabled:cursor-not-allowed") >= 6
    assert fdc_view.count("disabled:cursor-not-allowed") >= 8
    assert "!e.nativeEvent.isComposing && !streaming && selectedWafer" in fdc_view
    assert "reviewBusy" in fdc_view
    assert "slice(0, 220)" not in fdc_view
    assert "disabled:opacity-50 disabled:cursor-not-allowed" in registry_view
    assert "flex-wrap" in fdc_drawer


def _run_split_inline_bold(raw_text) -> list[dict]:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "formatText.js").resolve().as_uri()
    script = (
        f"import {{ splitInlineBoldSegments }} from '{util_url}';"
        "const input = JSON.parse(process.argv[1]);"
        "console.log(JSON.stringify(splitInlineBoldSegments(input)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(raw_text)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_keep_alive_and_followup_markdown_bold_rendering(tmp_path, monkeypatch) -> None:
    # 1. Happy path: inline **bold** segments parsed accurately in Node
    segs = _run_split_inline_bold("建议先核查 **CH-B** 的 RF 时长（**360h**）并更换聚焦环。")
    assert [s["text"] for s in segs if s["bold"]] == ["CH-B", "360h"]
    assert "".join(s["text"] for s in segs) == "建议先核查 CH-B 的 RF 时长（360h）并更换聚焦环。"

    # 2. Boundary & empty states: null, empty, stars-only, unclosed, space-padded
    assert _run_split_inline_bold("") == []
    assert _run_split_inline_bold(None) == []
    for edge in ("   ", "****", "*****", "**unclosed", "** padded **"):
        edge_segs = _run_split_inline_bold(edge)
        assert all(not s["bold"] for s in edge_segs)
        assert "".join(s["text"] for s in edge_segs) == edge

    # 3. Negative / XSS safety: raw HTML inside **...** remains literal text, zero dangerouslySetInnerHTML
    xss_segs = _run_split_inline_bold("**<script>alert(1)</script>**")
    assert xss_segs == [{"text": "<script>alert(1)</script>", "bold": True}]

    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    fmt_jsx = (FRONTEND_SRC / "utils" / "formatText.jsx").read_text(encoding="utf-8")
    for src in (app_jsx, fdc_view, fmt_jsx):
        assert "dangerouslySetInnerHTML" not in src

    # 4. Frontend contracts: YmsCaseKnowledgeView Keep-Alive + InlineBoldText in both follow-ups
    assert 'ymsSubTab === "kb_cases" &&' not in app_jsx
    assert 'ymsSubTab === "kb_cases" ? "flex-1" : "hidden"' in app_jsx
    assert 'ymsSubTab === "diagnose" ? "flex-1 flex flex-col" : "hidden"' in app_jsx
    assert 'active={activeView === "yms" && ymsSubTab === "kb_cases"}' in app_jsx
    assert "<InlineBoldText text={f.a} />" in app_jsx
    assert "<InlineBoldText text={f.a} />" in fdc_view

    # 5. Write -> Read-back: follow-up preserves **bold** markdown for UI rendering
    db_path = tmp_path / "followup_md.db"
    store = YmsSqliteStore(db_path)
    store.save_analysis(
        analysis_id="YMS-MD-001",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=79.1,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 边缘环异常",
            "root_cause_hypotheses": [],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
            "cited_evidence_ids": ["STAT-01"],
        },
        trace=[],
        usage={},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            deepseek_api_key="test-key",
            deepseek_base_url="https://example.invalid/v1",
            deepseek_model="deepseek-chat",
            sqlite_path=db_path,
        ),
    )

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": "基于 **STAT-01**，建议先核查 **360h** RF 时长。"}}]}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return _FakeResp()

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    client = TestClient(app)
    fu = client.post("/api/yms/analyses/YMS-MD-001/followup", json={"question": "请重点标出关键数值"})
    assert fu.status_code == 200
    assert "**STAT-01**" in fu.json()["answer"]
    assert "**360h**" in fu.json()["answer"]
    rb = client.get("/api/yms/analyses/YMS-MD-001")
    assert rb.status_code == 200
    assert rb.json()["wafer_id"] == "LOT-202612-01-W01"


def _run_extract_replay_from_trace(trace) -> dict:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "traceReplay.js").resolve().as_uri()
    script = (
        f"import {{ extractReplayFromTrace }} from '{util_url}';"
        "const input = JSON.parse(process.argv[1]);"
        "console.log(JSON.stringify(extractReplayFromTrace(input)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(trace)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_workbench_trace_replay_dynamic_fdc_tools_and_error_surfacing(tmp_path, monkeypatch) -> None:
    # 1. Boundary & empty states for extractReplayFromTrace
    assert _run_extract_replay_from_trace(None) == {
        "classifyData": None,
        "vlmData": None,
        "commonalityData": None,
        "toolCalls": [],
        "verifyEvents": [],
    }
    assert _run_extract_replay_from_trace([None, {"node": "unknown", "data": {}}, {"node": "tool_call"}]) == {
        "classifyData": None,
        "vlmData": None,
        "commonalityData": None,
        "toolCalls": [],
        "verifyEvents": [],
    }

    # 2. Happy path & Write -> Read-back: persisted trace rehydrates ONNX/VLM/commonality/toolCalls
    sample_trace = [
        {"node": "ingest_and_classify", "data": {"evidence_id": "ONNX-01", "top1_label": "Edge-Ring"}},
        {"node": "vlm_review", "data": {"evidence_id": "VLM-01", "final_label": "Edge-Ring"}},
        {"node": "commonality_engine", "data": {"lot_id": "LOT-202612-01", "suspects": [{"tool_id": "ETCH-03"}]}},
        {"node": "tool_call", "data": {"step": 1, "tool": "run_readonly_sql", "result": {"ok": True}}},
        {"node": "tool_call", "data": {"step": 2, "tool": "query_fdc_equipment_health", "result": {"connected": True}}},
    ]
    db_path = tmp_path / "replay_trace.db"
    store = YmsSqliteStore(db_path)
    store.save_analysis(
        analysis_id="YMS-REPLAY-01",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="vlm_reviewed",
        final_pattern="Edge-Ring",
        yield_pct=78.5,
        status="pending_review",
        report={"defect_pattern": "Edge-Ring", "executive_summary": "ETCH-03 CH-B 边缘环异常"},
        trace=sample_trace,
        usage={"llm_calls": 1, "vlm_calls": 1, "total_tokens": 200, "total_latency_ms": 320},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    client = TestClient(app)
    rec = client.get("/api/yms/analyses/YMS-REPLAY-01").json()
    replayed = _run_extract_replay_from_trace(rec["trace"])
    assert replayed["classifyData"]["top1_label"] == "Edge-Ring"
    assert replayed["vlmData"]["evidence_id"] == "VLM-01"
    assert replayed["commonalityData"]["suspects"][0]["tool_id"] == "ETCH-03"
    assert len(replayed["toolCalls"]) == 2

    # 3. /api/hub/agents exposes dynamic fdc_bridge_tools from agent_registry.json
    hub_resp = client.get("/api/hub/agents")
    assert hub_resp.status_code == 200
    hub_data = hub_resp.json()
    assert "ETCH-02" in hub_data.get("fdc_bridge_tools", [])
    assert "ETCH-03" in hub_data.get("fdc_bridge_tools", [])

    # 4. Frontend contracts: trace rehydration, dynamic bridge tools, BH-FDR label, error states
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")

    assert "extractReplayFromTrace" in app_jsx
    assert "hubSummary?.fdc_bridge_tools" in app_jsx
    assert "setErrorMsg(`工作台回看加载失败:" in app_jsx
    assert "BH-FDR 显著:" in kb_view
    assert "Fisher 共性显著: p < 0.05" not in kb_view
    assert "setKbError" in kb_view and "审计队列加载失败" in kb_view
    assert "setKbError" in fdc_view and "settingsBusy" in fdc_view
    assert "catch (e)" in fdc_view


def _run_parse_wafer_csv_local_with_limits(csv_text: str, max_dim: int, max_coord_rows: int) -> dict | None:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "waferCsv.js").resolve().as_uri()
    script = (
        f"import {{ parseWaferCsvLocal }} from '{util_url}';"
        "const input = JSON.parse(process.argv[1]);"
        "const maxDim = Number(process.argv[2]);"
        "const maxCoordRows = Number(process.argv[3]);"
        "console.log(JSON.stringify(parseWaferCsvLocal(input, maxDim, maxCoordRows)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(csv_text), str(max_dim), str(max_coord_rows)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_wafer_csv_limits_a11y_focus_and_responsive_sidebar() -> None:
    # 1. Frontend CSV parser matches backend maxCoordRows & early-stop limits
    ok_coord = "x,y,status\n0,0,1\n1,0,2\n0,1,1\n1,1,1\n"
    assert _run_parse_wafer_csv_local_with_limits(ok_coord, 2, 4) == {
        "waferMap": [[1, 2], [1, 1]],
        "yieldPct": 75.0,
    }
    assert _run_parse_wafer_csv_local_with_limits(ok_coord + "0,0,1\n", 2, 4) is None
    assert _run_parse_wafer_csv_local_with_limits("x,y,status\n0,0,1\n9,0,2\n", 4, 16) is None
    assert _run_parse_wafer_csv_local_with_limits("1,1,1,1,1\n1,1,1,1,1\n", 4, 16) is None
    assert _run_parse_wafer_csv_local_with_limits("1,1\n1,1\n1,1\n1,1\n1,1\n", 4, 16) is None

    # 2. Global focus-visible ring styles & ARIA / mobile sidebar contracts
    index_css = (FRONTEND_SRC / "index.css").read_text(encoding="utf-8")
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")

    assert "button:focus-visible" in index_css
    assert "ring-indigo-500" in index_css

    assert "window.innerWidth >= 768" in app_jsx
    assert 'window.matchMedia("(max-width: 767px)")' in app_jsx
    assert "aria-expanded={sidebarOpen}" in app_jsx
    assert "aria-expanded={expanded}" in app_jsx
    assert "aria-expanded={showAllOnnx}" in app_jsx
    assert "aria-expanded={showRejectBox}" in app_jsx
    assert 'role="alert"' in app_jsx and 'aria-live="polite"' in app_jsx

    assert "aria-expanded={replayOpen}" in kb_view
    assert "aria-expanded={isExpanded}" in kb_view
    assert "aria-expanded={revokeTarget === c.case_id}" in kb_view
    assert "aria-expanded={rejectTargetId === a.analysis_id}" in kb_view
    assert 'aria-live="assertive"' in kb_view and '"polite"' in kb_view

    assert "aria-expanded={isExpanded}" in fdc_view
    assert "aria-expanded={fdcRevokeTarget === cid}" in fdc_view
    assert 'role="alert"' in fdc_view and 'aria-live="polite"' in fdc_view


def test_custom_upload_replay_and_case_count_and_fdc_error_contracts() -> None:
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")

    # 1. CUSTOM_UPLOAD workbench replay must not trigger /api/yms/wafers/ 404 or keep stale waferMap
    assert "isDuckDbLot" in app_jsx
    assert 'product_code: "CSV 上传（历史回看）"' in app_jsx
    assert "wafer_map: null" in app_jsx

    # 2. YmsCaseKnowledgeView uses SQL COUNT totals instead of limit=50 slice lengths
    assert "casesData?.active_count ?? activeCases.length" in kb_view
    assert "casesData?.revoked_count ?? revokedCases.length" in kb_view

    # 3. FdcWorkbenchView handles network errors in revoke/restore & enforces 2MB CSV upload limit
    assert "作废请求异常：" in fdc_view
    assert "恢复请求异常：" in fdc_view
    assert "CSV 文件大小超过 2MB 限制" in fdc_view


def _run_extract_wafer_map_from_trace(trace, report=None) -> list[list[int]] | None:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "traceReplay.js").resolve().as_uri()
    script = (
        f"import {{ extractWaferMapFromTrace }} from '{util_url}';"
        "const trace = JSON.parse(process.argv[1]);"
        "const report = JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify(extractWaferMapFromTrace(trace, report)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(trace), json.dumps(report)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_custom_upload_wafer_snapshot_write_readback_and_replay_contracts(tmp_path, monkeypatch) -> None:
    from dataclasses import replace
    from app.analytics.duckdb_store import YmsDuckDBStore
    from app.config import get_settings

    # 1. Boundary & negative checks for decodeWaferMapSnapshot / extractWaferMapFromTrace
    assert _run_extract_wafer_map_from_trace(None, None) is None
    assert _run_extract_wafer_map_from_trace([{"node": "ingest_and_classify", "data": {}}], None) is None
    # Malformed / ragged / invalid char / unknown encoding must return null cleanly
    for bad_snap in (
        "not-an-object",
        {"encoding": "unknown", "data": ["01"]},
        {"encoding": "rows_str", "data": []},
        {"encoding": "rows_str", "data": ["01", "012"]},
        {"encoding": "rows_str", "data": ["09", "10"]},
        [[0, 1], [1]],
    ):
        assert _run_extract_wafer_map_from_trace(
            [{"node": "ingest_and_classify", "data": {"wafer_map_snapshot": bad_snap}}]
        ) is None

    # 2D array fallback in report.wafer_map_snapshot is also supported
    assert _run_extract_wafer_map_from_trace([], {"wafer_map_snapshot": [[0, 1], [2, 1]]}) == [[0, 1], [2, 1]]

    # 2. Write -> Read-Back via POST /api/yms/analyses/stream (fast_pass normal CSV) & GET /api/yms/analyses/{id}
    db_path = tmp_path / "custom_snapshot.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(
        get_settings(),
        sqlite_path=db_path,
        deepseek_api_key="",
        vlm_api_key="",
        vision_vlm_enabled=False,
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(
        main_mod.YmsDuckDBStore,
        "from_settings",
        lambda _cfg=None: YmsDuckDBStore(PROJECT_ROOT / "data" / "yms_analytics.duckdb"),
    )

    # All-pass 6x6 CSV triggers 0-Token fast_pass yet MUST still persist wafer_map_snapshot
    csv_lines = ["1,1,1,1,1,1"] * 6
    csv_text = "\n".join(csv_lines) + "\n"
    expected_map = parse_wafer_csv(csv_text).tolist()

    client = TestClient(app)
    with client.stream(
        "POST",
        "/api/yms/analyses/stream",
        json={"csv_text": csv_text, "wafer_id": "CSV-SNAP-W01", "lot_id": "CUSTOM_UPLOAD"},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        body_text = "".join(stream_resp.iter_text())

    done_aid = None
    for block in body_text.split("\n\n"):
        if "event: done" in block:
            for line in block.splitlines():
                if line.startswith("data:"):
                    done_aid = json.loads(line[5:].strip())["analysis_id"]
    assert done_aid is not None

    rec_resp = client.get(f"/api/yms/analyses/{done_aid}")
    assert rec_resp.status_code == 200
    rec = rec_resp.json()
    assert rec["lot_id"] == "CUSTOM_UPLOAD"

    # Rehydrate via frontend traceReplay.js in Node and assert exact wafer_map match
    decoded = _run_extract_wafer_map_from_trace(rec["trace"], rec["report"])
    assert decoded == expected_map

    # 3. Non-CSV DuckDB wafer must NOT bloat trace with wafer_map_snapshot
    with client.stream(
        "POST",
        "/api/yms/analyses/stream",
        json={"wafer_id": "LOT-202612-06-W01"},
    ) as ddb_resp:
        assert ddb_resp.status_code == 200
        ddb_text = "".join(ddb_resp.iter_text())
    ddb_aid = None
    for block in ddb_text.split("\n\n"):
        if "event: done" in block:
            for line in block.splitlines():
                if line.startswith("data:"):
                    ddb_aid = json.loads(line[5:].strip())["analysis_id"]
    assert ddb_aid is not None
    ddb_rec = client.get(f"/api/yms/analyses/{ddb_aid}").json()
    assert _run_extract_wafer_map_from_trace(ddb_rec["trace"], ddb_rec["report"]) is None

    # 4. Frontend contract: App.jsx invokes extractWaferMapFromTrace in handleOpenAnalysisInWorkbench
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    assert "extractWaferMapFromTrace(rec.trace, rec.report)" in app_jsx


def test_fdc_drawer_focus_management_and_kb_popovers_a11y_contracts() -> None:
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")

    # 1. FdcDrawer modal focus capture, initial focus, Tab trap, Esc close, and safe focus restore
    for token in (
        "dialogRef",
        "closeBtnRef",
        "previousFocusRef",
        "skipRestoreFocusRef",
        'aria-labelledby="fdc-drawer-title"',
        'id="fdc-drawer-title"',
        'e.key === "Escape"',
        'e.key === "Tab"',
        "prevEl.getClientRects().length > 0",
        "prevEl.focus(",
    ):
        assert token in fdc_drawer

    # 2. YmsCaseKnowledgeView inline revoke/reject popovers: Esc close, focus restore, ARIA & narrow-screen responsiveness
    for token in (
        "revokeTriggerRefs",
        "revokeInputRef",
        "rejectTriggerRefs",
        "rejectSelectRef",
        "closeRevokePopover",
        "closeRejectPopover",
        "yms-revoke-panel-",
        "yms-reject-panel-",
        'role="region"',
        'e.key !== "Escape"',
        "grid-cols-2 sm:grid-cols-4",
        "grid-cols-1 sm:grid-cols-3",
        "flex-1 min-w-0",
        "composite_unmasked",
    ):
        assert token in kb_view


def _run_extract_error_message(payload, status: int = 500) -> str:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "httpError.js").resolve().as_uri()
    script = (
        f"import {{ extractErrorMessage }} from '{util_url}';"
        "const payload = JSON.parse(process.argv[1]);"
        "const status = Number(process.argv[2]);"
        "console.log(JSON.stringify(extractErrorMessage(payload, status)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(payload), str(status)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_http_error_helper_and_workbench_replay_channel_races() -> None:
    # 1. Happy path: string detail, nested detail.message, message/error fields
    assert _run_extract_error_message({"detail": "CSV 格式不合法"}, 422) == "CSV 格式不合法"
    assert _run_extract_error_message('{"detail": {"message": "API Key 缺失"}}', 400) == "API Key 缺失"
    assert _run_extract_error_message('{"error": "上游超时"}', 504) == "上游超时"

    # 2. Boundary & empty states
    assert _run_extract_error_message(None, 502) == "HTTP 502"
    assert _run_extract_error_message("   ", 404) == "HTTP 404"
    assert _run_extract_error_message("Plain upstream failure", 500) == "Plain upstream failure"

    # 3. Negative: opaque JSON objects must NOT leak raw JSON braces into UI error banners
    assert _run_extract_error_message('{"unexpected": 123}', 500) == "HTTP 500"
    assert _run_extract_error_message(["not-an-object"], 422) == "HTTP 422"

    # 4. Frontend contracts: App.jsx replay abort & DuckDB reload after CUSTOM_UPLOAD
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    assert "replayAbortRef" in app_jsx
    assert "readHttpError(resp)" in app_jsx
    assert 'waferDetail?.lot_id === "CUSTOM_UPLOAD"' in app_jsx
    assert "setWaferReloadTick((t) => t + 1)" in app_jsx

    # 5. Frontend contracts: FdcWorkbenchView channel clear/abort/encode, raw-JSON-free error, and revoke popover A11y
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    for token in (
        "channelAbortRef",
        "uploadDetailAbortRef",
        "readHttpError(resp)",
        "readHttpError(r)",
        "setSelectedChannelVar(\"\")",
        "setExtraChannel(null)",
        "加载传感器通道失败:",
        "fdcRevokeTriggerRefs",
        "fdcRevokeInputRef",
        "closeFdcRevokePopover",
        "fdc-revoke-panel-",
        'role="region"',
        "flex-1 min-w-0 w-full sm:w-auto",
    ):
        assert token in fdc_view
    assert "throw new Error(await resp.text())" not in fdc_view
    assert "/fdc-proxy/api/wafers/${selectedWafer}/channel" not in fdc_view
    assert "/fdc-proxy/api/wafers/${encodeURIComponent(selectedWafer)}/channel" in fdc_view


def _run_encode_utf8_base64(raw_text) -> str:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "base64.js").resolve().as_uri()
    script = (
        f"import {{ encodeUtf8ToBase64 }} from '{util_url}';"
        "const input = JSON.parse(process.argv[1]);"
        "console.log(JSON.stringify(encodeUtf8ToBase64(input)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(raw_text)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def _run_normalize_analysis_record(rec, linked_case_id=None) -> dict | None:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "analysisLocate.js").resolve().as_uri()
    script = (
        f"import {{ normalizeAnalysisRecord }} from '{util_url}';"
        "const rec = JSON.parse(process.argv[1]);"
        "const cid = JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify(normalizeAnalysisRecord(rec, cid)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(rec), json.dumps(linked_case_id)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_fdc_review_kb_base64_and_yms_audit_locate_contracts(tmp_path, monkeypatch) -> None:
    import base64

    # 1. Happy path + boundary: encodeUtf8ToBase64 matches Python UTF-8 Base64 across ASCII, Chinese, emoji & >20KB payload
    for sample in (
        "",
        "Time,Pressure,RF Pwr\n1,10.5,300\n",
        "时间,腔室压力,说明\n1,12.3,聚焦环异常🔍\n",
        "a,b,c\n" + ("1,2,3\n" * 4000),
    ):
        expected = base64.b64encode(sample.encode("utf-8")).decode("ascii")
        assert _run_encode_utf8_base64(sample) == expected
    assert _run_encode_utf8_base64(None) == ""

    # 2. Boundary & negative: normalizeAnalysisRecord handles null/empty/partial records cleanly
    assert _run_normalize_analysis_record(None) is None
    assert _run_normalize_analysis_record({}) is None
    partial_norm = _run_normalize_analysis_record(
        {
            "analysis_id": "YMS-EDGE-1",
            "wafer_id": "W-EDGE-1",
            "report": {
                "executive_summary": "fallback suspect fields",
                "suspect_step": "ETCH_MAIN",
                "suspect_tool": "ETCH-02",
                "suspect_chamber": "CH-A",
                "eight_d_draft": {"d5_corrective_actions": "单条字符串纠正措施"},
                "cited_evidence_ids": ["STAT-01"],
            },
        },
        "CASE-EDGE-1",
    )
    assert partial_norm is not None
    assert partial_norm["root_tool"] == "ETCH-02"
    assert partial_norm["root_chamber"] == "CH-A"
    assert partial_norm["d5_actions"] == ["单条字符串纠正措施"]
    assert partial_norm["linked_case_id"] == "CASE-EDGE-1"

    # 3. Write -> Read-Back: older analysis beyond top-20 limit is fetched by ID and normalized for cross-panel location
    db_path = tmp_path / "locate_older.db"
    store = YmsSqliteStore(db_path)
    for idx in range(22):
        aid = f"YMS-HIST-{idx:02d}"
        store.save_analysis(
            analysis_id=aid,
            wafer_id=f"LOT-202612-01-W{idx + 1:02d}",
            lot_id="LOT-202612-01",
            vision_route="onnx_only",
            final_pattern="Edge-Ring",
            yield_pct=78.0 + (idx * 0.1),
            status="pending_review",
            report={
                "defect_pattern": "Edge-Ring",
                "executive_summary": f"历史归因摘要 #{idx}",
                "root_cause_hypotheses": [
                    {
                        "step_id": "ETCH_MAIN",
                        "tool_id": "ETCH-03",
                        "chamber_id": "CH-B",
                    }
                ],
                "eight_d_draft": {"d5_corrective_actions": [f"更换腔室耗材 #{idx}"]},
                "cited_evidence_ids": ["ONNX-01", "STAT-01"],
            },
            trace=[],
            usage={},
        )
        # Ensure deterministic strictly-increasing timestamps so YMS-HIST-00 is the oldest
        with store._session() as conn:
            conn.execute(
                "UPDATE analyses SET created_at = ? WHERE analysis_id = ?",
                (f"2026-12-01T00:{idx:02d}:00+00:00", aid),
            )

    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)
    client = TestClient(app)

    # Confirm the oldest analysis so it links to a verified case
    rev = client.post("/api/yms/analyses/YMS-HIST-00/review", json={"decision": "confirmed"})
    assert rev.status_code == 200
    linked_case_id = rev.json()["case_id"]
    assert linked_case_id

    # Top-20 audit queue does NOT contain YMS-HIST-00
    recent = client.get("/api/yms/analyses?limit=20").json()["analyses"]
    assert len(recent) == 20
    assert all(item["analysis_id"] != "YMS-HIST-00" for item in recent)

    # Direct fetch + normalizeAnalysisRecord recovers full display contract for cross-panel locate
    older_resp = client.get("/api/yms/analyses/YMS-HIST-00")
    assert older_resp.status_code == 200
    normalized = _run_normalize_analysis_record(older_resp.json(), linked_case_id)
    assert normalized is not None
    assert normalized["analysis_id"] == "YMS-HIST-00"
    assert normalized["status"] == "confirmed"
    assert normalized["linked_case_id"] == linked_case_id
    assert normalized["executive_summary"] == "历史归因摘要 #0"
    assert normalized["root_tool"] == "ETCH-03"
    assert normalized["d5_actions"] == ["更换腔室耗材 #0"]
    assert normalized["cited_evidence_ids"] == ["ONNX-01", "STAT-01"]

    # Negative: nonexistent analysis/case endpoints return structured JSON detail for readHttpError
    assert client.get("/api/yms/analyses/YMS-DOES-NOT-EXIST").status_code == 404
    assert "detail" in client.post("/api/yms/cases/CASE-MISSING/revoke", json={"reason": "test"}).json()
    assert "detail" in client.post("/api/yms/cases/CASE-MISSING/restore").json()

    # 4. Frontend contracts: YMS-P1-15 (FdcWorkbenchView.jsx)
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    for token in (
        "encodeUtf8ToBase64",
        "reviewMsg.isError",
        'role={reviewMsg.isError ? "alert" : "status"}',
        "kbSettingsLoading",
        "kbSettingsError",
        "kbSettingsAbortRef",
        "Promise.allSettled",
        "disabled={kbSettingsLoading}",
        "showAllFdcCases",
        "filteredFdcCases.length > 12",
        "展开全部",
        "收起至前 12 条",
        "/fdc-proxy/api/analyses/${encodeURIComponent(aid)}/review",
        "/fdc-proxy/api/analyses/${encodeURIComponent(aid)}/promote-case",
        "/fdc-proxy/api/analyses/${encodeURIComponent(aid)}/followup",
        "/fdc-proxy/api/analyses/${encodeURIComponent(analysisId)}/export?format=md",
    ):
        assert token in fdc_view
    assert "unescape(" not in fdc_view

    # 5. Frontend contracts: YMS-P1-16 (YmsCaseKnowledgeView.jsx)
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    for token in (
        "readHttpError",
        "normalizeAnalysisRecord",
        "auditAbortRef",
        "kbAbortRef",
        "replayAbortRef",
        "locateAbortRef",
        "caseCardRefs",
        "analysisCardRefs",
        "pendingScrollCaseRef",
        "pendingScrollAnalysisRef",
        "scrollIntoView(",
        "pinnedAnalysis",
        "displayedAnalyses",
        "历史定位",
        "/api/yms/cases/${encodeURIComponent(caseId)}/revoke",
        "/api/yms/cases/${encodeURIComponent(caseId)}/restore",
        "/api/yms/analyses/${encodeURIComponent(a.analysis_id)}/report.md",
        "/api/yms/analyses/${encodeURIComponent(analysisId)}",
    ):
        assert token in kb_view
    assert "/api/yms/cases/${caseId}/revoke" not in kb_view
    assert "/api/yms/cases/${caseId}/restore" not in kb_view
    assert "/api/yms/analyses/${a.analysis_id}/report.md" not in kb_view


def _run_resolve_agent_action(agent) -> dict:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "agentRegistry.js").resolve().as_uri()
    script = (
        f"import {{ resolveAgentAction }} from '{util_url}';"
        "const input = JSON.parse(process.argv[1]);"
        "console.log(JSON.stringify(resolveAgentAction(input)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(agent)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def _run_wafer_inspect_helper(fn_name: str, args: list) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "waferInspect.js").resolve().as_uri()
    script = (
        f"import * as mod from '{util_url}';"
        "const fnName = process.argv[1];"
        "const args = JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify(mod[fnName](...args)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, fn_name, json.dumps(args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_live_yms_settings_fdc_drawer_guard_registry_and_wafer_a11y_contracts(monkeypatch) -> None:
    from dataclasses import replace
    from app.config import get_settings

    # 1. Backend /api/yms/settings live contract (happy path + custom overrides + zero secret leakage)
    custom_cfg = replace(
        get_settings(),
        deepseek_api_key="sk-secret-deepseek-should-never-leak",
        vlm_api_key="sk-secret-vlm-should-never-leak",
        fdc_admin_api_key="admin-secret-should-never-leak",
        vision_vlm_enabled=True,
        vlm_model="qwen-vl-max",
        vision_vlm_confidence_threshold=0.83,
        vision_vlm_margin_threshold=0.22,
        normal_yield_fast_pass_threshold=97.5,
        max_daily_llm_calls=320,
        max_daily_vlm_calls=120,
        max_agent_steps=5,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: custom_cfg)
    client = TestClient(app)

    resp = client.get("/api/yms/settings")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["vision_vlm_confidence_threshold"] == 0.83
    assert payload["vision_vlm_margin_threshold"] == 0.22
    assert payload["normal_yield_fast_pass_threshold"] == 97.5
    assert payload["bh_fdr_alpha"] == 0.05
    assert payload["vlm_model"] == "qwen-vl-max"
    assert payload["vlm_configured"] is True
    assert payload["max_daily_llm_calls"] == 320
    assert payload["max_daily_vlm_calls"] == 120
    assert payload["max_agent_steps"] == 5
    serialized = json.dumps(payload)
    assert "sk-secret" not in serialized
    assert "admin-secret" not in serialized

    # 2. AgentRegistry generic extensible entry (happy, boundary, XSS negative)
    assert _run_resolve_agent_action({"id": "yms-agent", "live_status": "online"}) == {
        "kind": "internal",
        "view": "yms",
        "label": "进入 YMS 工作台",
    }
    assert _run_resolve_agent_action({"id": "fdc-agent", "live_status": "online"}) == {
        "kind": "internal",
        "view": "fdc",
        "label": "进入 FDC 波形工作台",
    }
    assert _run_resolve_agent_action(
        {
            "id": "spc-drift-agent",
            "live_status": "online",
            "default_base_url": "https://spc.fab.internal:8443",
        }
    ) == {
        "kind": "external",
        "href": "https://spc.fab.internal:8443",
        "label": "打开扩展工作台",
    }
    assert _run_resolve_agent_action(
        {"id": "spc-drift-agent", "live_status": "offline", "default_base_url": "https://spc.fab.internal"}
    )["kind"] == "status"
    # Negative: javascript: / data: URLs must be rejected
    xss_action = _run_resolve_agent_action(
        {"id": "evil-agent", "live_status": "online", "ui_url": "javascript:alert(1)"}
    )
    assert xss_action["kind"] == "status"
    assert "href" not in xss_action
    assert _run_resolve_agent_action(None)["kind"] == "pluggable"

    # 3. WaferMapCanvas empty/jagged row defense & click/keyboard coordinate math
    assert _run_wafer_inspect_helper("getWaferDimensions", [None]) == {"rows": 0, "cols": 0, "valid": False}
    assert _run_wafer_inspect_helper("getWaferDimensions", [[]]) == {"rows": 0, "cols": 0, "valid": False}
    assert _run_wafer_inspect_helper("getWaferDimensions", [[[]]]) == {"rows": 0, "cols": 0, "valid": False}
    assert _run_wafer_inspect_helper("getWaferDimensions", [[None, []]]) == {"rows": 0, "cols": 0, "valid": False}
    assert _run_wafer_inspect_helper("getWaferDimensions", [[[], [1, 2, 0]]]) == {
        "rows": 2,
        "cols": 3,
        "valid": True,
    }
    assert _run_wafer_inspect_helper("readDieStatus", [[[], [1, 2, 9]], 0, 1]) == 0
    assert _run_wafer_inspect_helper("readDieStatus", [[[], [1, 2, 9]], 1, 1]) == 2
    assert _run_wafer_inspect_helper("readDieStatus", [[[], [1, 2, 9]], 1, 2]) == 0
    assert _run_wafer_inspect_helper("pointToDieCoord", [50, 50, 0, 100, 4, 4]) is None
    assert _run_wafer_inspect_helper("pointToDieCoord", [75, 25, 100, 100, 4, 4]) == {"x": 3, "y": 1}
    assert _run_wafer_inspect_helper("moveDieCursor", [None, "ArrowRight", 4, 4]) == {"x": 3, "y": 2}
    assert _run_wafer_inspect_helper("moveDieCursor", [{"x": 0, "y": 0}, "ArrowUp", 4, 4]) == {"x": 0, "y": 0}
    assert _run_wafer_inspect_helper("moveDieCursor", [{"x": 2, "y": 1}, "Home", 4, 4]) == {"x": 0, "y": 1}
    assert _run_wafer_inspect_helper("moveDieCursor", [{"x": 2, "y": 1}, "End", 4, 4]) == {"x": 3, "y": 1}
    assert _run_wafer_inspect_helper("moveDieCursor", [{"x": 1, "y": 1}, "KeyA", 4, 4]) is None

    # 4. Frontend contracts: YMS-P2-12 & YMS-P2-13
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")
    registry_view = (FRONTEND_SRC / "components" / "AgentRegistryView.jsx").read_text(encoding="utf-8")
    wafer_canvas = (FRONTEND_SRC / "components" / "WaferMapCanvas.jsx").read_text(encoding="utf-8")

    # YMS-P2-12: live /api/yms/settings binding & no hardcoded 0.78 / 0.18 / ≥ 96% spans
    for token in (
        "/api/yms/settings",
        "settingsAbortRef",
        "ymsSettings?.vision_vlm_confidence_threshold",
        "ymsSettings?.vision_vlm_margin_threshold",
        "ymsSettings?.normal_yield_fast_pass_threshold",
        "ymsSettings?.bh_fdr_alpha",
        "ymsSettings?.vlm_model",
    ):
        assert token in kb_view
    assert '<span className="font-bold">0.78</span>' not in kb_view
    assert '<span className="font-bold">0.18</span>' not in kb_view
    assert '<span className="font-bold">≥ 96%</span>' not in kb_view

    # YMS-P2-12: FdcDrawer disabled guard when no associated fdc_wafer_id
    for token in (
        "canOpenWithWafer",
        "disabled={!canOpenWithWafer}",
        "if (!canOpenWithWafer) return;",
        "当前无关联 FDC 晶圆",
        "readHttpError(r)",
    ):
        assert token in fdc_drawer
    assert 'data?.fdc_wafer_id || "该晶圆"' not in fdc_drawer

    # YMS-P2-13: AgentRegistryView AbortController, error banners, total_tokens null guard & generic entry
    for token in (
        "obsAbortRef",
        "benchAbortRef",
        "benchLoadedRef",
        "obsError",
        "benchError",
        "readHttpError(resp)",
        "resolveAgentAction",
        "Number(d.total_tokens || 0).toLocaleString()",
        "STATUS_LABEL_ZH",
    ):
        assert token in registry_view
    assert "d.total_tokens.toLocaleString()" not in registry_view

    # YMS-P2-13: WaferMapCanvas empty-row guard & click/keyboard accessibility inspection
    for token in (
        "getWaferDimensions",
        "readDieStatus",
        "pointToDieCoord",
        "moveDieCursor",
        "selectedDie",
        "tabIndex={0}",
        "onClick={handleClick}",
        "onKeyDown={handleKeyDown}",
        'aria-live="polite"',
        "取消锁定",
    ):
        assert token in wafer_canvas


def _run_sanitize_waveform_points(points) -> dict | None:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "waveformSanitize.js").resolve().as_uri()
    script = (
        f"import {{ sanitizeWaveformPoints }} from '{util_url}';"
        "const input = JSON.parse(process.argv[1]);"
        "console.log(JSON.stringify(sanitizeWaveformPoints(input)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(points)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_fdc_export_proxy_waveform_sanitize_and_cross_wafer_race_contracts(tmp_path, monkeypatch) -> None:
    # 1. Happy path: sanitizeWaveformPoints sorts by ascending time and computes finite ±2σ bounds
    unsorted = [
        {"time": 3, "value": 14.0, "ref": 10.0, "ref_std": 1.0},
        {"time": 1, "value": 9.0, "ref": 10.0, "ref_std": 0.5},
        {"time": 2, "value": 11.0, "ref": 10.0, "ref_std": 1.5},
    ]
    clean = _run_sanitize_waveform_points(unsorted)
    assert clean is not None
    assert [p["time"] for p in clean["points"]] == [1, 2, 3]
    assert clean["minY"] == 7.0
    assert clean["maxY"] == 14.0
    assert clean["spanY"] == 7.0

    # 2. Boundary & empty states: null, empty, 1 point, flat constant signal, negative ref_std
    assert _run_sanitize_waveform_points(None) is None
    assert _run_sanitize_waveform_points([]) is None
    assert _run_sanitize_waveform_points([{"time": 0, "value": 1, "ref": 1}]) is None
    flat = _run_sanitize_waveform_points(
        [
            {"time": 0, "value": 5.0, "ref": 5.0, "ref_std": -2.0},
            {"time": 1, "value": 5.0, "ref": 5.0, "ref_std": None},
        ]
    )
    assert flat is not None
    assert flat["minY"] == 4.0 and flat["maxY"] == 6.0 and flat["spanY"] == 2.0
    assert all(p["ref_std"] == 0 for p in flat["points"])

    # 3. Negative: malformed / null / blank / boolean / NaN-like strings filtered without poisoning bounds
    dirty = [
        None,
        "bad",
        {"time": 0, "value": None, "ref": 10},
        {"time": 1, "value": "", "ref": 10},
        {"time": 2, "value": True, "ref": 10},
        {"time": 3, "value": "NaN", "ref": 10},
        {"time": 4, "value": "Infinity", "ref": 10},
        {"time": 5, "value": 12.5, "ref": 10.0, "ref_std": "NaN"},
        {"time": "bad-t", "value": 8.5, "ref": 10.0, "ref_std": 0.5},
    ]
    sanitized_dirty = _run_sanitize_waveform_points(dirty)
    assert sanitized_dirty is not None
    assert len(sanitized_dirty["points"]) == 2
    assert sanitized_dirty["minY"] == 8.5
    assert sanitized_dirty["maxY"] == 12.5
    assert sanitized_dirty["points"][0]["time"] == 5
    assert sanitized_dirty["points"][1]["time"] == 8  # fallback to original array index

    # 4. Write -> Read-Back + FDC export markdown proxy pass-through contract
    db_path = tmp_path / "export_readback.db"
    store = YmsSqliteStore(db_path)
    store.save_analysis(
        analysis_id="YMS-EXP-01",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=77.2,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 边缘环异常",
            "root_cause_hypotheses": [],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
            "cited_evidence_ids": ["ONNX-01"],
        },
        trace=[],
        usage={},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: store)

    captured_proxy: list[tuple[str, str, dict]] = []

    class _FakeExportResp:
        status_code = 200
        headers = {
            "content-type": "text/markdown; charset=utf-8",
            "content-disposition": 'attachment; filename="FDC-99_report.md"',
        }
        content = "# FDC Report\n- Wafer: l2918\n".encode("utf-8")

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, method: str, url: str, headers=None, content=None):
            captured_proxy.append((method, url, dict(headers or {})))
            return _FakeExportResp()

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="secret-admin-key",
            sqlite_path=db_path,
        ),
    )

    client = TestClient(app)
    yms_md = client.get("/api/yms/analyses/YMS-EXP-01/report.md")
    assert yms_md.status_code == 200
    assert "LOT-202612-01-W01" in yms_md.text

    fdc_md = client.get("/fdc-proxy/api/analyses/FDC-99/export?format=md")
    assert fdc_md.status_code == 200
    assert "# FDC Report" in fdc_md.text
    assert "attachment;" in fdc_md.headers.get("content-disposition", "")
    assert captured_proxy[-1][0] == "GET"
    assert captured_proxy[-1][1] == "http://fdc.invalid:8001/api/analyses/FDC-99/export?format=md"
    assert not any(k.lower() == "x-api-key" for k in captured_proxy[-1][2])

    # 5. Frontend contracts: App.jsx, FdcWorkbenchView.jsx & FdcDrawer.jsx race guards & waveform sanitization
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")

    for token in (
        "followupAbortRef",
        "reviewAbortRef",
        "hubAbortRef",
        "reader.onerror",
        "/api/yms/analyses/${encodeURIComponent(aid)}/followup",
        "/api/yms/analyses/${encodeURIComponent(aid)}/review",
        "/api/yms/analyses/${encodeURIComponent(doneData.analysis_id)}/report.md",
        "selectedLot !== demo.lotId ? demo.waferId : null",
        "selectedLot !== rec.lot_id ? rec.wafer_id : null",
    ):
        assert token in app_jsx
    assert "/api/yms/analyses/${doneData.analysis_id}/report.md" not in app_jsx
    assert "/api/yms/analyses/${doneData.analysis_id}/followup" not in app_jsx
    assert "/api/yms/analyses/${doneData.analysis_id}/review" not in app_jsx

    for token in (
        "sanitizeWaveformPoints",
        "streamingWaferRef",
        "followupAbortRef",
        "reviewAbortRef",
        "promoteAbortRef",
        "kbSearchAbortRef",
        "alarmsAbortRef",
        "abortAnalysisActions",
        "isSameStreamingWafer",
        "reader.onerror",
    ):
        assert token in fdc_view

    assert "sanitizeWaveformPoints" in fdc_drawer


def _run_theme_helper(mode: str, value=None) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "theme.js").resolve().as_uri()
    script = (
        f"import {{ normalizeTheme, readStoredTheme, persistTheme, THEME_STORAGE_KEY }} from '{util_url}';"
        "const mode = process.argv[1];"
        "const val = JSON.parse(process.argv[2]);"
        "if (mode === 'normalize') {"
        "  console.log(JSON.stringify(normalizeTheme(val)));"
        "} else if (mode === 'write_readback') {"
        "  const map = new Map();"
        "  const store = { getItem: (k) => (map.has(k) ? map.get(k) : null), setItem: (k, v) => map.set(k, String(v)) };"
        "  const saved = persistTheme(val, store);"
        "  console.log(JSON.stringify({ saved, raw: map.get(THEME_STORAGE_KEY), readBack: readStoredTheme(store) }));"
        "} else if (mode === 'throwing_storage') {"
        "  const badStore = { getItem: () => { throw new Error('SecurityError'); }, setItem: () => { throw new Error('QuotaExceeded'); } };"
        "  console.log(JSON.stringify({ read: readStoredTheme(badStore), saved: persistTheme(val, badStore) }));"
        "}"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, mode, json.dumps(value)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_dark_mode_hover_contrast_theme_fouc_responsive_and_aria_contracts() -> None:
    import re

    # 1. Happy path + boundary + negative + write->read-back for theme.js
    assert _run_theme_helper("normalize", "dark") == "dark"
    assert _run_theme_helper("normalize", "light") == "light"
    for invalid in (None, "", "auto", "DARK", 123, {}):
        assert _run_theme_helper("normalize", invalid) == "light"

    assert _run_theme_helper("write_readback", "dark") == {
        "saved": "dark",
        "raw": "dark",
        "readBack": "dark",
    }
    assert _run_theme_helper("write_readback", "unexpected") == {
        "saved": "light",
        "raw": "light",
        "readBack": "light",
    }
    assert _run_theme_helper("throwing_storage", "dark") == {
        "read": "light",
        "saved": "dark",
    }

    # 2. Anti-FOUC theme bootstrap in index.html & native color-scheme in index.css
    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    index_css = (FRONTEND_SRC / "index.css").read_text(encoding="utf-8")
    assert 'localStorage.getItem("yms-theme") === "dark"' in index_html
    assert 'document.documentElement.classList.add("dark")' in index_html
    assert "color-scheme: light;" in index_css
    assert "html.dark" in index_css and "color-scheme: dark;" in index_css

    # 3. Dark-mode hover contrast guard: no pastel hover:bg-* without dark:hover:bg-* in same class string
    pastel_hover_re = re.compile(r"hover:bg-(?:indigo|purple|emerald|red|amber|sky)-(?:50|100|200)\b")
    jsx_files = [
        FRONTEND_SRC / "App.jsx",
        *(FRONTEND_SRC / "components").glob("*.jsx"),
    ]
    for jsx_path in jsx_files:
        src = jsx_path.read_text(encoding="utf-8")
        for lineno, line in enumerate(src.splitlines(), start=1):
            if pastel_hover_re.search(line):
                assert "dark:hover:bg-" in line, (
                    f"Pastel hover background without dark:hover:bg-* override at "
                    f"{jsx_path.name}:{lineno}: {line.strip()}"
                )

    # 4. Responsive narrow-screen, IME Enter guard & ARIA parity across core views
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")
    registry_view = (FRONTEND_SRC / "components" / "AgentRegistryView.jsx").read_text(encoding="utf-8")

    for token in (
        "readStoredTheme",
        "persistTheme",
        'aria-label={isDark ? "切换亮色主题" : "切换暗色主题"}',
        "aria-pressed={isDark}",
        'role="tablist"',
        'role="tab"',
        'aria-selected={ymsSubTab === "diagnose"}',
        'aria-label="基于当前证据链继续追问"',
        'aria-label="选择驳回原因"',
        "grid-cols-2 sm:grid-cols-3",
        "ONNX: {health.onnx_ready ? \"Ready\" : \"Offline\"}",
    ):
        assert token in app_jsx

    for token in (
        'aria-label="检索 YMS 工艺知识库"',
        'aria-label="筛选 YMS 案例"',
        "!e.nativeEvent?.isComposing && !kbLoading",
        'aria-pressed={caseTab === "active"}',
        "aria-pressed={auditFilter === tab.id}",
    ):
        assert token in kb_view

    for token in (
        'role="tablist"',
        'role="tab"',
        'aria-selected={subTab === "diagnose"}',
        'aria-pressed={fdcCaseTab === "active"}',
        'aria-label="检索 FDC 维修手册与案例"',
        'aria-label="筛选 FDC 案例"',
        'aria-label="输入 FDC 排障问题"',
        'aria-label="继续追问 FDC Agent"',
        'aria-label="EE 复核依据"',
        "!e.nativeEvent?.isComposing && !kbLoading",
        'role="img"',
    ):
        assert token in fdc_view

    assert 'role="img"' in fdc_drawer
    assert 'data.latency_ms != null ? `${data.latency_ms} ms` : "--"' in fdc_drawer
    assert "p-4 sm:p-6" in registry_view


def _run_sse_helper(mode: str, payload) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "sse.js").resolve().as_uri()
    script = (
        f"import {{ consumeSseBuffer, readSseStream }} from '{util_url}';"
        "const mode = process.argv[1];"
        "const payload = JSON.parse(process.argv[2]);"
        "if (mode === 'chunks') {"
        "  const events = [];"
        "  let buf = '';"
        "  for (const ch of payload.chunks) {"
        "    buf = consumeSseBuffer(buf + ch, (event, data) => events.push({ event, data }), false);"
        "  }"
        "  if (payload.flush !== false) {"
        "    buf = consumeSseBuffer(buf, (event, data) => events.push({ event, data }), true);"
        "  }"
        "  console.log(JSON.stringify({ events, remainder: buf }));"
        "} else if (mode === 'stream') {"
        "  const encoder = new TextEncoder();"
        "  const rawBytes = encoder.encode(payload.text);"
        "  const splitAt = payload.splitAt || Math.floor(rawBytes.length / 2);"
        "  const parts = [rawBytes.slice(0, splitAt), rawBytes.slice(splitAt)];"
        "  let idx = 0;"
        "  const stream = new ReadableStream({"
        "    pull(controller) {"
        "      if (idx < parts.length) controller.enqueue(parts[idx++]);"
        "      else controller.close();"
        "    }"
        "  });"
        "  const events = [];"
        "  const stopAfter = payload.stopAfter ?? null;"
        "  await readSseStream("
        "    { body: stream },"
        "    (event, data) => events.push({ event, data }),"
        "    () => stopAfter !== null && events.length >= stopAfter"
        "  );"
        "  console.log(JSON.stringify({ events }));"
        "} else if (mode === 'missing_body') {"
        "  try {"
        "    await readSseStream({}, () => {});"
        "    console.log(JSON.stringify({ threw: false }));"
        "  } catch (e) {"
        "    console.log(JSON.stringify({ threw: true, message: String(e.message || e) }));"
        "  }"
        "}"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, mode, json.dumps(payload)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_shared_sse_parser_all_zero_csv_guard_and_cross_panel_sync_contracts(tmp_path, monkeypatch) -> None:
    from dataclasses import replace
    from app.analytics.duckdb_store import YmsDuckDBStore
    from app.config import get_settings

    # 1. Happy path: CRLF (\r\n\r\n), chunk split right between \r and \n, multi-line data, and EOF flush
    crlf_res = _run_sse_helper(
        "chunks",
        {
            "chunks": [
                ": keep-alive ping\r\n\r\n",
                'event: stage\r\ndata: {"message":"步骤1"}\r',
                '\n\r\nevent: classify\r\ndata: {"top1":\r\ndata: "Edge-Ring"}\r\n\r\n',
                'event: done\r\ndata: {"analysis_id":"YMS-EOF-1"}',  # no trailing blank line -> delivered on flush
            ],
            "flush": True,
        },
    )
    assert crlf_res["remainder"] == ""
    assert crlf_res["events"] == [
        {"event": "stage", "data": {"message": "步骤1"}},
        {"event": "classify", "data": {"top1": "Edge-Ring"}},
        {"event": "done", "data": {"analysis_id": "YMS-EOF-1"}},
    ]

    # 2. Boundary: multi-byte UTF-8 Chinese split mid-character across ReadableStream chunks + early stop
    utf8_sse = (
        'event: stage\r\ndata: {"message":"边缘环聚焦环检测"}\r\n\r\n'
        'event: done\r\ndata: {"ok":true}'
    )
    # Split right inside the multi-byte UTF-8 sequence of "边"
    split_pos = utf8_sse.encode("utf-8").index("边".encode("utf-8")) + 1
    stream_res = _run_sse_helper("stream", {"text": utf8_sse, "splitAt": split_pos})
    assert stream_res["events"] == [
        {"event": "stage", "data": {"message": "边缘环聚焦环检测"}},
        {"event": "done", "data": {"ok": True}},
    ]
    stopped_res = _run_sse_helper("stream", {"text": utf8_sse, "splitAt": split_pos, "stopAfter": 1})
    assert stopped_res["events"] == [{"event": "stage", "data": {"message": "边缘环聚焦环检测"}}]

    # 3. Negative: malformed JSON skipped safely, missing body throws readable error, all-zero CSV rejected
    bad_json_res = _run_sse_helper(
        "chunks",
        {
            "chunks": [
                "event: stage\ndata: {not-json}\n\n",
                'data: {"stage":"done","ok":true}\n\n',
            ],
            "flush": True,
        },
    )
    assert bad_json_res["events"] == [{"event": "message", "data": {"stage": "done", "ok": True}}]
    missing_body_res = _run_sse_helper("missing_body", {})
    assert missing_body_res["threw"] is True and "SSE" in missing_body_res["message"]

    # 4. Write -> Read-Back: backend SSE stream (converted to CRLF without trailing blank line) -> Node sse.js -> review -> read-back
    db_path = tmp_path / "sse_sync_loop.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(
        get_settings(),
        sqlite_path=db_path,
        deepseek_api_key="",
        vlm_api_key="",
        vision_vlm_enabled=False,
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(
        main_mod.YmsDuckDBStore,
        "from_settings",
        lambda _cfg=None: YmsDuckDBStore(PROJECT_ROOT / "data" / "yms_analytics.duckdb"),
    )
    client = TestClient(app)

    # All-zero CSV rejected with 422 on backend AND null on frontend waferCsv.js
    zero_csv = "0,0,0\n0,0,0\n0,0,0\n"
    assert _run_parse_wafer_csv_local(zero_csv) is None
    zero_resp = client.post(
        "/api/yms/analyses/stream",
        json={"csv_text": zero_csv, "wafer_id": "ALL-ZERO-W01"},
    )
    assert zero_resp.status_code == 422

    # Valid anomalous CSV -> stream -> parse via Node sse.js under CRLF + stripped trailing delimiter -> review -> read-back
    edge_csv = "\n".join(
        [
            "2,2,2,2,2,2",
            "2,1,1,1,1,2",
            "2,1,1,1,1,2",
            "2,1,1,1,1,2",
            "2,1,1,1,1,2",
            "2,2,2,2,2,2",
        ]
    )
    assert _run_parse_wafer_csv_local(edge_csv) is not None
    with client.stream(
        "POST",
        "/api/yms/analyses/stream",
        json={"csv_text": edge_csv, "wafer_id": "SSE-SYNC-W01", "lot_id": "CUSTOM_UPLOAD"},
    ) as resp:
        assert resp.status_code == 200
        raw_sse = "".join(resp.iter_text())

    crlf_no_tail = raw_sse.replace("\n", "\r\n").rstrip("\r\n")
    parsed_real = _run_sse_helper("stream", {"text": crlf_no_tail, "splitAt": max(1, len(crlf_no_tail) // 3)})
    done_events = [e for e in parsed_real["events"] if e["event"] == "done"]
    assert len(done_events) == 1
    aid = done_events[0]["data"]["analysis_id"]
    assert aid

    rev = client.post(f"/api/yms/analyses/{aid}/review", json={"decision": "confirmed"})
    assert rev.status_code == 200
    assert client.get(f"/api/yms/analyses/{aid}").json()["status"] == "confirmed"
    cases = client.get("/api/yms/cases?status=active").json()["cases"]
    assert any(c["analysis_id"] == aid for c in cases)

    # 5. Frontend contracts for YMS-P1-18
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")

    for token in (
        'import { readSseStream } from "./utils/sse.js"',
        "await readSseStream(",
        "fdcJumpSeq",
        "targetJumpSeq={fdcJumpSeq}",
        "handleExternalAnalysisReviewed",
        "onAnalysisReviewed={handleExternalAnalysisReviewed}",
        "externalReviewSync={workbenchReviewSync}",
        "doneDataRef",
    ):
        assert token in app_jsx
    assert "function parseSseBuffer(" not in app_jsx
    assert app_jsx.count('setStageMsg("")') >= 6

    for token in (
        'import { readSseStream } from "../utils/sse.js"',
        "await readSseStream(",
        "targetJumpSeq = 0",
        "waferReloadTick",
        "uploadedWafer",
        "selectedWaferRef",
        "skipNextWaferResetRef",
        "detailBeforeUpload",
        "[已上传]",
        "（当前晶圆）",
    ):
        assert token in fdc_view
    assert 'buf.split("\\n\\n")' not in fdc_view

    for token in (
        "onAnalysisReviewed",
        "externalReviewSync",
        "if (auditBusyId) return;",
        "onAnalysisReviewed?.(analysisId, decision",
    ):
        assert token in kb_view


def _run_fdc_format_helper(fn_name: str, args: list) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "fdcFormat.js").resolve().as_uri()
    script = (
        f"import * as mod from '{util_url}';"
        "const fnName = process.argv[1];"
        "const args = JSON.parse(process.argv[2]);"
        "if (fnName === 'SUBSYSTEM_ZH') { console.log(JSON.stringify(mod.SUBSYSTEM_ZH)); }"
        "else { console.log(JSON.stringify(mod[fnName](...args))); }"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, fn_name, json.dumps(args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_p2_14_cases_revoked_pagination_fdc_subsystems_and_zscore_sanitization(tmp_path, monkeypatch) -> None:
    # 1. Write -> Read-Back + Boundary: >50 active YMS cases MUST NOT mask revoked tab in /api/yms/cases?status=all
    db_path = tmp_path / "p2_14_cases_pagination.db"
    sdb = YmsSqliteStore(db_path)

    for idx in range(55):
        aid = f"ANA-ACT-{idx:03d}"
        sdb.save_analysis(
            analysis_id=aid,
            wafer_id=f"LOT-ACT-W{idx:03d}",
            lot_id="LOT-ACT",
            vision_route="onnx_only",
            final_pattern="Edge-Ring",
            yield_pct=78.0,
            status="pending_review",
            report={
                "defect_pattern": "Edge-Ring",
                "executive_summary": f"Active case #{idx}",
                "root_cause_hypotheses": [
                    {"step_id": "ETCH_MAIN", "tool_id": f"ETCH-{idx:03d}", "chamber_id": "CH-A"}
                ],
                "eight_d_draft": {"d5_corrective_actions": [f"Action {idx}"]},
            },
            trace=[],
            usage={},
        )
        sdb.submit_review(aid, decision="confirmed")

    revoked_ids: list[str] = []
    for idx in range(3):
        aid = f"ANA-REV-{idx:03d}"
        sdb.save_analysis(
            analysis_id=aid,
            wafer_id=f"LOT-REV-W{idx:03d}",
            lot_id="LOT-REV",
            vision_route="onnx_only",
            final_pattern="Scratch",
            yield_pct=81.0,
            status="pending_review",
            report={
                "defect_pattern": "Scratch",
                "executive_summary": f"Revoked case #{idx}",
                "root_cause_hypotheses": [
                    {"step_id": "CMP_MAIN", "tool_id": f"CMP-{idx:03d}", "chamber_id": "CH-R"}
                ],
                "eight_d_draft": {"d5_corrective_actions": [f"Revoke action {idx}"]},
            },
            trace=[],
            usage={},
        )
        conf = sdb.submit_review(aid, decision="confirmed")
        assert conf["case_id"] is not None
        sdb.revoke_verified_case(conf["case_id"], reason=f"过时作废 #{idx}")
        revoked_ids.append(conf["case_id"])

    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    all_resp = client.get("/api/yms/cases?status=all")
    assert all_resp.status_code == 200
    all_body = all_resp.json()
    assert all_body["active_count"] == 55
    assert all_body["revoked_count"] == 3
    active_items = [c for c in all_body["cases"] if c["status"] == "active"]
    revoked_items = [c for c in all_body["cases"] if c["status"] == "revoked"]
    assert len(active_items) == 50
    assert len(revoked_items) == 3
    assert {c["case_id"] for c in revoked_items} == set(revoked_ids)

    # Boundary & negative query validation on /api/yms/cases
    assert client.get("/api/yms/cases?status=revoked").json()["cases"] == revoked_items
    assert client.get("/api/yms/cases?limit=0").status_code == 422
    assert client.get("/api/yms/cases?limit=201").status_code == 422
    assert len(sdb.list_verified_cases(limit=True, status="revoked")) == 3  # type: ignore[arg-type]

    # 2. Node tests for fdcFormat.js: complete SUBSYSTEM_ZH + non-finite z_score & bar sanitization
    sub_map = _run_fdc_format_helper("SUBSYSTEM_ZH", [])
    assert sub_map["tcp_rf"] == "顶部射频子系统"
    assert sub_map["helium_chuck"] == "氦气背冷卡盘"
    assert sub_map["optical_oes"] == "光学终点/OES"
    assert sub_map["vacuum_pressure"] == "真空压力子系统"

    # Happy & boundary values
    assert _run_fdc_format_helper("formatZScore", [3.456, 2]) == "3.46σ"
    assert _run_fdc_format_helper("formatZScore", [-4.2, 1]) == "-4.2σ"
    assert _run_fdc_format_helper("formatZScore", [0, 2]) == "0.00σ"
    assert _run_fdc_format_helper("formatZScore", ["2.5", 2]) == "2.50σ"
    assert _run_fdc_format_helper("computeZBarPercent", [-3.0, 6, 6]) == 50
    assert _run_fdc_format_helper("computeZBarPercent", [12.0, 6, 6]) == 100
    assert _run_fdc_format_helper("computeZBarPercent", [0.01, 6, 6]) == 6

    # Negative / malformed / non-finite values must NEVER produce "NaNσ", "Infinityσ", or NaN widths
    for bad_val in (None, "", "   ", "NaN", "Infinity", "abc", True, False, {}):
        assert _run_fdc_format_helper("formatZScore", [bad_val, 2]) == "--"
        assert _run_fdc_format_helper("formatFiniteNumber", [bad_val, 1]) == "--"
        assert _run_fdc_format_helper("computeZBarPercent", [bad_val, 6, 6]) == 0

    # 3. Frontend contracts for FdcDrawer.jsx and FdcWorkbenchView.jsx
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")

    for token in (
        'from "../utils/fdcFormat.js"',
        "formatFiniteNumber(data.health_index, 1)",
        "formatZScore(s.max_z, 1)",
    ):
        assert token in fdc_drawer
    assert "Number(s.max_z).toFixed" not in fdc_drawer
    assert "Number(data.health_index).toFixed" not in fdc_drawer

    for token in (
        'from "../utils/fdcFormat.js"',
        "fdcCasesConnected",
        "fdcCasesError",
        "d.fdc_connected !== false",
        "FDC 服务当前断联",
        "formatZScore(ch?.z_score, 2)",
        "formatZScore(s.z_score, 2)",
        "formatZScore(extraChannel.z_score, 2)",
        "formatZScore(c.z_score, 1)",
        "computeZBarPercent(zNum, 6, 6)",
    ):
        assert token in fdc_view
    for unsafe_expr in (
        "Number(ch.z_score).toFixed",
        "Number(s.z_score).toFixed",
        "Number(extraChannel.z_score).toFixed",
        "Number(c.z_score).toFixed",
    ):
        assert unsafe_expr not in fdc_view


def test_round57_perspective_e_ui_ux_dark_mode_a11y_and_safe_diagnosis_rendering(
    tmp_path, monkeypatch
) -> None:
    # 1. Happy path: Node verification of fdcFormat helpers (safe diagnosis text, percent clamp, preset mode)
    assert _run_fdc_format_helper("formatDiagnosisItem", ["压力闭环异常"]) == "压力闭环异常"
    assert _run_fdc_format_helper("formatDiagnosisItem", [{"text": "节流阀响应滞后"}]) == "节流阀响应滞后"
    assert (
        _run_fdc_format_helper(
            "formatDiagnosisItem",
            [{"title": "RF Match", "description": "电容调谐位置偏移"}],
        )
        == "RF Match：电容调谐位置偏移"
    )
    assert (
        _run_fdc_format_helper("formatDiagnosisItem", [{"action": "更换节流阀密封圈"}])
        == "更换节流阀密封圈"
    )
    assert (
        _run_fdc_format_helper(
            "formatDiagnosisFallbackSummary",
            [{"root_cause_summary": "主腔室节流阀卡滞导致压力超调"}],
        )
        == "主腔室节流阀卡滞导致压力超调"
    )
    assert _run_fdc_format_helper("resolveFdcPresetMode", [{"z_threshold": 6.5}]) == "conservative"
    assert _run_fdc_format_helper("resolveFdcPresetMode", [{"z_threshold": 5.5}]) == "balanced"
    assert _run_fdc_format_helper("resolveFdcPresetMode", [{"z_threshold": 6.0}]) == "custom"

    # 2. Boundary & empty states
    assert _run_fdc_format_helper("clampPercent", [-15]) == 0
    assert _run_fdc_format_helper("clampPercent", [0]) == 0
    assert _run_fdc_format_helper("clampPercent", [42.5]) == 42.5
    assert _run_fdc_format_helper("clampPercent", [145]) == 100
    for bad_pct in (None, "", "NaN", "Infinity", True, False, {}):
        assert _run_fdc_format_helper("clampPercent", [bad_pct]) == 0
    for empty_item in ("", "   ", None, [], {}):
        rendered = _run_fdc_format_helper("formatDiagnosisItem", [empty_item])
        assert rendered == "（无详细说明）"
        assert "{" not in rendered and "}" not in rendered

    # 3. Negative / malformed inputs: MUST NOT leak raw JSON braces into diagnosis cards
    opaque_item = _run_fdc_format_helper("formatDiagnosisItem", [{"raw_code": 500, "nested": {"x": 1}}])
    assert "{" not in opaque_item and "}" not in opaque_item
    for bad_diag in ({"unexpected_payload": 123}, '{"raw": true}', None, []):
        fallback_txt = _run_fdc_format_helper("formatDiagnosisFallbackSummary", [bad_diag])
        assert "已完成 FDC 诊断分析" in fallback_txt
        assert "{" not in fallback_txt and "}" not in fallback_txt
    for bad_settings in (None, {}, {"z_threshold": "NaN"}, {"z_threshold": True}):
        assert _run_fdc_format_helper("resolveFdcPresetMode", [bad_settings]) == "unknown"

    # 4. Frontend UI/UX, dark-mode contrast, responsive wrapping & A11y contracts across all 4 core views
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    registry_view = (FRONTEND_SRC / "components" / "AgentRegistryView.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")

    # FdcWorkbenchView: zero raw JSON.stringify in diagnosis cards, active preset/sensor buttons, empty states
    for forbidden in (
        "JSON.stringify(obs)",
        "JSON.stringify(diag, null, 2)",
        "JSON.stringify(a)",
    ):
        assert forbidden not in fdc_view
    for token in (
        "formatDiagnosisItem",
        "formatDiagnosisFallbackSummary",
        "clampPercent",
        "resolveFdcPresetMode",
        'aria-pressed={activePresetMode === "conservative"}',
        'aria-pressed={activePresetMode === "balanced"}',
        "aria-pressed={isSelected}",
        "当前晶圆无显著上游异常子系统",
        "暂无可渲染的 SVID 传感器波形",
        'role="img"',
    ):
        assert token in fdc_view

    # App.jsx: responsive flex-wrap, reject box A11y parity, and surfaced catalog/hub fetch errors
    for token in (
        "rejectTriggerRef",
        "rejectSelectRef",
        'aria-controls="yms-workbench-reject-panel"',
        'id="yms-workbench-reject-panel"',
        "closeWorkbenchRejectBox",
        "catalogError",
        "hubError",
        "error={hubError}",
        "flex-wrap items-center gap-2 min-w-0",
    ):
        assert token in app_jsx

    # AgentRegistryView: hub error & empty state, non-wrapping status pill, accessible quota progressbars & charts
    for token in (
        "clampPercent",
        "llmBarCls",
        "vlmBarCls",
        'role="progressbar"',
        'aria-label="当日 LLM 调用使用率"',
        'aria-label="当日 VLM 调用使用率"',
        "shrink-0 whitespace-nowrap",
        "暂未加载到已注册的 Agent 卡片",
        "分析延迟趋势柱状图",
        "Token 消耗趋势柱状图",
    ):
        assert token in registry_view

    # YmsCaseKnowledgeView: sibling lock parity & consistent disabled cursor feedback
    assert kb_view.count("disabled={Boolean(auditBusyId)}") >= 3
    assert kb_view.count("disabled:cursor-not-allowed") >= 10

    # 5. Write -> Read-Back closed loop: persisted analysis -> /api/hub/observability -> Node clampPercent contract
    db_path = tmp_path / "round57_obs_loop.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-R57-001",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=79.5,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "Round 57 写后读可观测性验证",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["核查聚焦环"]},
        },
        trace=[],
        usage={"llm_calls": 1, "vlm_calls": 0, "total_tokens": 180, "total_latency_ms": 210},
    )
    sdb.check_and_increment_usage("llm", max_limit=50)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    obs_resp = client.get("/api/hub/observability")
    assert obs_resp.status_code == 200
    obs = obs_resp.json()
    llm_pct = _run_fdc_format_helper("clampPercent", [obs["daily_quota"]["llm_utilization_pct"]])
    vlm_pct = _run_fdc_format_helper("clampPercent", [obs["daily_quota"]["vlm_utilization_pct"]])
    assert 0 <= llm_pct <= 100
    assert 0 <= vlm_pct <= 100
    assert obs["routing_and_hitl"]["total_analyses"] == 1


def _run_build_local_fdc_csv_preview(csv_text, filename: str = "sample.csv") -> dict | None:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "fdcCsvPreview.js").resolve().as_uri()
    script = (
        f"import {{ buildLocalFdcCsvPreview }} from '{util_url}';"
        "const text = JSON.parse(process.argv[1]);"
        "const filename = process.argv[2];"
        "console.log(JSON.stringify(buildLocalFdcCsvPreview(text, filename)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(csv_text), filename],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_round58_perspective_a_e2e_stream_eof_isolated_csv_preview_review_jump_and_drawer_retry(
    tmp_path, monkeypatch
) -> None:
    # 1. Happy path: Node verification of buildLocalFdcCsvPreview with preferred & custom sensor CSVs
    fdc_csv = (
        '\ufeff"Time","Step","Pressure","RF Pwr","Vat Valve"\n'
        "0,4,10.2,300,45.0\n"
        "1,4,10.8,305,46.2\n"
        "2,4,11.4,310,47.5\n"
    )
    preview = _run_build_local_fdc_csv_preview(fdc_csv, "lam9600_test.csv")
    assert preview is not None
    assert preview["wafer_id"] == "upload:lam9600_test.csv"
    assert preview["is_local_preview"] is True
    # Must isolate all prior-wafer metrics cleanly
    assert preview["detection"] == {}
    assert preview["multivariate"] == {}
    assert preview["modality_breakdown"] == {}
    assert preview["causal_analysis"] == {}
    assert preview["top_contributors"] == []
    assert preview["all_signals"] == []
    assert set(preview["plot_series"].keys()) == {"Pressure", "RF Pwr", "Vat Valve"}
    assert len(preview["plot_series"]["Pressure"]) == 3
    assert preview["plot_series"]["Pressure"][1]["value"] == 10.8

    custom_sensor_csv = "Time,ChuckTemp,HeFlow\n0,60.0,12.5\n1,60.0,12.5\n2,60.0,12.5\n"
    custom_preview = _run_build_local_fdc_csv_preview(custom_sensor_csv, "custom.csv")
    assert custom_preview is not None
    assert set(custom_preview["plot_series"].keys()) == {"ChuckTemp", "HeFlow"}
    # Constant series falls back safely to std=1 -> ref_std=0.35 (finite, non-zero)
    assert custom_preview["plot_series"]["ChuckTemp"][0]["ref_std"] == pytest.approx(0.35)

    # 2. Boundary & empty states
    for empty_or_short in ("", "   \n", None, "Time,Pressure\n0,10.0\n"):
        assert _run_build_local_fdc_csv_preview(empty_or_short, "short.csv") is None

    sparse_csv = "Time,Pressure\n0,10.0\n1,NaN\n2,12.0\n"
    sparse_preview = _run_build_local_fdc_csv_preview(sparse_csv, "sparse.csv")
    assert sparse_preview is not None
    assert len(sparse_preview["plot_series"]["Pressure"]) == 2

    # 3. Negative / user misoperation: YMS wafer-map CSVs and garbage text must NOT render bogus FDC plots
    assert _run_build_local_fdc_csv_preview("0,1,2\n1,2,1\n0,1,0\n", "wafer_matrix.csv") is None
    assert (
        _run_build_local_fdc_csv_preview(
            "x,y,status\n0,0,pass\n1,0,fail\n0,1,pass\n", "wafer_coords.csv"
        )
        is None
    )
    assert _run_build_local_fdc_csv_preview("foo,bar\nabc,def\nghi,jkl\n", "bad.csv") is None

    # 4. Frontend E2E contracts across App, FdcWorkbenchView, YmsCaseKnowledgeView, and FdcDrawer
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")

    for token in (
        "pendingCsvRollbackRef",
        "receivedTerminal",
        "分析流提前中断，未收到完整归因结论，请重试。",
        'setYmsFollowupInput("")',
        'tc.tool === "find_similar_wafers"',
        "casesError",
        "casesError={casesError}",
        "reviewFeedback",
        "focusCaseTarget",
        "前往案例库查看",
        "return { ok: true };",
        "return { ok: false, error: e.message };",
    ):
        assert token in app_jsx

    for token in (
        'from "../utils/fdcCsvPreview.js"',
        "buildLocalFdcCsvPreview(text, file.name)",
        "pendingUploadRollbackRef",
        "FDC 分析流提前中断，未收到完整排障结论，请重试。",
        "上传分析流提前中断，未收到完整排障结论，请重试。",
        'setFollowupInput("")',
        'setScopedErr("followup", "")',
        "if (fdcCaseBusy) return;",
    ):
        assert token in fdc_view

    for token in (
        "casesError = \"\"",
        "focusCaseTarget = null",
        "openingAnalysisId",
        "handleOpenInWorkbench",
        "if (actionBusy) return;",
        "setAuditActionMsg((prev) => (prev.isError ? { text: \"\", isError: false } : prev))",
        "matched.status === \"revoked\" ? \"revoked\" : \"active\"",
    ):
        assert token in kb_view

    for token in (
        "retryTick",
        "setRetryTick((t) => t + 1)",
        "重新查询",
    ):
        assert token in fdc_drawer

    # 5. Write -> Read-Back closed loop: confirm -> case_id -> reject -> revoked_case_ids -> bucket read-back
    db_path = tmp_path / "round58_review_feedback.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-R58-001",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "Round 58 确认沉淀与驳回联动闭环测试",
            "root_cause_hypotheses": [
                {
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "rationale": "边缘环高显著共性",
                    "evidence_ids": ["STAT-01"],
                }
            ],
            "eight_d_draft": {"d5_corrective_actions": ["检查并更换聚焦环"]},
        },
        trace=[],
        usage={"llm_calls": 1, "vlm_calls": 0, "total_tokens": 150, "total_latency_ms": 180},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    confirm_resp = client.post(
        "/api/yms/analyses/YMS-R58-001/review",
        json={"decision": "confirmed"},
    )
    assert confirm_resp.status_code == 200
    confirm_data = confirm_resp.json()
    cid = confirm_data.get("case_id")
    assert cid and confirm_data.get("merged") is False

    cases_after_confirm = client.get("/api/yms/cases?status=all").json()["cases"]
    assert any(c["case_id"] == cid and (c.get("status") or "active") == "active" for c in cases_after_confirm)

    reject_resp = client.post(
        "/api/yms/analyses/YMS-R58-001/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    )
    assert reject_resp.status_code == 200
    reject_data = reject_resp.json()
    assert cid in (reject_data.get("revoked_case_ids") or [])

    cases_after_reject = client.get("/api/yms/cases?status=all").json()["cases"]
    assert any(c["case_id"] == cid and c.get("status") == "revoked" for c in cases_after_reject)


def _run_sse_lifecycle_probe(scenario: str) -> dict:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "sse.js").resolve().as_uri()
    script = (
        f"import {{ readSseStream }} from '{util_url}';"
        "const scenario = process.argv[1];"
        "const enc = new TextEncoder();"
        "const chunks = ["
        "  enc.encode('event: stage\\ndata: {\"seq\":1}\\n\\n'),"
        "  enc.encode('event: stage\\ndata: {\"seq\":2}\\n\\n'),"
        "  enc.encode('event: done\\ndata: {\"seq\":3}\\n\\n'),"
        "];"
        "let idx = 0, readCalls = 0, cancelCalls = 0, releaseCalls = 0;"
        "const fakeResp = {"
        "  body: {"
        "    getReader() {"
        "      return {"
        "        async read() {"
        "          readCalls += 1;"
        "          if (idx < chunks.length) return { done: false, value: chunks[idx++] };"
        "          return { done: true, value: undefined };"
        "        },"
        "        async cancel() {"
        "          cancelCalls += 1;"
        "          if (scenario === 'callback_throws_and_cancel_rejects') throw new Error('cancel boom');"
        "        },"
        "        releaseLock() { releaseCalls += 1; },"
        "      };"
        "    }"
        "  }"
        "};"
        "const events = [];"
        "let threw = null;"
        "try {"
        "  if (scenario === 'normal') {"
        "    await readSseStream(fakeResp, (ev, data) => events.push({ ev, data }));"
        "  } else if (scenario === 'early_stop_after_one') {"
        "    await readSseStream(fakeResp, (ev, data) => events.push({ ev, data }), () => events.length >= 1);"
        "  } else if (scenario === 'stopped_before_start') {"
        "    await readSseStream(fakeResp, (ev, data) => events.push({ ev, data }), () => true);"
        "  } else if (scenario === 'callback_throws_and_cancel_rejects') {"
        "    await readSseStream(fakeResp, (ev, data) => { events.push({ ev, data }); throw new Error('handler boom'); });"
        "  }"
        "} catch (e) {"
        "  threw = String(e.message || e);"
        "}"
        "console.log(JSON.stringify({ events, readCalls, cancelCalls, releaseCalls, threw }));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, scenario],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_round62_p1_24_frontend_state_races_sse_cleanup_and_csv_empty_cell_guard(
    tmp_path, monkeypatch
) -> None:
    from dataclasses import replace
    from app.config import get_settings

    # 1. Happy path + Boundary + Negative: sse.js reader cancel & releaseLock lifecycle
    normal = _run_sse_lifecycle_probe("normal")
    assert normal["threw"] is None
    assert len(normal["events"]) == 3
    assert normal["cancelCalls"] == 0
    assert normal["releaseCalls"] == 1

    early = _run_sse_lifecycle_probe("early_stop_after_one")
    assert early["threw"] is None
    assert early["events"] == [{"ev": "stage", "data": {"seq": 1}}]
    assert early["cancelCalls"] == 1
    assert early["releaseCalls"] == 1

    pre_stopped = _run_sse_lifecycle_probe("stopped_before_start")
    assert pre_stopped["threw"] is None
    assert pre_stopped["events"] == []
    assert pre_stopped["readCalls"] == 0
    assert pre_stopped["cancelCalls"] == 1
    assert pre_stopped["releaseCalls"] == 1

    thrown = _run_sse_lifecycle_probe("callback_throws_and_cancel_rejects")
    assert thrown["threw"] == "handler boom"
    assert thrown["cancelCalls"] == 1
    assert thrown["releaseCalls"] == 1

    # 2. CSV empty-cell guard (Number("") === 0 bug) in fdcCsvPreview.js
    fdc_with_blanks = (
        'Time,Step,Pressure,RF Pwr,Notes\n'
        '0,4,0.0,300,""\n'
        ',,,305,\n'
        '2,5,10.0,"",\n'
        '3,5,20.0,315,\n'
    )
    fdc_preview = _run_build_local_fdc_csv_preview(fdc_with_blanks, "blanks.csv")
    assert fdc_preview is not None
    # Notes column has only empty cells -> must NOT be picked as fake zero sensor
    assert "Notes" not in fdc_preview["plot_series"]
    assert set(fdc_preview["plot_series"].keys()) == {"Pressure", "RF Pwr"}
    # Pressure: genuine 0.0 at row 0 preserved, blank at row 1 skipped (NOT turned into 0)
    pressure_pts = fdc_preview["plot_series"]["Pressure"]
    assert [p["value"] for p in pressure_pts] == [0.0, 10.0, 20.0]
    assert pressure_pts[0]["ref"] == pytest.approx(10.0)
    # RF Pwr: blank at row 2 skipped; row 1 with blank Time/Step falls back to rowIdx=1 and step=4 (NOT 0)
    rf_pts = fdc_preview["plot_series"]["RF Pwr"]
    assert [p["value"] for p in rf_pts] == [300.0, 305.0, 315.0]
    assert rf_pts[1]["time"] == 1
    assert rf_pts[1]["step"] == 4
    # Negative: sensor CSV whose data cells are all empty must return null (no fake zero plot)
    assert _run_build_local_fdc_csv_preview("Time,Pressure,RF Pwr\n0,,\n1,,\n2,,\n", "empty_vals.csv") is None

    # 3. CSV empty-cell guard (Number("") === 0 bug) in waferCsv.js + backend parse_wafer_csv parity
    valid_zero_coord = "x,y,status\n0,0,0\n1,0,pass\n0,1,fail\n"
    local_valid = _run_parse_wafer_csv_local(valid_zero_coord)
    assert local_valid is not None
    assert local_valid["waferMap"] == parse_wafer_csv(valid_zero_coord).tolist()
    assert local_valid["yieldPct"] == 50.0

    for malformed_coord_csv in (
        "x,y,status\n,1,fail\n1,1,pass\n",
        "x,y,status\n1,,fail\n1,1,pass\n",
        "x,y,status\n0,0,\n1,0,pass\n",
        'x,y,status\n"","1","fail"\n1,1,pass\n',
        'x,y,status\n1,1,""\n0,0,pass\n',
    ):
        assert _run_parse_wafer_csv_local(malformed_coord_csv) is None
        with pytest.raises(ValueError):
            parse_wafer_csv(malformed_coord_csv)

    # 4. Frontend App.jsx / sse.js / CSV parser contracts for YMS-P1-24
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    sse_js = (FRONTEND_SRC / "utils" / "sse.js").read_text(encoding="utf-8")
    fdc_csv_js = (FRONTEND_SRC / "utils" / "fdcCsvPreview.js").read_text(encoding="utf-8")
    wafer_csv_js = (FRONTEND_SRC / "utils" / "waferCsv.js").read_text(encoding="utf-8")

    for token in (
        "casesAbortRef",
        "casesAbortRef.current?.abort()",
        "fetch(\"/api/yms/cases?status=all\", { signal: controller.signal })",
        "casesAbortRef.current !== controller",
        "pendingCsvRollbackRef.current = null;",
        "typeof options.onRejected === \"function\" ? options.onRejected : null",
        "parsed ? { onRejected } : {}",
        "window.setTimeout(() => URL.revokeObjectURL(url), 1000);",
    ):
        assert token in app_jsx
    # Ensure external inline review clears stale workbench reviewFeedback
    ext_idx = app_jsx.index("const handleExternalAnalysisReviewed")
    ext_block = app_jsx[ext_idx : ext_idx + 450]
    assert 'setReviewFeedback({ text: "", caseId: null });' in ext_block
    # Ensure synchronous revokeObjectURL right after a.click() is gone
    assert "a.click();\n                URL.revokeObjectURL(url);" not in app_jsx

    for token in ("finally {", "reader.cancel()", "reader.releaseLock()"):
        assert token in sse_js
    assert "parseStrictNumber" in fdc_csv_js
    assert "parseStrictNumber" in wafer_csv_js

    # 5. Write -> Read-Back closed loop: backend rejects empty-coord CSV (422), accepts genuine-zero CSV,
    # confirms review, and returns active case via GET /api/yms/cases?status=all
    db_path = tmp_path / "round62_p1_24.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(
        get_settings(),
        deepseek_api_key="",
        vlm_api_key="",
        vision_vlm_enabled=False,
        sqlite_path=db_path,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    bad_coord_resp = client.post(
        "/api/yms/analyses/stream",
        json={"csv_text": "x,y,status\n,1,fail\n1,1,pass\n", "wafer_id": "BAD-EMPTY-COORD"},
    )
    assert bad_coord_resp.status_code == 422

    ok_coord_resp = client.post(
        "/api/yms/analyses/stream",
        json={
            "csv_text": valid_zero_coord,
            "wafer_id": "VALID-ZERO-COORD",
            "lot_id": "CUSTOM_UPLOAD",
        },
    )
    assert ok_coord_resp.status_code == 200
    parsed_events = _run_sse_helper("chunks", {"chunks": [ok_coord_resp.text], "flush": True})["events"]
    done_evts = [e["data"] for e in parsed_events if e["event"] == "done"]
    assert len(done_evts) == 1
    aid = done_evts[0]["analysis_id"]
    assert aid

    rev = client.post(f"/api/yms/analyses/{aid}/review", json={"decision": "confirmed"})
    assert rev.status_code == 200
    cid = rev.json()["case_id"]
    assert cid

    cases_payload = client.get("/api/yms/cases?status=all").json()
    assert cases_payload["active_count"] >= 1
    assert any(c["case_id"] == cid and (c.get("status") or "active") == "active" for c in cases_payload["cases"])


def test_round63_p1_25_wafer_canvas_perf_keep_alive_esc_mobile_drawer_and_fdc_stale_metrics(
    tmp_path, monkeypatch
) -> None:
    # 1. Happy path + Boundary + Negative: isSameDie & zoomed pointToDieCoord in Node
    assert _run_wafer_inspect_helper(
        "isSameDie",
        [{"x": 3, "y": 4, "status": 2}, {"x": 3, "y": 4, "status": 2}],
    ) is True
    assert _run_wafer_inspect_helper("isSameDie", [None, None]) is True
    assert _run_wafer_inspect_helper("isSameDie", [None, {"x": 0, "y": 0, "status": 1}]) is False
    assert _run_wafer_inspect_helper(
        "isSameDie",
        [{"x": 3, "y": 4, "status": 2}, {"x": 3, "y": 4, "status": 1}],
    ) is False
    assert _run_wafer_inspect_helper(
        "isSameDie",
        [{"x": 3, "y": 4, "status": 2}, {"x": 2, "y": 4, "status": 2}],
    ) is False
    # 2x zoomed canvas (576x576) top-left & bottom-right corners stay reachable without clipping
    assert _run_wafer_inspect_helper("pointToDieCoord", [0, 0, 576, 576, 32, 32]) == {"x": 0, "y": 0}
    assert _run_wafer_inspect_helper("pointToDieCoord", [575.9, 575.9, 576, 576, 32, 32]) == {"x": 31, "y": 31}
    assert _run_wafer_inspect_helper("pointToDieCoord", [-1, 10, 576, 576, 32, 32]) is None

    # 2. WaferMapCanvas.jsx contracts: safe scroll centering, dual-layer canvas, O(1) hover without realloc
    wafer_canvas = (FRONTEND_SRC / "components" / "WaferMapCanvas.jsx").read_text(encoding="utf-8")
    assert "justify-center items-center overflow-auto" not in wafer_canvas
    for token in (
        "flex overflow-auto max-h-[340px]",
        "relative m-auto shrink-0",
        "overlayCanvasRef",
        "pointer-events-none absolute inset-0 rounded",
        "if (canvas.width !== targetW || canvas.height !== targetH)",
        "if (overlay.width !== targetW || overlay.height !== targetH)",
        "ctx.clearRect(0, 0, size, size);",
        "isSameDie(prev, next) ? prev : next",
    ):
        assert token in wafer_canvas
    # Base redraw effect must NOT re-run on hoverInfo/activeDie/selectedDie changes
    base_idx = wafer_canvas.index("// Base wafer map layer")
    overlay_idx = wafer_canvas.index("// Lightweight highlight overlay layer")
    base_block = wafer_canvas[base_idx:overlay_idx]
    assert "activeDie" not in base_block
    assert "hoverInfo" not in base_block
    assert "selectedDie" not in base_block

    # 3. Keep-Alive hidden-view Esc & focus isolation across App.jsx, YmsCaseKnowledgeView.jsx, FdcWorkbenchView.jsx
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")

    for token in (
        'const ymsDiagnoseActive = activeView === "yms" && ymsSubTab === "diagnose";',
        "if (!showRejectBox || !ymsDiagnoseActive || fdcDrawerTarget) return undefined;",
        "if (!showRejectBox || !ymsDiagnoseActive || fdcDrawerTarget || mobileDrawerOpen) return undefined;",
    ):
        assert token in app_jsx

    for token in (
        "if (!active || !revokeTarget) return undefined;",
        "if (!active || !rejectTargetId) return undefined;",
        "if (!active || (!revokeTarget && !rejectTargetId)) return undefined;",
    ):
        assert token in kb_view

    for token in (
        'const fdcRevokeVisible = Boolean(active && subTab === "kb_settings" && fdcRevokeTarget);',
        "if (!fdcRevokeVisible) return undefined;",
    ):
        assert token in fdc_view

    # 4. Mobile fixed overlay drawer & stale wafer detail guard in App.jsx
    for token in (
        "isMobileViewport",
        "mobileDrawerOpen",
        "mobileMenuBtnRef",
        "asideToggleBtnRef",
        "closeMobileDrawer",
        "fixed inset-y-0 left-0 z-30",
        "md:sticky md:inset-auto md:top-0 md:h-screen md:self-start md:z-auto md:shadow-none",
        "fixed inset-0 z-20 bg-slate-950/40 backdrop-blur-[1px] md:hidden",
        'role={mobileDrawerOpen ? "dialog" : undefined}',
        'aria-hidden={isMobileViewport && !sidebarOpen ? "true" : undefined}',
        'aria-label={sidebarOpen ? "收起导航抽屉" : "打开导航抽屉"}',
        "setWaferDetail((prev) => (prev?.wafer_id === selectedWaferId ? prev : null));",
        "setWaferDetail(null);",
    ):
        assert token in app_jsx

    # 5. FdcWorkbenchView.jsx stale-wafer-metric clearing on switch & failure + retry button
    for token in (
        "const [detailLoading, setDetailLoading] = useState(false);",
        "setDetailLoading(true);",
        "setDetail((prev) => (prev?.wafer_id === selectedWafer ? prev : null));",
        "pendingUploadRollbackRef.current = null;",
        "setDetail(null);",
        "setDetailLoading(false);",
        "!detail && selectedWafer",
        "重试加载",
    ):
        assert token in fdc_view

    # 6. Backend negative wafer switch + Write -> Read-Back closed loop
    db_path = tmp_path / "round63_p1_25.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-R63-001",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.9,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 边缘环异常（Round 63 写后读闭环）",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环并复测"]},
            "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        },
        trace=[],
        usage={"llm_calls": 1, "vlm_calls": 0, "total_tokens": 140, "total_latency_ms": 120},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)

    class _FakeNotFoundResp:
        status_code = 404
        headers = {"content-type": "application/json"}
        content = json.dumps({"detail": "FDC wafer MISSING-WAFER not found"}).encode("utf-8")

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, method: str, url: str, headers=None, content=None):
            return _FakeNotFoundResp()

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="",
            sqlite_path=db_path,
            duckdb_path=PROJECT_ROOT / "data" / "yms_analytics.duckdb",
        ),
    )

    client = TestClient(app)

    # Negative: missing YMS & FDC wafer endpoints return structured 404 detail (triggers frontend stale-detail clear)
    yms_404 = client.get("/api/yms/wafers/DOES-NOT-EXIST-W99")
    assert yms_404.status_code == 404
    assert "detail" in yms_404.json()

    fdc_404 = client.get("/fdc-proxy/api/wafers/MISSING-WAFER")
    assert fdc_404.status_code == 404
    assert "MISSING-WAFER" in fdc_404.json().get("detail", "")

    # Write -> Read-Back: confirm analysis and read back persisted analysis + active case
    rev = client.post("/api/yms/analyses/YMS-R63-001/review", json={"decision": "confirmed"})
    assert rev.status_code == 200
    cid = rev.json().get("case_id")
    assert cid

    rec_back = client.get("/api/yms/analyses/YMS-R63-001")
    assert rec_back.status_code == 200
    assert rec_back.json()["status"] == "confirmed"

    cases_back = client.get("/api/yms/cases?status=active")
    assert cases_back.status_code == 200
    assert any(c["case_id"] == cid and c["analysis_id"] == "YMS-R63-001" for c in cases_back.json()["cases"])


def _run_tablist_nav_helper(key: str, current_index, tab_count) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "tablistNav.js").resolve().as_uri()
    script = (
        f"import {{ resolveNextTabIndex }} from '{util_url}';"
        "const [key, cur, count] = JSON.parse(process.argv[1]);"
        "console.log(JSON.stringify(resolveNextTabIndex(key, cur, count)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps([key, current_index, tab_count])],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_round66_p2_17_sparse_csv_parity_aria_tabpanels_contrast_and_chart_a11y(
    tmp_path, monkeypatch
) -> None:
    from dataclasses import replace
    from app.config import get_settings

    # 1. Sparse matrix CSV frontend-backend parity (no empty-cell left-shift distortion)
    sparse_csv = (
        ",,1,1,,\n"
        ",1,2,2,1,\n"
        "1,1,2,2,1,1\n"
        ",1,1,1,1,\n"
        ",,1,1,,\n"
    )
    local_sparse = _run_parse_wafer_csv_local(sparse_csv)
    backend_sparse = parse_wafer_csv(sparse_csv).tolist()
    assert local_sparse is not None
    assert local_sparse["waferMap"] == backend_sparse
    assert local_sparse["waferMap"] == [
        [0, 0, 1, 1, 0, 0],
        [0, 1, 2, 2, 1, 0],
        [1, 1, 2, 2, 1, 1],
        [0, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 0, 0],
    ]

    for extra_csv in (
        '"","1","","2"\n1,,2,1\n',
        "0,1,2,\n1,2,1,\n",
        ",,,\n,1,2\n1,1,1\n",
    ):
        loc = _run_parse_wafer_csv_local(extra_csv)
        assert loc is not None
        assert loc["waferMap"] == parse_wafer_csv(extra_csv).tolist()

    # Boundary & negative: oversized sparse row, non-numeric cell, empty coordinate cell -> null
    assert _run_parse_wafer_csv_local(",1,1,1,1\n1,1,1,1,1\n", max_dim=4) is None
    assert _run_parse_wafer_csv_local(",bad,1\n1,1,1\n") is None
    assert _run_parse_wafer_csv_local("x,y,status\n,1,fail\n1,1,pass\n") is None

    # 2. WAI-ARIA tablist keyboard navigation helper in Node (happy, wrap-around, Home/End, negative)
    assert _run_tablist_nav_helper("ArrowRight", 0, 2) == 1
    assert _run_tablist_nav_helper("ArrowRight", 1, 2) == 0
    assert _run_tablist_nav_helper("ArrowLeft", 0, 2) == 1
    assert _run_tablist_nav_helper("ArrowLeft", 1, 2) == 0
    assert _run_tablist_nav_helper("Home", 1, 3) == 0
    assert _run_tablist_nav_helper("End", 0, 3) == 2
    assert _run_tablist_nav_helper("Enter", 0, 2) is None
    assert _run_tablist_nav_helper("Tab", 0, 2) is None
    assert _run_tablist_nav_helper("ArrowRight", 0, 0) is None
    assert _run_tablist_nav_helper("ArrowRight", -1, 2) == 1

    # 3. Frontend contracts: ARIA tabpanel, keyboard nav, light-mode contrast & chart keyboard A11y
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    registry_view = (FRONTEND_SRC / "components" / "AgentRegistryView.jsx").read_text(encoding="utf-8")

    for token in (
        'import { resolveNextTabIndex } from "./utils/tablistNav.js"',
        "ymsTabRefs",
        'id="yms-tab-diagnose"',
        'aria-controls="yms-panel-diagnose"',
        'id="yms-tab-kb-cases"',
        'aria-controls="yms-panel-kb-cases"',
        'tabIndex={ymsSubTab === "diagnose" ? 0 : -1}',
        'tabIndex={ymsSubTab === "kb_cases" ? 0 : -1}',
        'id="yms-panel-kb-cases"',
        'id="yms-panel-diagnose"',
        'role="tabpanel"',
        'aria-labelledby="yms-tab-kb-cases"',
        'aria-labelledby="yms-tab-diagnose"',
    ):
        assert token in app_jsx
    assert 'text-[10px] text-slate-400 font-mono' not in app_jsx
    assert 'text-[10px] text-slate-400">未接入' not in app_jsx

    for token in (
        'import { resolveNextTabIndex } from "../utils/tablistNav.js"',
        "fdcTabRefs",
        'id="fdc-tab-diagnose"',
        'aria-controls="fdc-panel-diagnose"',
        'id="fdc-tab-kb-settings"',
        'aria-controls="fdc-panel-kb-settings"',
        'tabIndex={subTab === "diagnose" ? 0 : -1}',
        'tabIndex={subTab === "kb_settings" ? 0 : -1}',
        'id="fdc-panel-kb-settings"',
        'id="fdc-panel-diagnose"',
        'role="tabpanel"',
        'aria-labelledby="fdc-tab-kb-settings"',
        'aria-labelledby="fdc-tab-diagnose"',
    ):
        assert token in fdc_view
    assert "text-slate-400 dark:text-slate-500" not in fdc_view

    for token in (
        "activeLatencyId",
        "activeTokenId",
        "pinnedLatencyId",
        "hoveredLatencyId",
        'role="list"',
        'role="listitem"',
        "aria-label={detailLabel}",
        "aria-pressed={isPinned}",
        "onFocus={() => setHoveredLatencyId(item.analysis_id)}",
        "onFocus={() => setHoveredTokenId(item.analysis_id)}",
        "查看单次分析延迟与路由详情",
        "查看单次 Token 与估算成本",
    ):
        assert token in registry_view
    assert "text-slate-400 dark:text-slate-500" not in registry_view

    # 4. Write -> Read-Back closed loop: sparse CSV upload -> stream -> trace snapshot geometry -> confirm -> observability trend
    db_path = tmp_path / "round66_p2_17.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(
        get_settings(),
        sqlite_path=db_path,
        deepseek_api_key="",
        vlm_api_key="",
        vision_vlm_enabled=False,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    stream_resp = client.post(
        "/api/yms/analyses/stream",
        json={"csv_text": sparse_csv, "wafer_id": "SPARSE-R66-W01", "lot_id": "CUSTOM_UPLOAD"},
    )
    assert stream_resp.status_code == 200
    events = _run_sse_helper("chunks", {"chunks": [stream_resp.text], "flush": True})["events"]
    done_evts = [e["data"] for e in events if e["event"] == "done"]
    assert len(done_evts) == 1
    aid = done_evts[0]["analysis_id"]
    assert aid

    # Read back persisted analysis and verify wafer_map_snapshot preserved exact unshifted sparse geometry
    rec_resp = client.get(f"/api/yms/analyses/{aid}")
    assert rec_resp.status_code == 200
    rec_body = rec_resp.json()
    classify_node = next(n["data"] for n in rec_body["trace"] if n["node"] == "ingest_and_classify")
    snap = classify_node["wafer_map_snapshot"]
    assert snap["rows"] == 5 and snap["cols"] == 6
    assert snap["data"] == ["001100", "012210", "112211", "011110", "001100"]

    # Confirm review -> read back active case & observability trend
    rev = client.post(f"/api/yms/analyses/{aid}/review", json={"decision": "confirmed"})
    assert rev.status_code == 200
    cid = rev.json()["case_id"]
    assert cid
    cases_back = client.get("/api/yms/cases?status=active").json()
    assert any(c["case_id"] == cid and c["analysis_id"] == aid for c in cases_back["cases"])
    obs_back = client.get("/api/hub/observability").json()
    assert any(item["analysis_id"] == aid for item in obs_back["recent_trend"])


def _run_http_error_extract(payload, status: int = 500) -> str:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "httpError.js").resolve().as_uri()
    script = (
        f"import {{ extractErrorMessage }} from '{util_url}';"
        "const payload = JSON.parse(process.argv[1]);"
        "const status = Number(process.argv[2]);"
        "console.log(JSON.stringify(extractErrorMessage(payload, status)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(payload), str(status)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def _run_trace_routing_extract(trace) -> list:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "traceReplay.js").resolve().as_uri()
    script = (
        f"import {{ extractWaferRoutingFromTrace }} from '{util_url}';"
        "const trace = JSON.parse(process.argv[1]);"
        "console.log(JSON.stringify(extractWaferRoutingFromTrace(trace)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(trace)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_round69_perspective_a_http_error_422_html_workbench_replay_and_fdc_hitl_closed_loop(
    tmp_path,
    monkeypatch,
) -> None:
    from dataclasses import replace
    from app.config import get_settings

    # 1. Happy path + boundary + negative: httpError.js parses FastAPI 422 arrays & shields raw HTML
    pydantic_422 = json.dumps(
        {
            "detail": [
                {"loc": ["body", "question"], "msg": "String should have at most 1000 characters", "type": "string_too_long"},
                {"loc": ["body", "history", 0, "role"], "msg": "Input should be 'user' or 'assistant'", "type": "literal_error"},
                {"loc": ["body", "question"], "msg": "String should have at most 1000 characters", "type": "string_too_long"},
                {"loc": ["query", "limit"], "msg": "Input should be <= 50", "type": "less_than_equal"},
                {"loc": ["body", "extra"], "msg": "Fourth item should be capped", "type": "extra"},
            ]
        }
    )
    msg_422 = _run_http_error_extract(pydantic_422, 422)
    assert "question: String should have at most 1000 characters" in msg_422
    assert "history.0.role: Input should be 'user' or 'assistant'" in msg_422
    assert "limit: Input should be <= 50" in msg_422
    assert "Fourth item should be capped" not in msg_422
    assert not msg_422.startswith("{")

    assert _run_http_error_extract(
        "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head><body><h1>502</h1></body></html>",
        502,
    ) == "502 Bad Gateway"
    assert _run_http_error_extract("<html><body><div>Upstream Timeout</div></body></html>", 504) == "HTTP 504"
    long_plain = _run_http_error_extract("x" * 300, 500)
    assert len(long_plain) == 240 and long_plain.endswith("...")
    assert _run_http_error_extract("", 503) == "HTTP 503"
    assert _run_http_error_extract(None, 500) == "HTTP 500"
    assert _run_http_error_extract(["not-an-object"], 422) == "HTTP 422"

    # 2. Boundary & empty state: extractWaferRoutingFromTrace handles missing/legacy/present wafer_routing
    assert _run_trace_routing_extract(None) == []
    assert _run_trace_routing_extract([{"node": "ingest_and_classify", "data": {"top1_label": "Edge-Ring"}}]) == []

    sample_routing = _run_trace_routing_extract(
        [
            {"node": "ingest_and_classify", "data": {"top1_label": "Edge-Ring", "top1_prob": 0.92}},
            {
                "node": "wafer_routing",
                "data": {
                    "steps": [
                        {"step_seq": 1, "step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
                    ]
                },
            },
        ]
    )
    assert len(sample_routing) == 1
    assert sample_routing[0]["chamber_id"] == "CH-B"

    # 3. Frontend contracts: App.jsx workbench replay fidelity, visited chamber badge & reload guards
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    case_feedback_js = (FRONTEND_SRC / "utils" / "caseFeedback.js").read_text(encoding="utf-8")
    for token in (
        "extractWaferRoutingFromTrace",
        "replayedRouting",
        "visitedChamberKeys",
        "本片实访",
        "reviewFeedback.isRejected",
        "linked_case_id: rec.linked_case_id || null",
        "rejection_reason: rec.rejection_reason || null",
        "buildReplayReviewFeedback",
        "buildExternalReviewFeedback",
        "const handleExternalAnalysisReviewed = (analysisId, decision, meta = {})",
        "waferDetail?.wafer_id !== selectedWaferId",
        "waferDetail?.wafer_id !== demo.waferId",
    ):
        assert token in app_jsx
    assert "该历史分析已确认并关联生效案例" in case_feedback_js
    assert "该历史分析已驳回标注" in case_feedback_js

    # 4. Frontend contracts: FdcWorkbenchView.jsx HITL mutual exclusion, persistent state, case jump & stale detail reload
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    for token in (
        "const [reviewDecision, setReviewDecision] = useState(\"\");",
        "const [promotedCaseId, setPromotedCaseId] = useState(\"\");",
        "if (reviewBusy || promoteBusy || !aid || reviewDecision === decision) return;",
        'if (promoteBusy || reviewBusy || !aid || promotedCaseId || reviewDecision === "rejected") return;',
        'disabled={reviewBusy || promoteBusy || reviewDecision === "confirmed"}',
        'disabled={reviewBusy || promoteBusy || reviewDecision === "rejected"}',
        'disabled={promoteBusy || reviewBusy || Boolean(promotedCaseId) || reviewDecision === "rejected"}',
        "前往 FDC 案例库查看",
        "(!detail || detail.is_local_preview || detail.wafer_id !== wid)",
        "(!detail || detail.is_local_preview || detail.wafer_id !== p.waferId)",
    ):
        assert token in fdc_view

    # 5. Live API negative 422 + Write -> Read-Back closed loop for workbench replay
    db_path = tmp_path / "round69_persp_a.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(
        get_settings(),
        sqlite_path=db_path,
        deepseek_api_key="",
        vlm_api_key="",
        vision_vlm_enabled=False,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    # Real FastAPI Pydantic 422 parsed by Node extractErrorMessage -> readable field error, not bare HTTP 422
    bad_stream = client.post(
        "/api/yms/analyses/stream",
        json={"wafer_id": "LOT-202612-01-W01", "force_deep": ["invalid"]},
    )
    assert bad_stream.status_code == 422
    parsed_bad = _run_http_error_extract(bad_stream.text, bad_stream.status_code)
    assert parsed_bad != "HTTP 422"
    assert "force_deep" in parsed_bad

    # Write -> Read-Back: stream DuckDB wafer -> read persisted wafer_routing -> confirm -> reject -> replay fields
    stream_resp = client.post(
        "/api/yms/analyses/stream",
        json={"wafer_id": "LOT-202612-01-W01", "force_deep": True},
    )
    assert stream_resp.status_code == 200
    events = _run_sse_helper("chunks", {"chunks": [stream_resp.text], "flush": True})["events"]
    done_evts = [e["data"] for e in events if e["event"] == "done"]
    assert len(done_evts) == 1
    aid = done_evts[0]["analysis_id"]

    rec_pending = client.get(f"/api/yms/analyses/{aid}")
    assert rec_pending.status_code == 200
    replayed_routing = _run_trace_routing_extract(rec_pending.json()["trace"])
    assert len(replayed_routing) > 0
    assert any(n["node"] == "commonality_engine" for n in rec_pending.json()["trace"])

    # Confirm -> read back linked_case_id for workbench replay
    conf = client.post(f"/api/yms/analyses/{aid}/review", json={"decision": "confirmed"})
    assert conf.status_code == 200
    cid = conf.json()["case_id"]
    rec_conf = client.get(f"/api/yms/analyses/{aid}").json()
    assert rec_conf["status"] == "confirmed"
    assert rec_conf["linked_case_id"] == cid

    # Reject -> read back rejection_reason & cleared linked_case_id for workbench replay
    rej = client.post(
        f"/api/yms/analyses/{aid}/review",
        json={"decision": "rejected", "rejection_reason": "共性归因偏差"},
    )
    assert rej.status_code == 200
    rec_rej = client.get(f"/api/yms/analyses/{aid}").json()
    assert rec_rej["status"] == "rejected"
    assert rec_rej["rejection_reason"] == "共性归因偏差"
    assert rec_rej["linked_case_id"] is None


def _run_trend_chart_helper(fn_name: str, args: list) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "trendChartState.js").resolve().as_uri()
    script = (
        f"import * as mod from '{util_url}';"
        "const fnName = process.argv[1];"
        "const args = JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify(mod[fnName](...args)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, fn_name, json.dumps(args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_round71_p1_26_sticky_sidebar_trend_bar_pin_hit_target_and_fdc_empty_array_guards(
    tmp_path,
    monkeypatch,
) -> None:
    # 1. Happy path: Node verification of hover/focus + click-to-pin state transitions (no hover+click cancellation)
    trend_items = [
        {"analysis_id": "ANA-001", "latency_ms": 12, "total_tokens": 0},
        {"analysis_id": "ANA-002", "latency_ms": 480, "total_tokens": 920},
    ]
    hovered = "ANA-001"
    pinned = None
    # Clicking a currently hovered bar pins it instead of canceling itself
    pinned = _run_trend_chart_helper("togglePinnedBarId", [pinned, "ANA-001"])
    assert pinned == "ANA-001"
    assert _run_trend_chart_helper("isBarPinned", [pinned, "ANA-001", trend_items]) is True
    assert _run_trend_chart_helper("resolveActiveBarId", [hovered, pinned, trend_items]) == "ANA-001"

    # Mouse leaves / blurs -> pinned selection remains active
    hovered = _run_trend_chart_helper("clearHoveredBarId", [hovered, "ANA-001"])
    assert hovered is None
    assert _run_trend_chart_helper("resolveActiveBarId", [hovered, pinned, trend_items]) == "ANA-001"

    # Hovering another bar previews it temporarily; leaving restores the pinned bar
    hovered = "ANA-002"
    assert _run_trend_chart_helper("resolveActiveBarId", [hovered, pinned, trend_items]) == "ANA-002"
    hovered = _run_trend_chart_helper("clearHoveredBarId", [hovered, "ANA-002"])
    assert hovered is None
    assert _run_trend_chart_helper("resolveActiveBarId", [hovered, pinned, trend_items]) == "ANA-001"

    # Clicking the already pinned bar again unpins cleanly
    pinned = _run_trend_chart_helper("togglePinnedBarId", [pinned, "ANA-001"])
    assert pinned is None
    assert _run_trend_chart_helper("isBarPinned", [pinned, "ANA-001", trend_items]) is False
    assert _run_trend_chart_helper("resolveActiveBarId", [hovered, pinned, trend_items]) is None

    # 2. Boundary & negative: empty/stale trend lists & invalid IDs
    assert _run_trend_chart_helper("resolveActiveBarId", ["STALE", "ANA-001", trend_items]) == "ANA-001"
    assert _run_trend_chart_helper("resolveActiveBarId", [None, "STALE", trend_items]) is None
    assert _run_trend_chart_helper("resolveActiveBarId", ["ANA-001", "ANA-001", []]) is None
    assert _run_trend_chart_helper("resolveActiveBarId", ["ANA-001", "ANA-001", None]) is None
    assert _run_trend_chart_helper("isBarPinned", ["STALE", "STALE", trend_items]) is False
    assert _run_trend_chart_helper("isBarPinned", [None, None, trend_items]) is False
    assert _run_trend_chart_helper("togglePinnedBarId", ["ANA-001", ""]) is None
    assert _run_trend_chart_helper("clearHoveredBarId", ["ANA-002", "ANA-001"]) == "ANA-002"

    # 3. Happy, boundary & negative: FDC empty-array truthy diagnosis & action box guards
    assert (
        _run_fdc_format_helper(
            "hasStructuredDiagnosisContent",
            [{"observations": ["压力尖峰 +6.1σ"], "possible_causes": [], "recommended_checks": []}],
        )
        is True
    )
    assert (
        _run_fdc_format_helper(
            "hasStructuredDiagnosisContent",
            [{"observations": [], "possible_causes": [{"text": "节流阀滞后"}], "recommended_checks": []}],
        )
        is True
    )
    assert (
        _run_fdc_format_helper(
            "hasStructuredDiagnosisContent",
            [{"observations": [], "possible_causes": [], "recommended_checks": ["核查背压"]}],
        )
        is True
    )
    # Empty arrays MUST NOT trick the UI into rendering a blank structured container
    empty_structured = {
        "observations": [],
        "possible_causes": [],
        "recommended_checks": [],
        "summary": "当前晶圆波形处于正常基线范围内",
    }
    assert _run_fdc_format_helper("hasStructuredDiagnosisContent", [empty_structured]) is False
    assert (
        _run_fdc_format_helper("formatDiagnosisFallbackSummary", [empty_structured])
        == "当前晶圆波形处于正常基线范围内"
    )
    # Malformed non-array truthy fields or non-object payloads must safely return False
    for bad_diag in (
        {"observations": "none", "possible_causes": {}, "recommended_checks": 1},
        {},
        None,
        "summary text",
        [],
    ):
        assert _run_fdc_format_helper("hasStructuredDiagnosisContent", [bad_diag]) is False

    # Recommended actions: empty recommended_actions falls through to non-empty actions; both empty -> []
    assert _run_fdc_format_helper(
        "resolveRecommendedActions",
        [{"recommended_actions": ["清洗腔室"], "actions": ["备用动作"]}],
    ) == ["清洗腔室"]
    assert _run_fdc_format_helper(
        "resolveRecommendedActions",
        [{"recommended_actions": [], "actions": ["检查 Vat Valve 阀位"]}],
    ) == ["检查 Vat Valve 阀位"]
    for empty_actions in (
        {"recommended_actions": [], "actions": []},
        {"recommended_actions": "not-an-array", "actions": None},
        {},
        None,
        [],
    ):
        assert _run_fdc_format_helper("resolveRecommendedActions", [empty_actions]) == []

    # 4. Frontend layout, touch-target, hover/pin & empty-array guard contracts
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    registry_view = (FRONTEND_SRC / "components" / "AgentRegistryView.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")

    # Desktop sidebar pinned to viewport height (keeps theme toggle inside initial fold)
    assert "md:static md:inset-auto" not in app_jsx
    for token in (
        "md:sticky md:inset-auto md:top-0 md:h-screen md:self-start md:z-auto md:shadow-none",
        'className="flex-1 min-h-0 overflow-y-auto p-2 space-y-1"',
        'className="shrink-0 p-2 border-t border-slate-200 dark:border-slate-800 space-y-1"',
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500",
    ):
        assert token in app_jsx

    # AgentRegistryView: full-height >=44px button target + inner visual bar + separated hover/pin state
    for token in (
        'from "../utils/trendChartState.js"',
        "const [pinnedLatencyId, setPinnedLatencyId] = useState(null);",
        "const [hoveredLatencyId, setHoveredLatencyId] = useState(null);",
        "const [pinnedTokenId, setPinnedTokenId] = useState(null);",
        "const [hoveredTokenId, setHoveredTokenId] = useState(null);",
        "resolveActiveBarId(hoveredLatencyId, pinnedLatencyId, recentTrend)",
        "resolveActiveBarId(hoveredTokenId, pinnedTokenId, recentTrend)",
        "togglePinnedBarId(prev, item.analysis_id)",
        "clearHoveredBarId(prev, item.analysis_id)",
        "w-full h-full min-h-[44px] flex flex-col items-center justify-end",
        'aria-hidden="true"',
        "min-h-[4px] rounded-t",
        "[已锁定] ",
    ):
        assert token in registry_view
    # Button itself must NOT be sized to style={{ height: `${pct}%` }} (the old 3.2px tiny target bug)
    assert 'onClick={() => setActiveLatencyId' not in registry_view
    assert 'onClick={() => setActiveTokenId' not in registry_view

    # FdcWorkbenchView: structured diagnosis & recommended actions guarded against truthy empty arrays
    for token in (
        "hasStructuredDiagnosisContent",
        "resolveRecommendedActions",
        "const hasStructuredDiag = hasStructuredDiagnosisContent(diag);",
        "const recommendedActions = resolveRecommendedActions(diag);",
        "{hasStructuredDiag ? (",
        "{recommendedActions.length > 0 && (",
    ):
        assert token in fdc_view
    assert "diag && (diag.observations || diag.possible_causes || diag.recommended_checks)" not in fdc_view
    assert "Array.isArray(diag?.recommended_actions || diag?.actions)" not in fdc_view

    # 5. Write -> Read-Back closed loop: persist fast-pass (0-token) & deep analyses -> /api/hub/observability -> Node trendChartState
    db_path = tmp_path / "round71_p1_26.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-R71-FAST",
        wafer_id="LOT-202612-06-W01",
        lot_id="LOT-202612-06",
        vision_route="onnx_fast_pass",
        final_pattern="none",
        yield_pct=98.2,
        status="fast_pass",
        report={
            "defect_pattern": "none",
            "executive_summary": "0-Token 快路径放行",
            "root_cause_hypotheses": [],
            "eight_d_draft": {"d3_containment": [], "d5_corrective_actions": []},
        },
        trace=[],
        usage={"llm_calls": 0, "vlm_calls": 0, "total_tokens": 0, "total_latency_ms": 2},
    )
    sdb.save_analysis(
        analysis_id="YMS-R71-DEEP",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=77.4,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 边缘环共性异常",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
        },
        trace=[],
        usage={"llm_calls": 2, "vlm_calls": 0, "total_tokens": 640, "total_latency_ms": 520},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    obs_resp = client.get("/api/hub/observability")
    assert obs_resp.status_code == 200
    recent_trend = obs_resp.json()["recent_trend"]
    ids_in_trend = [item["analysis_id"] for item in recent_trend]
    assert "YMS-R71-FAST" in ids_in_trend
    assert "YMS-R71-DEEP" in ids_in_trend
    # Verify real 0-token bar can be pinned and resolved via Node helper without self-canceling
    pinned_fast = _run_trend_chart_helper("togglePinnedBarId", [None, "YMS-R71-FAST"])
    assert pinned_fast == "YMS-R71-FAST"
    assert _run_trend_chart_helper("isBarPinned", [pinned_fast, "YMS-R71-FAST", recent_trend]) is True
    assert _run_trend_chart_helper("resolveActiveBarId", [None, pinned_fast, recent_trend]) == "YMS-R71-FAST"


def _run_focus_case_helper(fn_name: str, args: list) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "analysisLocate.js").resolve().as_uri()
    script = (
        f"import * as mod from '{util_url}';"
        "const fnName = process.argv[1];"
        "const args = JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify(mod[fnName](...args)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, fn_name, json.dumps(args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def _run_fdc_error_state_helper(fn_name: str, args: list) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "fdcErrorState.js").resolve().as_uri()
    script = (
        f"import * as mod from '{util_url}';"
        "const fnName = process.argv[1];"
        "const args = JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify(mod[fnName](...args)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, fn_name, json.dumps(args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_round73_p1_29_stale_focus_case_fdc_scoped_errors_and_revoke_await_lock(
    tmp_path,
    monkeypatch,
) -> None:
    # 1. Happy path + boundary + negative: shouldConsumeFocusCaseTarget prevents tab re-entry hijack
    first = _run_focus_case_helper(
        "shouldConsumeFocusCaseTarget",
        [True, {"caseId": "CASE-001", "seq": 1}, None],
    )
    assert first == {"shouldConsume": True, "key": "CASE-001::1"}

    # Leaving tab (active=False) and returning (active=True) with same focusCaseTarget MUST NOT re-trigger
    hidden = _run_focus_case_helper(
        "shouldConsumeFocusCaseTarget",
        [False, {"caseId": "CASE-001", "seq": 1}, first["key"]],
    )
    assert hidden == {"shouldConsume": False, "key": None}
    reentered = _run_focus_case_helper(
        "shouldConsumeFocusCaseTarget",
        [True, {"caseId": "CASE-001", "seq": 1}, first["key"]],
    )
    assert reentered == {"shouldConsume": False, "key": "CASE-001::1"}

    # Explicit new jump to the SAME caseId with incremented seq MUST trigger cleanly
    second_jump = _run_focus_case_helper(
        "shouldConsumeFocusCaseTarget",
        [True, {"caseId": "CASE-001", "seq": 2}, first["key"]],
    )
    assert second_jump == {"shouldConsume": True, "key": "CASE-001::2"}

    # Legacy target without seq still consumes once and deduplicates on re-entry
    legacy_first = _run_focus_case_helper(
        "shouldConsumeFocusCaseTarget",
        [True, {"caseId": "CASE-LEGACY"}, None],
    )
    assert legacy_first == {"shouldConsume": True, "key": "CASE-LEGACY"}
    legacy_again = _run_focus_case_helper(
        "shouldConsumeFocusCaseTarget",
        [True, {"caseId": "CASE-LEGACY"}, legacy_first["key"]],
    )
    assert legacy_again == {"shouldConsume": False, "key": "CASE-LEGACY"}

    # Hidden tab before first consumption must defer until active=True
    deferred = _run_focus_case_helper(
        "shouldConsumeFocusCaseTarget",
        [False, {"caseId": "CASE-002", "seq": 3}, None],
    )
    assert deferred == {"shouldConsume": False, "key": None}

    # Negative / malformed focusCaseTarget inputs
    for bad_target in (None, {}, {"caseId": ""}, {"caseId": "   "}, {"caseId": 123}, "CASE-001"):
        res = _run_focus_case_helper("shouldConsumeFocusCaseTarget", [True, bad_target, None])
        assert res == {"shouldConsume": False, "key": None}

    # 2. Happy path + boundary + negative: fdcErrorState isolates SSE error from concurrent detail/channel/alarm fetches
    errs = _run_fdc_error_state_helper("createEmptyFdcErrors", [])
    assert _run_fdc_error_state_helper("getActiveFdcErrorEntries", [errs]) == []

    # Simulate preset jump race: SSE fails fast -> detail fetch resolves 200 OK later -> SSE error MUST survive
    errs = _run_fdc_error_state_helper("setScopedFdcError", [errs, "analysis", "FDC SSE 失败：服务繁忙"])
    errs = _run_fdc_error_state_helper("setScopedFdcError", [errs, "detail", ""])
    errs = _run_fdc_error_state_helper("setScopedFdcError", [errs, "channel", ""])
    errs = _run_fdc_error_state_helper("setScopedFdcError", [errs, "alarms", ""])
    active_entries = _run_fdc_error_state_helper("getActiveFdcErrorEntries", [errs])
    assert active_entries == [{"scope": "analysis", "message": "FDC SSE 失败：服务繁忙"}]

    # Concurrent alarms + analysis errors coexist independently without overwriting each other
    errs = _run_fdc_error_state_helper("setScopedFdcError", [errs, "alarms", "无法连接 FDC 服务: 503"])
    errs = _run_fdc_error_state_helper("setScopedFdcError", [errs, "channel", "加载传感器通道失败: 404"])
    active_multi = _run_fdc_error_state_helper("getActiveFdcErrorEntries", [errs])
    assert [e["scope"] for e in active_multi] == ["alarms", "channel", "analysis"]

    # Same-wafer streaming reload clears only detail & channel, keeping analysis & alarms intact
    errs_same_stream = _run_fdc_error_state_helper("clearScopedFdcErrors", [errs, ["detail", "channel"]])
    assert [e["scope"] for e in _run_fdc_error_state_helper("getActiveFdcErrorEntries", [errs_same_stream])] == [
        "alarms",
        "analysis",
    ]

    # Switching to another wafer clears wafer-scoped errors while preserving alarms error
    errs_switched = _run_fdc_error_state_helper(
        "clearScopedFdcErrors", [errs, ["detail", "channel", "analysis", "followup"]]
    )
    assert _run_fdc_error_state_helper("getActiveFdcErrorEntries", [errs_switched]) == [
        {"scope": "alarms", "message": "无法连接 FDC 服务: 503"}
    ]

    # Negative / malformed inputs for fdcErrorState
    assert _run_fdc_error_state_helper("setScopedFdcError", [errs_switched, "unknown_scope", "boom"]) == errs_switched
    assert _run_fdc_error_state_helper("setScopedFdcError", [None, "analysis", "  SSE 错误  "])["analysis"] == "SSE 错误"
    assert _run_fdc_error_state_helper("setScopedFdcError", [errs_switched, "alarms", {"bad": 1}])["alarms"] == ""
    assert _run_fdc_error_state_helper("clearScopedFdcErrors", [errs_switched, []]) == errs_switched
    assert _run_fdc_error_state_helper("getActiveFdcErrorEntries", [None]) == []

    # 3. Frontend contracts: YmsCaseKnowledgeView, App, and FdcWorkbenchView
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")

    for token in (
        "const focusCaseSeqRef = useRef(0);",
        "focusCaseSeqRef.current += 1;",
        "onFocusCaseConsumed=",
    ):
        assert token in app_jsx

    for token in (
        "shouldConsumeFocusCaseTarget",
        "onFocusCaseConsumed",
        "lastConsumedFocusKeyRef",
        "actionBusyRef",
        "lastConsumedFocusKeyRef.current = decision.key;",
        "onFocusCaseConsumed?.(focusCaseTarget);",
    ):
        assert token in kb_view
    # Manual tab switch and filter input must clear unfulfilled pendingScrollCaseRef
    assert kb_view.count("pendingScrollCaseRef.current = null;") >= 5

    for token in (
        'from "../utils/fdcErrorState.js"',
        "createEmptyFdcErrors",
        "setScopedFdcError",
        "clearScopedFdcErrors",
        "getActiveFdcErrorEntries",
        "const fdcCaseBusyRef = useRef(false);",
        "if (fdcCaseBusyRef.current) return;",
        "fdcCaseBusyRef.current = true;",
        "fdcCaseBusyRef.current = false;",
        "data-error-scope={scope}",
        'scope === "detail" && !detail && selectedWafer',
        'scope === "alarms"',
        'aria-label="关闭此错误提示"',
        'setScopedErr("detail", "")',
        'setScopedErr("channel", "")',
        'setScopedErr("alarms", "")',
        'clearScopedErrs(["analysis", "followup"])',
        'clearScopedErrs(["detail", "channel", "analysis", "followup"])',
        "await loadKbAndSettings();",
    ):
        assert token in fdc_view
    # Monolithic shared err state must be completely eliminated from FdcWorkbenchView
    assert "const [err, setErr]" not in fdc_view
    assert "setErr(" not in fdc_view
    # Both handleFdcRevoke and handleFdcRestore MUST await Promise.all([loadKbAndSettings(), ...]) before unlocking
    assert fdc_view.count("await Promise.all([") >= 2
    assert fdc_view.count("loadKbAndSettings(),") >= 2
    assert fdc_view.count("kbSearched ? handleKbSearch(kbQuery) : Promise.resolve()") >= 2

    # 4. Write -> Read-Back closed loop: confirm -> focus jump key -> revoke -> restore read-back (YMS + FDC Hub)
    db_path = tmp_path / "round73_p1_29.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-R73-001",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=76.5,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "Round 73 案例跳转一次性消费与 FDC 作废恢复闭环验证",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环并复测"]},
            "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        },
        trace=[],
        usage={"llm_calls": 1, "vlm_calls": 0, "total_tokens": 130, "total_latency_ms": 110},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)

    fdc_live_cases: list[dict] = [
        {
            "chunk_id": "case-r73-001",
            "title": "Pressure 闭环震荡排查",
            "subsystem": "vacuum_pressure",
            "text": "节流阀响应滞后，清洗阀体后恢复。",
        }
    ]

    class _FakeFdcResp:
        def __init__(self, status_code: int, payload) -> None:
            self.status_code = status_code
            self._payload = payload
            self.headers = {"content-type": "application/json"}
            self.content = json.dumps(payload).encode("utf-8")
            self.text = self.content.decode("utf-8")

        def json(self):
            return self._payload

    class _FakeFdcAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, headers=None, **kwargs):
            if url.endswith("/api/knowledge/chunks"):
                return _FakeFdcResp(200, list(fdc_live_cases))
            return _FakeFdcResp(404, {"detail": "not found"})

        async def delete(self, url: str, headers=None, **kwargs):
            cid = url.rsplit("/", 1)[-1]
            before = len(fdc_live_cases)
            fdc_live_cases[:] = [c for c in fdc_live_cases if c["chunk_id"] != cid]
            if len(fdc_live_cases) == before:
                return _FakeFdcResp(404, {"detail": f"case {cid} not found"})
            return _FakeFdcResp(200, {"ok": True, "deleted": cid})

        async def post(self, url: str, headers=None, json=None, **kwargs):
            if url.endswith("/api/knowledge/chunks") and isinstance(json, dict):
                fdc_live_cases.append(
                    {
                        "chunk_id": json.get("chunk_id", "case-r73-001"),
                        "title": json.get("title", ""),
                        "subsystem": json.get("subsystem", "vacuum_pressure"),
                        "text": json.get("body", ""),
                    }
                )
                return _FakeFdcResp(200, {"ok": True, "restored": json.get("chunk_id")})
            return _FakeFdcResp(404, {"detail": "not found"})

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeFdcAsyncClient)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            fdc_base_url="http://fdc.invalid:8001",
            fdc_admin_api_key="test-fdc-key",
            sqlite_path=db_path,
            duckdb_path=PROJECT_ROOT / "data" / "yms_analytics.duckdb",
            cors_allow_origins=("*",),
        ),
    )

    client = TestClient(app)

    # YMS confirm -> obtain real case_id -> verify one-shot focus target consumption -> revoke/restore read-back
    conf = client.post("/api/yms/analyses/YMS-R73-001/review", json={"decision": "confirmed"})
    assert conf.status_code == 200
    cid = conf.json()["case_id"]
    assert cid
    jump_once = _run_focus_case_helper("shouldConsumeFocusCaseTarget", [True, {"caseId": cid, "seq": 1}, None])
    assert jump_once["shouldConsume"] is True
    assert (
        _run_focus_case_helper(
            "shouldConsumeFocusCaseTarget", [True, {"caseId": cid, "seq": 1}, jump_once["key"]]
        )["shouldConsume"]
        is False
    )

    # FDC Hub case revoke -> read-back (now in revoked bucket) -> restore -> read-back (back in active bucket)
    rev_fdc = client.post("/api/hub/fdc/cases/case-r73-001/revoke", json={"reason": "工艺参数已更新"})
    assert rev_fdc.status_code == 200
    after_revoke = client.get("/api/hub/fdc/cases").json()
    assert after_revoke["fdc_connected"] is True
    assert all(c["chunk_id"] != "case-r73-001" for c in after_revoke["active"])
    assert any(c["chunk_id"] == "case-r73-001" for c in after_revoke["revoked"])

    res_fdc = client.post("/api/hub/fdc/cases/case-r73-001/restore")
    assert res_fdc.status_code == 200
    after_restore = client.get("/api/hub/fdc/cases").json()
    assert any(c["chunk_id"] == "case-r73-001" for c in after_restore["active"])
    assert all(c["chunk_id"] != "case-r73-001" for c in after_restore["revoked"])


def _run_focus_trap_helper(fn_name: str, args: list) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "focusTrap.js").resolve().as_uri()
    script = (
        f"import * as mod from '{util_url}';"
        "const fnName = process.argv[1];"
        "const args = JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify(mod[fnName](...args)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, fn_name, json.dumps(args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_round76_p2_18_fdc_dual_tabpanel_unique_main_mobile_focus_trap_and_contrast(
    tmp_path,
    monkeypatch,
) -> None:
    import re

    # 1. Happy path + boundary + negative: focusTrap.js in Node
    assert _run_focus_trap_helper("getNextFocusTrapIndex", [4, 3, False]) == {
        "action": "focus_index",
        "index": 0,
    }
    assert _run_focus_trap_helper("getNextFocusTrapIndex", [4, 0, True]) == {
        "action": "focus_index",
        "index": 3,
    }
    assert _run_focus_trap_helper("getNextFocusTrapIndex", [4, 1, False]) == {
        "action": "allow_default",
    }
    assert _run_focus_trap_helper("getNextFocusTrapIndex", [4, 2, True]) == {
        "action": "allow_default",
    }
    # Focus outside container pulls back to first (Tab) or last (Shift+Tab)
    assert _run_focus_trap_helper("getNextFocusTrapIndex", [3, -1, False]) == {
        "action": "focus_index",
        "index": 0,
    }
    assert _run_focus_trap_helper("getNextFocusTrapIndex", [3, -1, True]) == {
        "action": "focus_index",
        "index": 2,
    }
    # Single focusable wraps cleanly; zero/malformed count falls back to container focus
    assert _run_focus_trap_helper("getNextFocusTrapIndex", [1, 0, False]) == {
        "action": "focus_index",
        "index": 0,
    }
    assert _run_focus_trap_helper("getNextFocusTrapIndex", [1, 0, True]) == {
        "action": "focus_index",
        "index": 0,
    }
    for bad_count in (0, -2, None, "3", 1.5):
        assert _run_focus_trap_helper("getNextFocusTrapIndex", [bad_count, 0, False]) == {
            "action": "focus_container",
        }
    # Out-of-bounds activeIndex treated as outside container
    assert _run_focus_trap_helper("getNextFocusTrapIndex", [3, 99, False]) == {
        "action": "focus_index",
        "index": 0,
    }

    # Child Esc isolation helper: only true when active && hasTarget && !modalBlocked
    assert (
        _run_focus_trap_helper(
            "shouldHandleChildEscape",
            [{"active": True, "hasTarget": True, "modalBlocked": False}],
        )
        is True
    )
    for blocked_case in (
        {"active": True, "hasTarget": True, "modalBlocked": True},
        {"active": False, "hasTarget": True, "modalBlocked": False},
        {"active": True, "hasTarget": False, "modalBlocked": False},
        {},
    ):
        assert _run_focus_trap_helper("shouldHandleChildEscape", [blocked_case]) is False

    # 2. Frontend contracts: dual mounted FDC tabpanels, unique <main> landmark across all 5 views,
    #    mobile nav drawer Tab trap & child Esc isolation
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")

    # FDC dual tabpanel DOM mounting eliminates dangling aria-controls
    assert not re.search(
        r'subTab\s*===\s*"(?:kb_settings|diagnose)"\s*&&\s*\(\s*<div[^>]*id="fdc-panel-',
        fdc_view,
    )
    assert '{subTab === "kb_settings" && (' not in fdc_view
    for token in (
        'id="fdc-panel-kb-settings"',
        'hidden={subTab !== "kb_settings"}',
        'id="fdc-panel-diagnose"',
        'hidden={subTab !== "diagnose"}',
        'className={subTab === "diagnose" ? "flex-1 flex flex-col" : "hidden"}',
    ):
        assert token in fdc_view

    # Strictly ONE <main> landmark across the entire app, wrapping all 5 views (registry, fdc x2, yms x2)
    jsx_files = [FRONTEND_SRC / "App.jsx", *(FRONTEND_SRC / "components").glob("*.jsx")]
    main_tag_counts = {p.name: len(re.findall(r"<main\b", p.read_text(encoding="utf-8"))) for p in jsx_files}
    assert sum(main_tag_counts.values()) == 1, f"Expected exactly 1 <main> across all views, got {main_tag_counts}"
    assert main_tag_counts["App.jsx"] == 1
    assert '<main id="fab-main-content" className="flex-1 flex flex-col min-w-0">' in app_jsx
    main_start = app_jsx.index('<main id="fab-main-content"')
    main_end = app_jsx.index("</main>", main_start)
    main_body = app_jsx[main_start:main_end]
    for view_component in ("<AgentRegistryView", "<FdcWorkbenchView", "<YmsCaseKnowledgeView", "yms-panel-diagnose"):
        assert view_component in main_body

    # Mobile navigation drawer Tab focus trap + modalBlocked propagation + child Esc isolation
    for token in (
        'from "./utils/focusTrap.js"',
        "asideDrawerRef",
        "const modalOverlayOpen = Boolean(fdcDrawerTarget || mobileDrawerOpen);",
        "tabIndex={mobileDrawerOpen ? -1 : undefined}",
        'if (e.key === "Tab" && container)',
        "getNextFocusTrapIndex(focusables.length, activeIdx, e.shiftKey)",
        "if (mobileDrawerOpen) return undefined;",
        "modalBlocked={modalOverlayOpen}",
    ):
        assert token in app_jsx
    assert app_jsx.count("modalBlocked={modalOverlayOpen}") >= 2

    for token in (
        'from "../utils/focusTrap.js"',
        "modalBlocked = false",
        "shouldHandleChildEscape(",
    ):
        assert token in kb_view
        assert token in fdc_view

    for token in (
        'from "../utils/focusTrap.js"',
        "FOCUSABLE_SELECTOR",
        "getNextFocusTrapIndex(focusables.length, activeIdx, e.shiftKey)",
    ):
        assert token in fdc_drawer

    # 3. Contrast guard: zero residual low-contrast grays in YmsCaseKnowledgeView & FdcDrawer
    light_slate400_re = re.compile(r"(?<![a-z]:)text-slate-400\b")
    light_placeholder400_re = re.compile(r"(?<!dark:)placeholder:text-slate-400\b")
    bare_slate500_re = re.compile(r"(?<![a-z]:)text-slate-500\b")
    for name, src in (("YmsCaseKnowledgeView.jsx", kb_view), ("FdcDrawer.jsx", fdc_drawer)):
        assert not light_slate400_re.search(src), f"Residual light-mode text-slate-400 in {name}"
        assert "dark:text-slate-500" not in src, f"Residual dark:text-slate-500 in {name}"
        assert not light_placeholder400_re.search(src), f"Residual light placeholder:text-slate-400 in {name}"
        assert "dark:placeholder:text-slate-500" not in src, f"Residual dark:placeholder:text-slate-500 in {name}"
        for lineno, line in enumerate(src.splitlines(), start=1):
            if bare_slate500_re.search(line):
                assert "dark:text-slate-" in line, (
                    f"Bare text-slate-500 without dark:text-slate-* override at {name}:{lineno}: {line.strip()}"
                )

    # 4. Write -> Read-Back closed loop: confirm -> read cases/settings -> revoke -> read revoked bucket
    db_path = tmp_path / "round76_p2_18.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-R76-001",
        wafer_id="LOT-202612-01-W02",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.1,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "Round 76 无障碍与对比度升级写后读回归验证",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["核查聚焦环磨损状态"]},
            "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        },
        trace=[],
        usage={"llm_calls": 1, "vlm_calls": 0, "total_tokens": 110, "total_latency_ms": 95},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    settings_resp = client.get("/api/yms/settings")
    assert settings_resp.status_code == 200
    assert "bh_fdr_alpha" in settings_resp.json()

    conf_resp = client.post("/api/yms/analyses/YMS-R76-001/review", json={"decision": "confirmed"})
    assert conf_resp.status_code == 200
    cid = conf_resp.json()["case_id"]
    assert cid

    cases_active = client.get("/api/yms/cases?status=all").json()
    assert any(c["case_id"] == cid and (c.get("status") or "active") == "active" for c in cases_active["cases"])

    rev_resp = client.post(f"/api/yms/cases/{cid}/revoke", json={"reason": "Round 76 回归测试清理"})
    assert rev_resp.status_code == 200
    cases_revoked = client.get("/api/yms/cases?status=all").json()
    assert any(c["case_id"] == cid and c.get("status") == "revoked" for c in cases_revoked["cases"])


def _run_tool_call_summary_helper(fn_name: str, args: list) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "toolCallSummary.js").resolve().as_uri()
    script = (
        f"import * as mod from '{util_url}';"
        "const fnName = process.argv[1];"
        "const args = JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify(mod[fnName](...args)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, fn_name, json.dumps(args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_round79_perspective_a_tool_summary_contract_async_races_and_sync_locks(
    tmp_path,
    monkeypatch,
) -> None:
    from app.agent.tools import YmsToolExecutor
    from app.analytics.duckdb_store import YmsDuckDBStore

    # 1. Happy path + live backend->frontend field contract: YmsToolExecutor.find_similar_wafers returns `matches`
    ddb = YmsDuckDBStore(PROJECT_ROOT / "data" / "yms_analytics.duckdb")
    db_path = tmp_path / "round79_perspective_a.db"
    sdb = YmsSqliteStore(db_path)
    wafer_rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert wafer_rec and wafer_rec.get("feature_vec")

    executor = YmsToolExecutor(ddb, sdb, "LOT-202612-01-W01", wafer_rec["feature_vec"])
    sim_res = executor.execute("find_similar_wafers", {"top_k": 5})
    assert sim_res["ok"] is True
    assert len(sim_res["matches"]) == 5

    extracted = _run_tool_call_summary_helper("extractSimilarWaferMatches", [sim_res])
    assert len(extracted) == 5
    assert extracted[0]["wafer_id"] == sim_res["matches"][0]["wafer_id"]
    sim_summary = _run_tool_call_summary_helper(
        "formatToolCallSummary",
        [{"tool": "find_similar_wafers", "result": sim_res}],
    )
    assert "检索到 5 片历史相似晶圆" in sim_summary
    assert sim_res["matches"][0]["wafer_id"] in sim_summary
    assert "0 片" not in sim_summary

    # Verify other 4 tools happy-path summaries
    sql_summary = _run_tool_call_summary_helper(
        "formatToolCallSummary",
        [{"tool": "run_readonly_sql", "result": {"ok": True, "row_count": 3, "elapsed_ms": 12.5, "rows": []}}],
    )
    assert sql_summary == "返回 3 行（12.5 ms）"
    fdc_summary = _run_tool_call_summary_helper(
        "formatToolCallSummary",
        [
            {
                "tool": "query_fdc_equipment_health",
                "result": {
                    "ok": True,
                    "connected": True,
                    "fdc_wafer_id": "l3120",
                    "health_index": 34.2,
                    "top_variable": "Pressure",
                },
            }
        ],
    )
    assert fdc_summary == "命中 FDC 晶圆 l3120 · 健康度 34.2 · Top Pressure"
    hist_summary = _run_tool_call_summary_helper(
        "formatToolCallSummary",
        [
            {
                "tool": "inspect_commonality_detail",
                "result": {"ok": True, "step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "recent_records": [{}, {}]},
            }
        ],
    )
    assert hist_summary == "拉取 ETCH_MAIN/ETCH-03 近期 2 条 PM 与良率记录"

    # 2. Boundary & empty states (legacy key, empty list, missing fields without "undefined", PITFALL empty defect_type)
    assert (
        _run_tool_call_summary_helper(
            "formatToolCallSummary",
            [{"tool": "find_similar_wafers", "result": {"ok": True, "matches": []}}],
        )
        == "检索到 0 片历史相似晶圆"
    )
    legacy_sim = _run_tool_call_summary_helper(
        "formatToolCallSummary",
        [
            {
                "tool": "find_similar_wafers",
                "result": {
                    "ok": True,
                    "similar_wafers": [None, "bad", {"wafer_id": "W-LEGACY", "true_pattern": "Scratch"}],
                },
            }
        ],
    )
    assert legacy_sim == "检索到 1 片历史相似晶圆（Top: W-LEGACY / Scratch）"

    sparse_fdc = _run_tool_call_summary_helper(
        "formatToolCallSummary",
        [{"tool": "query_fdc_equipment_health", "result": {"ok": True, "connected": True}}],
    )
    assert "undefined" not in sparse_fdc and "null" not in sparse_fdc
    assert (
        _run_tool_call_summary_helper(
            "formatToolCallSummary",
            [{"tool": "query_fdc_equipment_health", "result": {"ok": True, "connected": True, "status": "no_active_alarms"}}],
        )
        == "FDC 在线，当前腔室无活跃告警"
    )
    kb_summary = _run_tool_call_summary_helper(
        "formatToolCallSummary",
        [
            {
                "tool": "search_yms_knowledge",
                "result": {
                    "ok": True,
                    "documents": [
                        {"evidence_id": "KB-01", "defect_type": "Edge-Ring"},
                        {"evidence_id": "PITFALL-A1", "defect_type": "", "title": "驳回避坑提示"},
                    ],
                },
            }
        ],
    )
    assert kb_summary == "命中 2 条工艺机理/案例（KB-01:Edge-Ring、PITFALL-A1:驳回避坑提示）"

    # 3. Negative / malformed payloads never throw or emit "undefined"
    for bad_tc in (None, {}, {"tool": "find_similar_wafers", "result": None}, {"tool": "unknown_tool", "result": {"ok": False}}):
        out = _run_tool_call_summary_helper("formatToolCallSummary", [bad_tc])
        assert isinstance(out, str) and out and "undefined" not in out
    assert _run_tool_call_summary_helper("extractSimilarWaferMatches", [None]) == []
    assert _run_tool_call_summary_helper("extractSimilarWaferMatches", [{"matches": "not-a-list"}]) == []

    # 4. Frontend contracts across App.jsx, FdcWorkbenchView.jsx, and YmsCaseKnowledgeView.jsx
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")

    for token in (
        'from "./utils/toolCallSummary.js"',
        "extractSimilarWaferMatches",
        "formatToolCallSummary(tc)",
        "isSimilar && similarMatches.length > 0",
        "waferDetailAbortRef",
        "waferDetailAbortRef.current?.abort()",
        "if (!wafers.length) pendingWaferRef.current = demo.waferId;",
        "reviewBusyRef",
        "ymsFollowupBusyRef",
        "if (reviewBusyRef.current) return;",
        "if (ymsFollowupBusyRef.current) return;",
    ):
        assert token in app_jsx
    assert "res.similar_wafers" not in app_jsx

    for token in (
        "const targetWaferIdRef = useRef(targetWaferId);",
        "const detailAbortRef = useRef(null);",
        "!selectedWaferRef.current && !targetWaferIdRef.current",
        "setSelectedWafer((prev) => prev || safeList[0].wafer_id);",
        "detailAbortRef.current?.abort()",
        "followupBusyRef",
        "reviewPromoteBusyRef",
        "settingsBusyRef",
    ):
        assert token in fdc_view
    # Stale closure in loadAlarms must be gone
    assert "!selectedWafer && !targetWaferId" not in fdc_view

    for token in (
        "const auditBusyRef = useRef(false);",
        "const openingAnalysisRef = useRef(false);",
        "if (auditBusyRef.current) return;",
        "if (openingAnalysisRef.current) return;",
        "if (active && replayOpen)",
    ):
        assert token in kb_view

    # 5. Write -> Read-Back closed loop: persist trace with find_similar_wafers -> reject -> read-back trace & bad-cases/replay
    sdb.save_analysis(
        analysis_id="YMS-R79-001",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Scratch",
        yield_pct=79.5,
        status="pending_review",
        report={
            "defect_pattern": "Scratch",
            "executive_summary": "Round 79 相似晶圆回看与 Bad Case 自动刷新写后读闭环",
            "root_cause_hypotheses": [
                {"step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "PLATEN-2"}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["复检边缘环缺陷"]},
            "cited_evidence_ids": ["ONNX-01", "SIM-01"],
        },
        trace=[
            {
                "node": "tool_call",
                "data": {
                    "step": 1,
                    "tool": "find_similar_wafers",
                    "arguments": {"top_k": 5},
                    "result": sim_res,
                    "elapsed_ms": 4.2,
                },
            }
        ],
        usage={"llm_calls": 1, "vlm_calls": 0, "total_tokens": 120, "total_latency_ms": 140},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    rej = client.post(
        "/api/yms/analyses/YMS-R79-001/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    )
    assert rej.status_code == 200

    rec = client.get("/api/yms/analyses/YMS-R79-001").json()
    node = _find_node()
    if node:
        replay_url = (FRONTEND_SRC / "utils" / "traceReplay.js").resolve().as_uri()
        proc = subprocess.run(
            [
                node,
                "--input-type=module",
                "-e",
                f"import {{ extractReplayFromTrace }} from '{replay_url}';"
                "const t = JSON.parse(process.argv[1]);"
                "console.log(JSON.stringify(extractReplayFromTrace(t)));",
                json.dumps(rec["trace"]),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        replayed_tc = json.loads(proc.stdout.strip())["toolCalls"]
        assert len(replayed_tc) == 1
        replayed_summary = _run_tool_call_summary_helper("formatToolCallSummary", [replayed_tc[0]])
        assert "检索到 5 片历史相似晶圆" in replayed_summary

    replay_data = client.get("/api/yms/analyses/bad-cases/replay?limit=20").json()
    assert replay_data["total_bad_cases"] >= 1
    assert any(it["analysis_id"] == "YMS-R79-001" for it in replay_data["items"])


def _run_analysis_locate_helper(fn_name: str, args: list) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "analysisLocate.js").resolve().as_uri()
    script = (
        f"import * as mod from '{util_url}';"
        "const fnName = process.argv[1];"
        "const args = JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify(mod[fnName](...args)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, fn_name, json.dumps(args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_round82_p1_32_replay_pending_wafer_review_sync_and_fdc_related_cases(
    tmp_path,
    monkeypatch,
) -> None:
    import app.hub.fdc_client as fdc_client

    # 1. Happy path + boundary/negative: shouldHoldPendingWafer prevents late wafer-list overwrite
    assert (
        _run_analysis_locate_helper(
            "shouldHoldPendingWafer",
            [
                {
                    "targetLotId": "LOT-202612-01",
                    "targetWaferId": "LOT-202612-01-W05",
                    "currentLotId": "LOT-202612-01",
                    "currentWafers": [],
                }
            ],
        )
        is True
    )
    assert (
        _run_analysis_locate_helper(
            "shouldHoldPendingWafer",
            [
                {
                    "targetLotId": "LOT-202612-01",
                    "targetWaferId": "LOT-202612-01-W05",
                    "currentLotId": "LOT-202612-01",
                    "currentWafers": [{"wafer_id": "LOT-202612-02-W01"}],
                }
            ],
        )
        is True
    )
    assert (
        _run_analysis_locate_helper(
            "shouldHoldPendingWafer",
            [
                {
                    "targetLotId": "LOT-202612-02",
                    "targetWaferId": "LOT-202612-02-W03",
                    "currentLotId": "LOT-202612-01",
                    "currentWafers": [{"wafer_id": "LOT-202612-02-W03"}],
                }
            ],
        )
        is True
    )
    assert (
        _run_analysis_locate_helper(
            "shouldHoldPendingWafer",
            [
                {
                    "targetLotId": "LOT-202612-01",
                    "targetWaferId": "LOT-202612-01-W05",
                    "currentLotId": "LOT-202612-01",
                    "currentWafers": [{"wafer_id": "LOT-202612-01-W01"}, {"wafer_id": "LOT-202612-01-W05"}],
                }
            ],
        )
        is False
    )
    for bad_input in ({}, {"targetLotId": "", "targetWaferId": "W1"}, {"targetLotId": "L1", "targetWaferId": "  "}):
        assert _run_analysis_locate_helper("shouldHoldPendingWafer", [bad_input]) is False

    # 2. Happy path + boundary + negative: applyExternalReviewSync updates filtered list, pinned item & auditSummary
    base_summary = {
        "total_analyses": 5,
        "pending_count": 2,
        "confirmed_count": 2,
        "rejected_count": 1,
        "fast_pass_count": 0,
    }
    base_recent = [
        {"analysis_id": "YMS-A1", "status": "pending_review", "linked_case_id": None, "rejection_reason": None},
        {"analysis_id": "YMS-A2", "status": "pending_review", "linked_case_id": None, "rejection_reason": None},
    ]
    synced_filtered = _run_analysis_locate_helper(
        "applyExternalReviewSync",
        [
            {
                "recentAnalyses": base_recent,
                "pinnedAnalysis": {"analysis_id": "YMS-A1", "status": "pending_review", "linked_case_id": None},
                "auditSummary": base_summary,
                "auditFilter": "pending_review",
                "sync": {"analysisId": "YMS-A1", "decision": "confirmed", "caseId": "CASE-8201"},
            }
        ],
    )
    assert synced_filtered["changed"] is True
    assert [a["analysis_id"] for a in synced_filtered["recentAnalyses"]] == ["YMS-A2"]
    assert synced_filtered["pinnedAnalysis"]["status"] == "confirmed"
    assert synced_filtered["pinnedAnalysis"]["linked_case_id"] == "CASE-8201"
    assert synced_filtered["auditSummary"]["pending_count"] == 1
    assert synced_filtered["auditSummary"]["confirmed_count"] == 3
    assert synced_filtered["auditSummary"]["total_analyses"] == 5

    # Boundary: idempotent re-confirm must NOT double-increment; zero floor clamped; off-page previousStatus fallback
    synced_idempotent = _run_analysis_locate_helper(
        "applyExternalReviewSync",
        [
            {
                "recentAnalyses": [{"analysis_id": "YMS-A1", "status": "confirmed", "linked_case_id": "CASE-8201"}],
                "auditSummary": base_summary,
                "auditFilter": "all",
                "sync": {"analysisId": "YMS-A1", "decision": "confirmed", "caseId": "CASE-8201"},
            }
        ],
    )
    assert synced_idempotent["auditSummary"] == base_summary

    synced_offpage = _run_analysis_locate_helper(
        "applyExternalReviewSync",
        [
            {
                "recentAnalyses": [],
                "auditSummary": {
                    "total_analyses": 1,
                    "pending_count": 0,
                    "confirmed_count": 0,
                    "rejected_count": 0,
                    "fast_pass_count": 0,
                },
                "auditFilter": "confirmed",
                "sync": {
                    "analysisId": "YMS-OFFPAGE",
                    "decision": "confirmed",
                    "previousStatus": "pending_review",
                    "caseId": "CASE-99",
                },
            }
        ],
    )
    assert synced_offpage["changed"] is True
    assert synced_offpage["needsReload"] is True
    assert synced_offpage["auditSummary"]["pending_count"] == 0
    assert synced_offpage["auditSummary"]["confirmed_count"] == 1

    # Negative: malformed or unsupported decisions are safely ignored
    for bad_sync in (None, {}, {"analysisId": "", "decision": "confirmed"}, {"analysisId": "YMS-1", "decision": "fast_pass"}):
        res_bad = _run_analysis_locate_helper(
            "applyExternalReviewSync",
            [{"recentAnalyses": base_recent, "auditSummary": base_summary, "auditFilter": "all", "sync": bad_sync}],
        )
        assert res_bad["changed"] is False
        assert res_bad["auditSummary"] == base_summary

    # 3. Live backend -> frontend contract for /api/hub/fdc/diagnostics related_cases & normalizeFdcRelatedCases
    long_body = "BCl3 质量流量计漂移导致边缘环异常，建议核查 MFC 零点校准与节流阀开度。" * 8

    class _MockResp:
        def __init__(self, payload, status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return self._payload

    class _AsyncCasesMockClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None):
            if url.endswith("/api/alarms"):
                return _MockResp(
                    [
                        {
                            "wafer_id": "l3120",
                            "experiment": "l31",
                            "chamber_id": "CH-B",
                            "health_index": 26.5,
                            "top_variable": "Vat Valve",
                            "subsystem": "vacuum_pressure",
                        }
                    ]
                )
            if url.endswith("/api/wafers/l3120"):
                return _MockResp(
                    {
                        "top_contributors": [
                            {"variable": "Vat Valve", "subsystem": "vacuum_pressure", "step": 4, "z_score": 8.1},
                            {"variable": "BCl3 Flow", "subsystem": "gas_flow", "step": 4, "z_score": 6.2},
                        ],
                        "causal_analysis": {"likely_upstream_roots": ["vacuum_pressure"]},
                        "multivariate": {"t2": 42.1, "spe": 11.4, "is_mv_anomaly": True},
                    }
                )
            if url.endswith("/api/knowledge/cases"):
                return _MockResp(
                    [
                        "ignore-non-dict",
                        {
                            "chunk_id": "case-vat-01",
                            "title": "Vat Valve 节流阀阶跃漂移案例",
                            "subsystem": "vacuum_pressure",
                            "body": long_body,
                            "score": 0.92,
                        },
                        {
                            "chunk_id": "case-gas-02",
                            "title": "BCl3 流量波动排查记录",
                            "subsystem": "gas_flow",
                            "summary": "检查气体质量流量计与管路压力",
                            "score": 0.81,
                        },
                    ]
                )
            raise AssertionError(url)

    monkeypatch.setattr(fdc_client.httpx, "AsyncClient", _AsyncCasesMockClient)
    client = TestClient(app)
    diag_resp = client.get(
        "/api/hub/fdc/diagnostics",
        params={"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-B"},
    )
    assert diag_resp.status_code == 200
    diag_payload = diag_resp.json()
    assert diag_payload["connected"] is True
    assert len(diag_payload["related_cases"]) == 2

    normalized_cases = _run_fdc_format_helper("normalizeFdcRelatedCases", [diag_payload["related_cases"], 3])
    assert len(normalized_cases) == 2
    assert normalized_cases[0]["id"] == "case-vat-01"
    assert normalized_cases[0]["subsystemLabel"] == "真空压力子系统"
    assert normalized_cases[0]["scoreLabel"] == "相关度 92%"
    assert normalized_cases[0]["summary"].endswith("…")
    assert normalized_cases[1]["subsystemLabel"] == "气体流量子系统"
    assert normalized_cases[1]["scoreLabel"] == "相关度 81%"

    # Boundary & negative cases for normalizeFdcRelatedCases
    assert _run_fdc_format_helper("normalizeFdcRelatedCases", [None]) == []
    assert _run_fdc_format_helper("normalizeFdcRelatedCases", ["bad"]) == []
    mixed_norm = _run_fdc_format_helper(
        "normalizeFdcRelatedCases",
        [
            [
                None,
                123,
                [],
                {},
                {"chunk_id": "dup-1", "title": "首个案例", "score": 0},
                {"chunk_id": "dup-1", "title": "重复案例应去重", "score": 0.5},
                {"chunk_id": "bad-score", "body": "无标题回退编号", "score": "NaN"},
                {"chunk_id": "gt-one", "title": "BM25得分", "score": 3.456},
                {"chunk_id": "overflow-4", "title": "超出上限3条"},
            ],
            3,
        ],
    )
    assert [c["id"] for c in mixed_norm] == ["dup-1", "bad-score", "gt-one"]
    assert mixed_norm[0]["scoreLabel"] == "相关度 0%"
    assert mixed_norm[1]["title"] == "bad-score"
    assert mixed_norm[1]["scoreLabel"] == ""
    assert mixed_norm[2]["scoreLabel"] == "得分 3.46"

    # 4. Frontend source contracts across App.jsx, YmsCaseKnowledgeView.jsx, and FdcDrawer.jsx
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")

    for token in (
        'import { shouldHoldPendingWafer } from "./utils/analysisLocate.js"',
        "lotsRef",
        "selectedLotRef",
        "wafersRef",
        "shouldHoldPendingWafer({",
        "previousStatus,",
    ):
        assert token in app_jsx

    for token in (
        "applyExternalReviewSync",
        "recentAnalysesRef",
        "pinnedAnalysisRef",
        "auditSummaryRef",
        "auditFilterRef",
        "setAuditSummary(synced.auditSummary)",
    ):
        assert token in kb_view

    for token in (
        "normalizeFdcRelatedCases",
        "const relatedCases = normalizeFdcRelatedCases(data?.related_cases, 3);",
        "关联 FDC 历史排障案例（FDC-01 召回",
        "c.subsystemLabel",
        "c.scoreLabel",
    ):
        assert token in fdc_drawer

    # 5. Write -> Read-Back closed loop: confirm -> verify client sync matches server filtered list & summary -> reject -> verify again
    db_path = tmp_path / "round82_p1_32.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-R82-001",
        wafer_id="LOT-202612-01-W05",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=76.8,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "Round 82 审阅同步与工作台回看闭环回归验证",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-B"}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["核查聚焦环与节流阀开度"]},
            "cited_evidence_ids": ["ONNX-01", "STAT-01", "FDC-01"],
        },
        trace=[],
        usage={"llm_calls": 1, "vlm_calls": 0, "total_tokens": 130, "total_latency_ms": 110},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)

    before_pending = client.get("/api/yms/analyses?status=pending_review&limit=20").json()
    assert len(before_pending["analyses"]) == 1
    assert before_pending["summary"]["pending_count"] == 1
    assert before_pending["summary"]["confirmed_count"] == 0

    confirm_resp = client.post("/api/yms/analyses/YMS-R82-001/review", json={"decision": "confirmed"})
    assert confirm_resp.status_code == 200
    cid = confirm_resp.json()["case_id"]

    client_after_confirm = _run_analysis_locate_helper(
        "applyExternalReviewSync",
        [
            {
                "recentAnalyses": before_pending["analyses"],
                "auditSummary": before_pending["summary"],
                "auditFilter": "pending_review",
                "sync": {
                    "analysisId": "YMS-R82-001",
                    "decision": "confirmed",
                    "previousStatus": "pending_review",
                    "caseId": cid,
                },
            }
        ],
    )
    server_after_confirm = client.get("/api/yms/analyses?status=pending_review&limit=20").json()
    assert client_after_confirm["recentAnalyses"] == server_after_confirm["analyses"] == []
    assert client_after_confirm["auditSummary"]["pending_count"] == server_after_confirm["summary"]["pending_count"] == 0
    assert client_after_confirm["auditSummary"]["confirmed_count"] == server_after_confirm["summary"]["confirmed_count"] == 1

    confirmed_list = client.get("/api/yms/analyses?status=confirmed&limit=20").json()
    assert len(confirmed_list["analyses"]) == 1 and confirmed_list["analyses"][0]["linked_case_id"] == cid

    reject_resp = client.post(
        "/api/yms/analyses/YMS-R82-001/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    )
    assert reject_resp.status_code == 200

    client_after_reject = _run_analysis_locate_helper(
        "applyExternalReviewSync",
        [
            {
                "recentAnalyses": confirmed_list["analyses"],
                "auditSummary": confirmed_list["summary"],
                "auditFilter": "confirmed",
                "sync": {
                    "analysisId": "YMS-R82-001",
                    "decision": "rejected",
                    "previousStatus": "confirmed",
                    "rejectionReason": "视觉误判",
                },
            }
        ],
    )
    server_after_reject = client.get("/api/yms/analyses?status=confirmed&limit=20").json()
    assert client_after_reject["recentAnalyses"] == server_after_reject["analyses"] == []
    assert client_after_reject["auditSummary"]["confirmed_count"] == server_after_reject["summary"]["confirmed_count"] == 0
    assert client_after_reject["auditSummary"]["rejected_count"] == server_after_reject["summary"]["rejected_count"] == 1


def _extract_jsx_opening_tags(src: str, tag_names: tuple[str, ...]) -> list[tuple[int, str]]:
    """Extract brace- and quote-aware JSX opening tags (<button ...>, <a ...>) with 1-based line numbers."""
    import re

    pattern = re.compile(rf"<(?:{'|'.join(tag_names)})(?=[\s>])")
    tags: list[tuple[int, str]] = []
    n = len(src)
    for m in pattern.finditer(src):
        start = m.start()
        i = m.end()
        brace_depth = 0
        quote: str | None = None
        while i < n:
            ch = src[i]
            if quote is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = None
            else:
                if ch in ('"', "'", "`"):
                    quote = ch
                elif ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    brace_depth = max(0, brace_depth - 1)
                elif ch == ">" and brace_depth == 0:
                    line_no = src.count("\n", 0, start) + 1
                    tags.append((line_no, src[start : i + 1]))
                    break
            i += 1
    return tags


def _wcag_contrast_ratio(hex_fg: str, hex_bg: str) -> float:
    def _rel_lum(hex_color: str) -> float:
        h = hex_color.lstrip("#")
        channels = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    l1, l2 = sorted((_rel_lum(hex_fg), _rel_lum(hex_bg)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def test_round85_p2_21_wcag_aa_contrast_and_focus_visible_rings(
    tmp_path,
    monkeypatch,
) -> None:
    import re

    # 1. Happy path + mathematical WCAG 2.1 AA contrast verification (>= 4.5:1 normal text)
    # Upgraded tokens: text-slate-600 (#475569) on white (#ffffff) / slate-50 (#f8fafc) / slate-100 (#f1f5f9),
    # and dark:text-slate-400 (#94a3b8) on slate-900 (#0f172a) / slate-950 (#020617).
    for bg in ("#ffffff", "#f8fafc", "#f1f5f9"):
        assert _wcag_contrast_ratio("#475569", bg) >= 6.5
    for bg in ("#0f172a", "#020617"):
        assert _wcag_contrast_ratio("#94a3b8", bg) >= 6.5
    # Document why legacy tokens failed or were borderline under WCAG AA 4.5:1
    assert _wcag_contrast_ratio("#64748b", "#f1f5f9") < 4.5
    assert _wcag_contrast_ratio("#64748b", "#f8fafc") < 4.6
    assert _wcag_contrast_ratio("#94a3b8", "#f8fafc") < 3.0
    assert _wcag_contrast_ratio("#64748b", "#020617") < 4.5

    # 2. Negative & regression guards: ZERO residual light text-slate-500 / text-slate-400 or low-contrast placeholder
    target_files = {
        "AgentRegistryView.jsx": (FRONTEND_SRC / "components" / "AgentRegistryView.jsx").read_text(encoding="utf-8"),
        "WaferMapCanvas.jsx": (FRONTEND_SRC / "components" / "WaferMapCanvas.jsx").read_text(encoding="utf-8"),
        "App.jsx": (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8"),
    }
    light_slate500_re = re.compile(r"(?<![a-z]:)text-slate-500\b")
    light_slate400_re = re.compile(r"(?<![a-z]:)text-slate-400\b")
    light_placeholder400_re = re.compile(r"(?<!dark:)placeholder:text-slate-400\b")

    for name, src in target_files.items():
        assert not light_slate500_re.search(src), f"Residual light text-slate-500 in {name}"
        assert not light_slate400_re.search(src), f"Residual light text-slate-400 in {name}"
        assert "dark:text-slate-500" not in src, f"Residual dark:text-slate-500 in {name}"
        assert not light_placeholder400_re.search(src), f"Residual light placeholder:text-slate-400 in {name}"
        assert "dark:placeholder:text-slate-500" not in src, f"Residual dark:placeholder:text-slate-500 in {name}"

    # Verify AgentRegistryView upgraded all metadata/observability/benchmark text to WCAG AA pairing
    assert target_files["AgentRegistryView.jsx"].count("text-slate-600 dark:text-slate-400") >= 27

    # 3. Exhaustive focus-visible ring audit across 100% of <button> and <a> elements in all 3 target components
    min_expected_controls = {
        "AgentRegistryView.jsx": 7,
        "WaferMapCanvas.jsx": 4,
        "App.jsx": 20,
    }
    for name, src in target_files.items():
        controls = _extract_jsx_opening_tags(src, ("button", "a"))
        assert len(controls) >= min_expected_controls[name], (
            f"Expected at least {min_expected_controls[name]} interactive <button>/<a> controls in {name}, "
            f"found {len(controls)}"
        )
        missing_focus = [
            (line_no, tag[:120].replace("\n", " "))
            for line_no, tag in controls
            if "focus-visible:outline-none" not in tag or "focus-visible:ring-2" not in tag
        ]
        assert not missing_focus, f"Interactive controls missing focus-visible ring in {name}: {missing_focus}"

    # Verify WaferMapCanvas zoom buttons & canvas keyboard inspector all carry focus-visible rings
    wafer_src = target_files["WaferMapCanvas.jsx"]
    for label in ('aria-label="缩小晶圆图"', 'aria-label="重置晶圆图缩放"', 'aria-label="放大晶圆图"'):
        assert label in wafer_src
    assert 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500' in wafer_src

    # Verify App.jsx form controls (checkbox, selects, followup input) also expose explicit focus-visible ring
    app_src = target_files["App.jsx"]
    form_tags = _extract_jsx_opening_tags(app_src, ("input", "select"))
    for control_id in (
        'id="yms-lot-select"',
        'id="yms-wafer-select"',
        'id="yms-force-deep"',
        'id="yms-followup-input"',
        'id="yms-reject-reason"',
    ):
        matched = [tag for _, tag in form_tags if control_id in tag]
        assert len(matched) == 1, f"Expected single form control {control_id}, found {len(matched)}"
        assert "focus-visible:ring-" in matched[0], f"Control {control_id} missing focus-visible ring"

    # 4. Boundary/empty state & Write -> Read-Back closed loop for AgentRegistryView observability + case count contract
    db_path = tmp_path / "round85_p2_21.db"
    sdb = YmsSqliteStore(db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    empty_obs = client.get("/api/hub/observability")
    assert empty_obs.status_code == 200
    empty_payload = empty_obs.json()
    assert empty_payload["routing_and_hitl"]["total_analyses"] == 0
    assert empty_payload["recent_trend"] == []

    sdb.save_analysis(
        analysis_id="YMS-R85-001",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=77.9,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "Round 85 对比度与键盘焦点环回归闭环验证",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["核查聚焦环磨损与边缘刻蚀速率"]},
            "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        },
        trace=[],
        usage={"llm_calls": 1, "vlm_calls": 0, "total_tokens": 180, "total_latency_ms": 145},
    )
    confirm_resp = client.post("/api/yms/analyses/YMS-R85-001/review", json={"decision": "confirmed"})
    assert confirm_resp.status_code == 200
    cid = confirm_resp.json()["case_id"]
    assert cid

    after_obs = client.get("/api/hub/observability").json()
    assert after_obs["routing_and_hitl"]["total_analyses"] == 1
    assert after_obs["routing_and_hitl"]["confirmed_count"] == 1
    assert any(item["analysis_id"] == "YMS-R85-001" for item in after_obs["recent_trend"])

    cases_after = client.get("/api/yms/cases?status=all").json()
    assert cases_after["active_count"] == 1
    assert any(c["case_id"] == cid for c in cases_after["cases"])


def _run_case_feedback_helper(fn_name: str, args: list) -> object:
    node = _find_node()
    if not node:
        pytest.skip("Node.js runtime not found")
    util_url = (FRONTEND_SRC / "utils" / "caseFeedback.js").resolve().as_uri()
    script = (
        f"import * as mod from '{util_url}';"
        "const fnName = process.argv[1];"
        "const args = JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify(mod[fnName](...args)));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, fn_name, json.dumps(args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_round88_perspective_a_verify_replay_case_governance_sync_and_fdc_guards(
    tmp_path,
    monkeypatch,
) -> None:
    import asyncio
    from dataclasses import replace
    import numpy as np
    from app.agent import graph as graph_mod
    from app.analytics.duckdb_store import YmsDuckDBStore
    from app.config import get_settings

    # 1. Happy path + Write -> Read-Back: verify_grounding events persisted in trace and replayed by traceReplay.js
    db_path = tmp_path / "round88_perspective_a.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(PROJECT_ROOT / "data" / "yms_analytics.duckdb")
    cfg = replace(
        get_settings(),
        sqlite_path=db_path,
        deepseek_api_key="test-key",
        vlm_api_key="",
        vision_vlm_enabled=False,
    )

    llm_turn = {"n": 0}

    async def _fake_deepseek_chat(messages, *, settings=None, with_tools=True, json_mode=False):
        llm_turn["n"] += 1
        if llm_turn["n"] == 1:
            # First draft intentionally cites a hallucinated evidence ID to trigger verify retry (attempt 1 fail)
            bad_draft = {
                "defect_pattern": "Edge-Ring",
                "is_composite": False,
                "severity": "high",
                "executive_summary": "边缘环异常初稿（含未注册证据 ID）",
                "root_cause_hypotheses": [
                    {
                        "step_id": "ETCH_MAIN",
                        "tool_id": "ETCH-03",
                        "chamber_id": "CH-B",
                        "confidence": 0.9,
                        "rationale": "共性归因显著指向 ETCH-03 CH-B",
                        "evidence_ids": ["FAKE-99"],
                    }
                ],
                "eight_d_draft": {
                    "d2_problem": "边缘环良率下降",
                    "d3_containment": ["暂停 ETCH-03 CH-B 进片"],
                    "d4_root_cause": "聚焦环磨损",
                    "d5_corrective_actions": ["更换聚焦环并复测"],
                    "d6_verification": ["复测 5 片控片良率恢复至 96% 以上"],
                },
                "cited_evidence_ids": ["FAKE-99"],
            }
            return {
                "choices": [{"message": {"content": json.dumps(bad_draft, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 40, "total_tokens": 120},
            }
        # Reflection retry fixes evidence_ids to valid ONNX-01 / STAT-01 (attempt 2 pass)
        good_draft = {
            "defect_pattern": "Edge-Ring",
            "is_composite": False,
            "severity": "high",
            "executive_summary": "LOT-202612-01-W01 边缘环异常指向 ETCH-03 CH-B",
            "root_cause_hypotheses": [
                {
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "confidence": 0.92,
                    "rationale": "Fisher 共性归因显著指向 ETCH-03 CH-B",
                    "evidence_ids": ["ONNX-01", "STAT-01"],
                }
            ],
            "eight_d_draft": {
                "d2_problem": "边缘环良率下降",
                "d3_containment": ["隔离 ETCH-03 CH-B"],
                "d4_root_cause": "刻蚀腔室聚焦环边缘损耗",
                "d5_corrective_actions": ["更换 ETCH-03 CH-B 聚焦环"],
                "d6_verification": ["连续监控后续 3 批次边缘环良率"],
            },
            "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        }
        return {
            "choices": [{"message": {"content": json.dumps(good_draft, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 50, "total_tokens": 140},
        }

    monkeypatch.setattr(graph_mod, "_call_deepseek_chat", _fake_deepseek_chat)
    rec_wafer = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec_wafer is not None

    async def _collect_stream():
        events = []
        async for evt in graph_mod.stream_yms_analysis(
            wafer_map=np.asarray(rec_wafer["wafer_map"], dtype=np.uint8),
            wafer_id="LOT-202612-01-W01",
            lot_id="LOT-202612-01",
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            events.append(evt)
        return events

    stream_events = asyncio.run(_collect_stream())
    done_evts = [e for e in stream_events if e["event"] == "done"]
    assert len(done_evts) == 1
    aid = done_evts[0]["data"]["analysis_id"]

    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    client = TestClient(app)

    # Read-back full analysis via HTTP and feed persisted trace directly into Node extractReplayFromTrace
    persisted = client.get(f"/api/yms/analyses/{aid}").json()
    replayed = _run_extract_replay_from_trace(persisted["trace"])
    assert len(replayed["verifyEvents"]) == 2
    assert replayed["verifyEvents"][0]["passed"] is False
    assert replayed["verifyEvents"][0]["attempt"] == 1
    assert any("FAKE-99" in err for err in replayed["verifyEvents"][0]["errors"])
    assert replayed["verifyEvents"][1] == {"passed": True, "errors": []}

    # Boundary: legacy trace without verify_grounding or null/empty trace returns verifyEvents=[]
    assert _run_extract_replay_from_trace([])["verifyEvents"] == []
    assert _run_extract_replay_from_trace(None)["verifyEvents"] == []
    assert _run_extract_replay_from_trace([{"node": "ingest_and_classify", "data": {"top1_label": "Edge-Ring"}}])["verifyEvents"] == []

    # 2. Write -> Read-Back closed loop for linked case revoke/restore status feedback (never misreport revoked as active)
    conf_resp = client.post(f"/api/yms/analyses/{aid}/review", json={"decision": "confirmed"})
    assert conf_resp.status_code == 200
    cid = conf_resp.json()["case_id"]
    assert cid

    rec_active = client.get(f"/api/yms/analyses/{aid}").json()
    cases_active = client.get("/api/yms/cases?status=all").json()["cases"]
    assert _run_case_feedback_helper("resolveLinkedCaseStatus", [cid, cases_active]) == "active"
    fb_active = _run_case_feedback_helper("buildReplayReviewFeedback", [rec_active, cases_active])
    assert fb_active["caseId"] == cid
    assert fb_active["isRevokedCase"] is False
    assert fb_active["isRejected"] is False
    assert "生效案例" in fb_active["text"]

    revoke_resp = client.post(f"/api/yms/cases/{cid}/revoke", json={"reason": "工艺参数已更新"})
    assert revoke_resp.status_code == 200
    rec_after_revoke = client.get(f"/api/yms/analyses/{aid}").json()
    cases_after_revoke = client.get("/api/yms/cases?status=all").json()["cases"]
    assert rec_after_revoke["linked_case_id"] == cid
    assert _run_case_feedback_helper("resolveLinkedCaseStatus", [cid, cases_after_revoke]) == "revoked"
    fb_revoked = _run_case_feedback_helper("buildReplayReviewFeedback", [rec_after_revoke, cases_after_revoke])
    assert fb_revoked["caseId"] == cid
    assert fb_revoked["isRevokedCase"] is True
    assert fb_revoked["isRejected"] is True
    assert "已作废下线" in fb_revoked["text"]
    assert "生效案例" not in fb_revoked["text"]

    restore_resp = client.post(f"/api/yms/cases/{cid}/restore")
    assert restore_resp.status_code == 200
    cases_after_restore = client.get("/api/yms/cases?status=all").json()["cases"]
    assert _run_case_feedback_helper("resolveLinkedCaseStatus", [cid, cases_after_restore]) == "active"

    # Governance sync banner helpers + boundary/negative inputs
    sync_rev = _run_case_feedback_helper("buildCaseGovernanceSyncFeedback", [cid, "revoked"])
    assert sync_rev["isRevokedCase"] is True and cid in sync_rev["text"]
    sync_act = _run_case_feedback_helper("buildCaseGovernanceSyncFeedback", [cid, "active"])
    assert sync_act["isRevokedCase"] is False and "恢复生效" in sync_act["text"]
    assert _run_case_feedback_helper("resolveLinkedCaseStatus", ["", cases_active]) == "unknown"
    assert _run_case_feedback_helper("resolveLinkedCaseStatus", ["CASE-MISSING", []]) == "unknown"
    assert _run_case_feedback_helper("buildReplayReviewFeedback", [None, []]) is None
    assert _run_case_feedback_helper("buildCaseGovernanceSyncFeedback", [cid, "unknown"]) is None

    # 3. applyExternalReviewSync recomputes reviewed_count, acceptance_rate_pct, and rejection_breakdown accurately
    summary_init = {
        "total_analyses": 3,
        "pending_count": 2,
        "confirmed_count": 1,
        "rejected_count": 0,
        "fast_pass_count": 0,
        "reviewed_count": 1,
        "acceptance_rate_pct": 100.0,
        "rejection_breakdown": [],
    }
    recent_init = [
        {"analysis_id": "YMS-S1", "status": "pending_review", "linked_case_id": None, "rejection_reason": None},
        {"analysis_id": "YMS-S2", "status": "confirmed", "linked_case_id": "CASE-1", "rejection_reason": None},
    ]
    # pending -> rejected updates reviewed_count=2, acceptance_rate_pct=50.0, rejection_breakdown=[视觉误判 x1]
    res_rej = _run_analysis_locate_helper(
        "applyExternalReviewSync",
        [
            {
                "recentAnalyses": recent_init,
                "auditSummary": summary_init,
                "auditFilter": "all",
                "sync": {
                    "analysisId": "YMS-S1",
                    "decision": "rejected",
                    "previousStatus": "pending_review",
                    "rejectionReason": "视觉误判",
                },
            }
        ],
    )
    assert res_rej["auditSummary"]["reviewed_count"] == 2
    assert res_rej["auditSummary"]["acceptance_rate_pct"] == 50.0
    assert res_rej["auditSummary"]["rejection_breakdown"] == [{"reason": "视觉误判", "count": 1}]

    # rejected -> confirmed removes 视觉误判 from rejection_breakdown and restores acceptance_rate_pct=100.0
    res_reconfirm = _run_analysis_locate_helper(
        "applyExternalReviewSync",
        [
            {
                "recentAnalyses": res_rej["recentAnalyses"],
                "auditSummary": res_rej["auditSummary"],
                "auditFilter": "all",
                "sync": {
                    "analysisId": "YMS-S1",
                    "decision": "confirmed",
                    "previousStatus": "rejected",
                    "caseId": "CASE-2",
                },
            }
        ],
    )
    assert res_reconfirm["auditSummary"]["reviewed_count"] == 2
    assert res_reconfirm["auditSummary"]["acceptance_rate_pct"] == 100.0
    assert res_reconfirm["auditSummary"]["rejection_breakdown"] == []

    # 4. Frontend source contracts across App.jsx, YmsCaseKnowledgeView.jsx, and FdcWorkbenchView.jsx
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")

    for token in (
        "buildCaseGovernanceSyncFeedback",
        "buildReplayReviewFeedback",
        "selectedWaferIdRef",
        "waferDetailRef",
        "casesDataRef",
        "if (replayed.verifyEvents.length > 0) setVerifyEvents(replayed.verifyEvents);",
        "onCaseStatusChanged={handleCaseStatusChanged}",
        "前往案例库查看/恢复",
    ):
        assert token in app_jsx

    for token in (
        "resolveLinkedCaseStatus",
        "onCaseStatusChanged?.(caseId, \"revoked\")",
        "onCaseStatusChanged?.(caseId, \"active\")",
        "kbSearchedRef",
        "kbQueryRef",
        "loadRecentAnalyses(auditFilterRef.current)",
        "isLinkedCaseRevoked",
        "(已作废)",
    ):
        assert token in kb_view

    for token in (
        "settingsSaveAbortRef",
        "streamingRef",
        "analysisResultRef",
        "uploadedWaferRef",
        'reviewDecision === "rejected"',
        "当前分析已驳回，不可沉淀为 FDC 生效案例",
        "已同步刷新告警列表与审计指标",
    ):
        assert token in fdc_view


def test_round93_p1_34_inline_review_closure_reload_wafer_guard_csv_rollback_and_fdc_sync(
    tmp_path,
    monkeypatch,
) -> None:
    # 1. Happy path + race protection + boundary/negative: patchPinnedAnalysisReview in Node
    pinned_a = {
        "analysis_id": "YMS-R93-A",
        "status": "pending_review",
        "linked_case_id": None,
        "rejection_reason": None,
    }
    pinned_b = {
        "analysis_id": "YMS-R93-B",
        "status": "confirmed",
        "linked_case_id": "CASE-B01",
        "rejection_reason": None,
    }
    # Matching analysis_id patches cleanly for confirm & reject
    patched_confirm = _run_analysis_locate_helper(
        "patchPinnedAnalysisReview",
        [pinned_a, "YMS-R93-A", "confirmed", {"caseId": "CASE-A01", "rejectionReason": None}],
    )
    assert patched_confirm["status"] == "confirmed"
    assert patched_confirm["linked_case_id"] == "CASE-A01"
    assert patched_confirm["rejection_reason"] is None

    patched_reject = _run_analysis_locate_helper(
        "patchPinnedAnalysisReview",
        [patched_confirm, "YMS-R93-A", "rejected", {"caseId": None, "rejectionReason": "视觉误判"}],
    )
    assert patched_reject["status"] == "rejected"
    assert patched_reject["linked_case_id"] is None
    assert patched_reject["rejection_reason"] == "视觉误判"

    # Stale-closure race: while YMS-R93-A review was in-flight, user pinned YMS-R93-B -> MUST NOT overwrite B
    untouched_b = _run_analysis_locate_helper(
        "patchPinnedAnalysisReview",
        [pinned_b, "YMS-R93-A", "rejected", {"caseId": None, "rejectionReason": "共性归因偏差"}],
    )
    assert untouched_b == pinned_b

    # Boundary & negative inputs
    assert _run_analysis_locate_helper("patchPinnedAnalysisReview", [None, "YMS-R93-A", "confirmed", {}]) is None
    assert (
        _run_analysis_locate_helper("patchPinnedAnalysisReview", [pinned_a, "", "confirmed", {}]) == pinned_a
    )
    assert (
        _run_analysis_locate_helper("patchPinnedAnalysisReview", [pinned_a, "YMS-R93-A", "fast_pass", {}])
        == pinned_a
    )

    # 2. Happy path + boundary + negative: resolveNextSelectedWaferId preserves selected wafer on reload
    lot1_wafers = [
        {"wafer_id": "LOT-01-W01", "is_abnormal": True},
        {"wafer_id": "LOT-01-W02", "is_abnormal": False},
        {"wafer_id": "LOT-01-W05", "is_abnormal": True},
    ]
    lot2_wafers = [
        {"wafer_id": "LOT-02-W01", "is_abnormal": False},
        {"wafer_id": "LOT-02-W02", "is_abnormal": True},
    ]
    # Reload same lot while user is viewing W05 -> keep W05 (never reset to W01!)
    assert _run_analysis_locate_helper(
        "resolveNextSelectedWaferId",
        [{"wafers": lot1_wafers, "pendingWaferId": None, "currentWaferId": "LOT-01-W05"}],
    ) == {"nextWaferId": "LOT-01-W05", "consumedPending": False}
    # Pending replay/demo wafer wins over currentWaferId
    assert _run_analysis_locate_helper(
        "resolveNextSelectedWaferId",
        [{"wafers": lot1_wafers, "pendingWaferId": "LOT-01-W02", "currentWaferId": "LOT-01-W05"}],
    ) == {"nextWaferId": "LOT-01-W02", "consumedPending": True}
    # Switching lot (old currentWaferId not in new lot) picks first abnormal wafer in new lot
    assert _run_analysis_locate_helper(
        "resolveNextSelectedWaferId",
        [{"wafers": lot2_wafers, "pendingWaferId": None, "currentWaferId": "LOT-01-W05"}],
    ) == {"nextWaferId": "LOT-02-W02", "consumedPending": False}
    # All-normal lot falls back to first wafer; empty/malformed returns empty
    assert _run_analysis_locate_helper(
        "resolveNextSelectedWaferId",
        [{"wafers": [{"wafer_id": "LOT-N-W01", "is_abnormal": False}], "currentWaferId": ""}],
    ) == {"nextWaferId": "LOT-N-W01", "consumedPending": False}
    for bad_wafers in ([], None, [None, {}, {"wafer_id": ""}]):
        assert _run_analysis_locate_helper(
            "resolveNextSelectedWaferId",
            [{"wafers": bad_wafers, "pendingWaferId": "W1", "currentWaferId": "W2"}],
        ) == {"nextWaferId": "", "consumedPending": False}

    # 3. Happy path + boundary + negative: FDC review amber feedback & detect detail merge isolation
    fdc_conf = _run_case_feedback_helper("buildFdcReviewFeedback", ["confirmed", ""])
    assert fdc_conf == {"text": "已提交 EE 确认复核", "isError": False, "isRejected": False}

    fdc_rej = _run_case_feedback_helper("buildFdcReviewFeedback", ["rejected", ""])
    assert fdc_rej["isError"] is False and fdc_rej["isRejected"] is True
    assert "沉淀案例" in fdc_rej["text"]

    fdc_rej_promoted = _run_case_feedback_helper("buildFdcReviewFeedback", ["rejected", "case-fdc-901"])
    assert fdc_rej_promoted["isError"] is False and fdc_rej_promoted["isRejected"] is True
    assert "case-fdc-901" in fdc_rej_promoted["text"] and "作废" in fdc_rej_promoted["text"]
    assert _run_case_feedback_helper("buildFdcReviewFeedback", ["unknown", ""]) is None

    # Local preview preserved on detect; prior catalog wafer MUST NOT leak metrics when local preview was absent
    local_prev = {
        "wafer_id": "upload:raw.csv",
        "is_local_preview": True,
        "plot_series": {"Pressure": [{"time": 0, "value": 10}]},
        "detection": {},
    }
    merged_local = _run_case_feedback_helper(
        "mergeFdcUploadDetectDetail",
        [local_prev, {"wafer_id": "up-001", "health_index": 32.1, "max_abs_z": 7.4, "is_anomaly": True}, "raw.csv"],
    )
    assert merged_local["wafer_id"] == "up-001"
    assert merged_local["plot_series"] == local_prev["plot_series"]
    assert merged_local["detection"]["health_index"] == 32.1

    stale_catalog_prev = {
        "wafer_id": "l2918",
        "is_local_preview": False,
        "multivariate": {"t2": 99.0, "spe": 22.0},
        "causal_analysis": {"likely_upstream_roots": ["vacuum_pressure"]},
        "plot_series": {"Pressure": [{"time": 0, "value": 999}]},
    }
    merged_isolated = _run_case_feedback_helper(
        "mergeFdcUploadDetectDetail",
        [
            stale_catalog_prev,
            {"wafer_id": "up-002", "health_index": 88.5, "max_abs_z": 1.8, "is_anomaly": False},
            "new.csv",
        ],
    )
    assert merged_isolated["wafer_id"] == "up-002"
    assert merged_isolated["detection"]["health_index"] == 88.5
    assert "multivariate" not in merged_isolated
    assert "causal_analysis" not in merged_isolated
    assert "plot_series" not in merged_isolated

    fallback_detect = _run_case_feedback_helper(
        "mergeFdcUploadDetectDetail",
        [None, {"health_index": 50.0}, "fallback.csv"],
    )
    assert fallback_detect["wafer_id"] == "upload:fallback.csv"

    # 4. Frontend source contracts across YmsCaseKnowledgeView.jsx, App.jsx, and FdcWorkbenchView.jsx
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")

    for token in (
        "patchPinnedAnalysisReview",
        "const submittedRejectReason = decision === \"rejected\" ? rejectReason : null;",
        "setPinnedAnalysis((prev) =>",
        "const handleAuditFilterChange = (nextFilter) =>",
        "onClick={() => handleAuditFilterChange(tab.id)}",
        "pendingScrollAnalysisRef.current = null;",
        "auditActionMsg.isRejected",
    ):
        assert token in kb_view
    assert "if (pinnedAnalysis?.analysis_id === analysisId)" not in kb_view

    for token in (
        "resolveNextSelectedWaferId",
        "currentWaferId: selectedWaferIdRef.current",
        "const detailBeforeUpload = waferDetailRef.current;",
        "const selectedWaferBeforeUpload = selectedWaferIdRef.current;",
        "selectedWaferBeforeUpload && selectedWaferIdRef.current === selectedWaferBeforeUpload",
    ):
        assert token in app_jsx

    for token in (
        "buildFdcReviewFeedback",
        "mergeFdcUploadDetectDetail",
        "const detailRef = useRef(detail);",
        "const promotedCaseIdRef = useRef(promotedCaseId);",
        "const preserveAnalysisOnNextDetailReloadRef = useRef(null);",
        "const abortedInFlightDetail = Boolean(detailAbortRef.current);",
        "const syncUploadedWaferFromServer = (uploadedId) =>",
        "preserveAnalysisOnNextDetailReloadRef.current = selectedWaferBeforeUpload;",
        "reviewMsg.isRejected",
        "text-amber-700 dark:text-amber-300",
        "前往 FDC 案例库查看/作废",
    ):
        assert token in fdc_view

    # 5. Live API Write -> Read-Back closed loop: real lot wafers + dual historical analyses review isolation
    db_path = tmp_path / "round93_p1_34.db"
    sdb = YmsSqliteStore(db_path)
    for aid, wid in (("YMS-R93-A", "LOT-202612-01-W01"), ("YMS-R93-B", "LOT-202612-01-W05")):
        sdb.save_analysis(
            analysis_id=aid,
            wafer_id=wid,
            lot_id="LOT-202612-01",
            vision_route="onnx_only",
            final_pattern="Edge-Ring",
            yield_pct=77.5,
            status="pending_review",
            report={
                "defect_pattern": "Edge-Ring",
                "executive_summary": f"Round 93 回归测试 {aid}",
                "root_cause_hypotheses": [
                    {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
                ],
                "eight_d_draft": {"d5_corrective_actions": ["核查聚焦环"]},
                "cited_evidence_ids": ["ONNX-01", "STAT-01"],
            },
            trace=[],
            usage={"llm_calls": 1, "vlm_calls": 0, "total_tokens": 120, "total_latency_ms": 95},
        )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    # Real DuckDB lot wafers fed into resolveNextSelectedWaferId preserves a non-first wafer across reload
    lot_wafers_resp = client.get("/api/yms/lots/LOT-202612-01/wafers")
    assert lot_wafers_resp.status_code == 200
    real_wafers = lot_wafers_resp.json()["wafers"]
    assert len(real_wafers) >= 3
    non_first_wid = real_wafers[-1]["wafer_id"]
    assert non_first_wid != real_wafers[0]["wafer_id"]
    reloaded_choice = _run_analysis_locate_helper(
        "resolveNextSelectedWaferId",
        [{"wafers": real_wafers, "pendingWaferId": None, "currentWaferId": non_first_wid}],
    )
    assert reloaded_choice == {"nextWaferId": non_first_wid, "consumedPending": False}

    # Confirm YMS-R93-B, then reject YMS-R93-A -> read back both and verify patchPinnedAnalysisReview keeps B intact
    conf_b = client.post("/api/yms/analyses/YMS-R93-B/review", json={"decision": "confirmed"})
    assert conf_b.status_code == 200
    case_b = conf_b.json()["case_id"]
    rec_b_norm = _run_normalize_analysis_record(client.get("/api/yms/analyses/YMS-R93-B").json(), case_b)

    rej_a = client.post(
        "/api/yms/analyses/YMS-R93-A/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    )
    assert rej_a.status_code == 200
    rec_a_server = client.get("/api/yms/analyses/YMS-R93-A").json()
    assert rec_a_server["status"] == "rejected" and rec_a_server["rejection_reason"] == "视觉误判"

    after_stale_patch = _run_analysis_locate_helper(
        "patchPinnedAnalysisReview",
        [rec_b_norm, "YMS-R93-A", "rejected", {"caseId": None, "rejectionReason": "视觉误判"}],
    )
    assert after_stale_patch == rec_b_norm
    assert after_stale_patch["status"] == "confirmed"
    assert after_stale_patch["linked_case_id"] == case_b


def test_round94_p1_35_wafer_a11y_role_mobile_drawer_focus_narrow_layout_and_fdc_contrast_focus(
    tmp_path,
    monkeypatch,
) -> None:
    import re

    # 1. Happy path + boundary + negative: Node verification of collapsed-nav aria-label & mobile drawer focus handoff
    assert (
        _run_focus_trap_helper(
            "getNavItemAccessibleLabel",
            [{"id": "yms", "label": "YMS 良率归因", "badge": "在线"}, False],
        )
        == "YMS 良率归因（在线）"
    )
    assert (
        _run_focus_trap_helper(
            "getNavItemAccessibleLabel",
            [{"id": "registry", "label": "Agent 注册中心", "badge": ""}, False],
        )
        == "Agent 注册中心"
    )
    # Expanded sidebar lets visible text + badge speak naturally (returns undefined -> serialized absent)
    node = _find_node()
    if node:
        util_url = (FRONTEND_SRC / "utils" / "focusTrap.js").resolve().as_uri()
        probe = subprocess.run(
            [
                node,
                "--input-type=module",
                "-e",
                f"import {{ FOCUSABLE_SELECTOR, getNavItemAccessibleLabel }} from '{util_url}';"
                "console.log(JSON.stringify({"
                "expandedIsUndef: getNavItemAccessibleLabel({ label: 'YMS', badge: '在线' }, true) === undefined,"
                "emptyLabelIsUndef: getNavItemAccessibleLabel({ label: '   ', badge: '在线' }, false) === undefined,"
                "nullItemIsUndef: getNavItemAccessibleLabel(null, false) === undefined,"
                "hasSummary: FOCUSABLE_SELECTOR.includes('summary')"
                "}));",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        probe_data = json.loads(probe.stdout.strip())
        assert probe_data == {
            "expandedIsUndef": True,
            "emptyLabelIsUndef": True,
            "nullItemIsUndef": True,
            "hasSummary": True,
        }

    assert _run_focus_trap_helper("resolveMobileDrawerCloseFocusTarget", ["navigate"]) == "heading"
    assert _run_focus_trap_helper("resolveMobileDrawerCloseFocusTarget", ["dismiss"]) == "trigger"
    assert _run_focus_trap_helper("resolveMobileDrawerCloseFocusTarget", [True]) == "trigger"
    for no_focus in (False, None, "", "unknown"):
        assert _run_focus_trap_helper("resolveMobileDrawerCloseFocusTarget", [no_focus]) == "none"

    # WCAG 2.1 AA contrast math for upgraded light-mode SVG axis (#475569) & placeholder (#64748b vs legacy #94a3b8)
    for bg in ("#ffffff", "#f8fafc"):
        assert _wcag_contrast_ratio("#475569", bg) >= 7.0
        assert _wcag_contrast_ratio("#64748b", bg) >= 4.5
        assert _wcag_contrast_ratio("#94a3b8", bg) < 3.0

    # 2. WaferMapCanvas: interactive canvas uses role="application" (NOT role="img" which intercepts arrow keys)
    wafer_canvas = (FRONTEND_SRC / "components" / "WaferMapCanvas.jsx").read_text(encoding="utf-8")
    canvas_tags = _extract_jsx_opening_tags(wafer_canvas, ("canvas",))
    interactive_canvas = [tag for _, tag in canvas_tags if "ref={canvasRef}" in tag]
    assert len(interactive_canvas) == 1
    assert 'role="application"' in interactive_canvas[0]
    assert 'role="img"' not in interactive_canvas[0]
    assert 'aria-describedby="wafer-map-die-status"' in interactive_canvas[0]
    assert 'aria-keyshortcuts="ArrowUp ArrowDown ArrowLeft ArrowRight Home End Escape"' in interactive_canvas[0]
    assert 'id="wafer-map-die-status"' in wafer_canvas

    # 3. App.jsx: collapsed desktop nav aria-label & mobile drawer close focus handoff to view heading
    app_jsx = (FRONTEND_SRC / "App.jsx").read_text(encoding="utf-8")
    for token in (
        "getNavItemAccessibleLabel",
        "resolveMobileDrawerCloseFocusTarget",
        "const viewHeadingRef = useRef(null);",
        "const collapsedAriaLabel = getNavItemAccessibleLabel(item, sidebarOpen);",
        "aria-label={collapsedAriaLabel}",
        'closeMobileDrawer(resolveMobileDrawerCloseFocusTarget("navigate"))',
        "ref={viewHeadingRef}",
        "tabIndex={-1}",
    ):
        assert token in app_jsx
    # Raw setSidebarOpen(false) on mobile nav click without focus handoff must be gone
    nav_idx = app_jsx.index('id="fab-primary-nav"')
    nav_end = app_jsx.index("</nav>", nav_idx)
    nav_block = app_jsx[nav_idx:nav_end]
    assert "setSidebarOpen(false)" not in nav_block

    # 4. 390px narrow-screen non-truncation / wrapping contracts across AgentRegistryView, YmsCaseKnowledgeView, FdcDrawer
    registry_view = (FRONTEND_SRC / "components" / "AgentRegistryView.jsx").read_text(encoding="utf-8")
    kb_view = (FRONTEND_SRC / "components" / "YmsCaseKnowledgeView.jsx").read_text(encoding="utf-8")
    fdc_drawer = (FRONTEND_SRC / "components" / "FdcDrawer.jsx").read_text(encoding="utf-8")
    fdc_view = (FRONTEND_SRC / "components" / "FdcWorkbenchView.jsx").read_text(encoding="utf-8")
    index_css = (FRONTEND_SRC / "index.css").read_text(encoding="utf-8")

    # Both AgentRegistryView trend readout status bars must wrap (break-words) instead of single-line truncate
    assert registry_view.count("text-slate-600 dark:text-slate-300 break-words leading-relaxed") == 2
    assert "text-slate-600 dark:text-slate-300 truncate" not in registry_view
    assert "gap-1 sm:gap-1.5 pt-1" in registry_view

    # YmsCaseKnowledgeView audit row button must wrap gracefully on 390px instead of crushing wafer_id
    assert "flex flex-wrap sm:flex-nowrap items-start sm:items-center justify-between gap-x-2 gap-y-1.5" in kb_view
    assert "flex flex-wrap items-baseline gap-x-1.5 gap-y-0.5" in kb_view
    assert "flex flex-wrap items-center gap-1 pl-5 sm:pl-0 sm:shrink-0" in kb_view

    # FdcDrawer narrow-screen wrapping across sparkline header, subsystem row, root_cause_sensors, related_cases & body padding
    for token in (
        "flex flex-wrap items-center justify-between gap-1 text-[11px] mb-1",
        "flex-1 overflow-y-auto p-4 sm:p-5 space-y-4 text-xs",
        "flex flex-wrap items-center justify-between gap-2",
        "min-w-0 flex flex-wrap items-baseline gap-x-2 gap-y-0.5",
        "flex flex-wrap items-center gap-2 font-mono text-[11px] shrink-0",
        "min-w-0 break-words font-semibold text-slate-900 dark:text-slate-100 leading-snug",
    ):
        assert token in fdc_drawer
    assert 'className="flex items-center justify-between"' not in fdc_drawer
    assert 'className="flex items-center justify-between text-[11px] mb-1"' not in fdc_drawer

    # 5. Platform-wide WCAG AA contrast & focus-visible rings (including summary:focus-visible & all FDC/KB inputs)
    assert "summary:focus-visible" in index_css
    assert 'fill={isDark ? "#94a3b8" : "#475569"}' in fdc_view
    assert 'fill={isDark ? "#94a3b8" : "#64748b"}' not in fdc_view

    light_slate500_re = re.compile(r"(?<![a-z]:)text-slate-500\b")
    light_slate400_re = re.compile(r"(?<![a-z]:)text-slate-400\b")
    light_placeholder400_re = re.compile(r"(?<!dark:)placeholder:text-slate-400\b")
    for name, src in (
        ("FdcWorkbenchView.jsx", fdc_view),
        ("YmsCaseKnowledgeView.jsx", kb_view),
        ("FdcDrawer.jsx", fdc_drawer),
        ("AgentRegistryView.jsx", registry_view),
        ("WaferMapCanvas.jsx", wafer_canvas),
        ("App.jsx", app_jsx),
    ):
        assert not light_slate500_re.search(src), f"Residual light text-slate-500 in {name}"
        assert not light_slate400_re.search(src), f"Residual light text-slate-400 in {name}"
        assert "dark:text-slate-500" not in src, f"Residual dark:text-slate-500 in {name}"
        assert not light_placeholder400_re.search(src), f"Residual light placeholder:text-slate-400 in {name}"
        assert "dark:placeholder:text-slate-500" not in src, f"Residual dark:placeholder:text-slate-500 in {name}"

    # Every visible <input>, <select>, and <summary> in FdcWorkbenchView & YmsCaseKnowledgeView must have focus-visible:ring-
    for name, src in (("FdcWorkbenchView.jsx", fdc_view), ("YmsCaseKnowledgeView.jsx", kb_view)):
        controls = _extract_jsx_opening_tags(src, ("input", "select", "summary"))
        visible_controls = [(ln, tag) for ln, tag in controls if 'type="file"' not in tag]
        assert len(visible_controls) >= 4
        missing_ring = [
            (ln, tag[:120].replace("\n", " "))
            for ln, tag in visible_controls
            if "focus-visible:ring-" not in tag
        ]
        assert not missing_ring, f"Visible form/summary controls missing focus-visible ring in {name}: {missing_ring}"

    # 6. Write -> Read-Back closed loop: confirm long-ID analysis -> read back analyses & observability trend -> nav badge label
    db_path = tmp_path / "round94_p1_35.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-R94-A11Y-001",
        wafer_id="LOT-202612-05-W01-COMPOSITE",
        lot_id="LOT-202612-05",
        vision_route="vlm_reviewed",
        final_pattern="Edge-Ring+Scratch",
        yield_pct=71.2,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring+Scratch",
            "executive_summary": "Round 94 无障碍与 390px 窄屏适配写后读闭环验证",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["核查聚焦环与机械手校准"]},
            "cited_evidence_ids": ["ONNX-01", "VLM-01", "STAT-01"],
        },
        trace=[],
        usage={"llm_calls": 1, "vlm_calls": 1, "total_tokens": 1480, "total_latency_ms": 920},
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    client = TestClient(app)

    conf = client.post("/api/yms/analyses/YMS-R94-A11Y-001/review", json={"decision": "confirmed"})
    assert conf.status_code == 200
    cid = conf.json()["case_id"]
    assert cid

    analyses_back = client.get("/api/yms/analyses?limit=20").json()
    matched_row = next(a for a in analyses_back["analyses"] if a["analysis_id"] == "YMS-R94-A11Y-001")
    assert matched_row["wafer_id"] == "LOT-202612-05-W01-COMPOSITE"
    assert matched_row["final_pattern"] == "Edge-Ring+Scratch"
    assert matched_row["linked_case_id"] == cid

    obs_back = client.get("/api/hub/observability").json()
    trend_row = next(t for t in obs_back["recent_trend"] if t["analysis_id"] == "YMS-R94-A11Y-001")
    assert trend_row["latency_ms"] == 920
    assert trend_row["total_tokens"] == 1480

    # Verify live nav badge formatted into collapsed sidebar accessible name
    nav_label = _run_focus_trap_helper(
        "getNavItemAccessibleLabel",
        [{"id": "registry", "label": "Agent 注册中心", "badge": "2/4"}, False],
    )
    assert nav_label == "Agent 注册中心（2/4）"




















