from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import numpy as np

from app.agent import graph as graph_mod
from app.agent.knowledge import _tokenize, search_knowledge_and_cases
from app.agent.verifier import collect_valid_entities, verify_report
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import BASE_DIR
from app.db.sqlite_store import YmsSqliteStore
import app.main as main_mod
from app.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_knowledge_chinese_long_sentence_and_exact_defect_type(tmp_path) -> None:
    # 1. Compound identifier sub-tokenization
    toks = _tokenize("Edge-Ring ETCH_MAIN contact_res_ohm")
    assert {"edge-ring", "edge", "ring", "etch_main", "etch", "main", "contact", "res", "ohm"} <= toks

    # 2. Boundary: continuous unspaced Chinese sentence must rank KB-01 (Edge-Ring) #1
    res = search_knowledge_and_cases(
        query="晶圆边缘环刻蚀机台接触电阻偏高如何排查",
        defect_type="",
        sqlite_store=None,
        top_k=4,
    )
    assert res
    assert res[0]["evidence_id"] == "KB-01"
    assert res[0]["defect_type"] == "Edge-Ring"

    # 3. Boundary: Edge-Loc must NOT boost Loc (KB-06) via substring 'loc' collision
    edge_loc_res = search_knowledge_and_cases(
        query="单侧边缘局部集中失效",
        defect_type="Edge-Loc",
        sqlite_store=None,
        top_k=4,
    )
    assert edge_loc_res[0]["evidence_id"] == "KB-05"
    kb05 = next(d for d in edge_loc_res if d["evidence_id"] == "KB-05")
    kb06 = next((d for d in edge_loc_res if d["evidence_id"] == "KB-06"), None)
    if kb06 is not None:
        assert kb05["score"] - kb06["score"] >= 6.0

    # 4. Composite defect_type boosts both components
    comp_res = search_knowledge_and_cases(
        query="",
        defect_type="Edge-Ring+Scratch",
        sqlite_store=None,
        top_k=3,
    )
    top2_ids = {d["evidence_id"] for d in comp_res[:2]}
    assert top2_ids == {"KB-01", "KB-03"}

    # 5. Verified case memory carries structured root entity fields
    sdb = YmsSqliteStore(tmp_path / "kb_cases.db")
    sdb.save_analysis(
        analysis_id="YMS-KB-CASE-1",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=79.5,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 聚焦环磨损导致边缘接触电阻升高",
            "root_cause_hypotheses": [
                {
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "confidence": 0.94,
                    "rationale": "RF hours > 360h",
                    "evidence_ids": ["STAT-01"],
                }
            ],
            "eight_d_draft": {"d5_corrective_actions": ["更换 CH-B 聚焦环并跑控片"]},
            "cited_evidence_ids": ["STAT-01"],
        },
        trace=[],
        usage={},
    )
    sdb.submit_review("YMS-KB-CASE-1", decision="confirmed")
    with_cases = search_knowledge_and_cases(
        query="ETCH-03 聚焦环 接触电阻",
        defect_type="Edge-Ring",
        sqlite_store=sdb,
        top_k=4,
    )
    case_item = next(d for d in with_cases if d["source"] == "verified_case_memory")
    assert case_item["root_step"] == "ETCH_MAIN"
    assert case_item["root_tool"] == "ETCH-03"
    assert case_item["root_chamber"] == "CH-B"


def test_verifier_entity_grounding_and_tool_formatter() -> None:
    commonality = {
        "suspects": [
            {"evidence_id": "STAT-01", "step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
        ]
    }
    valid_entities = collect_valid_entities(commonality=commonality)
    assert ("ETCH_MAIN", "ETCH-03", "CH-B") in valid_entities

    base_report = {
        "defect_pattern": "Edge-Ring",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "ETCH-03 CH-B 聚焦环老化",
        "root_cause_hypotheses": [
            {
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-99",
                "chamber_id": "CH-Z",
                "confidence": 0.88,
                "rationale": "幻觉机台",
                "evidence_ids": ["STAT-01"],
            }
        ],
        "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        "eight_d_draft": {
            "d2_problem": "p",
            "d3_containment": ["c"],
            "d4_root_cause": "r",
            "d5_corrective_actions": ["a"],
            "d6_verification": ["v"],
        },
    }

    # Negative: fabricated entity rejected when valid_entities is populated
    parsed, errors = verify_report(
        base_report,
        {"ONNX-01", "STAT-01"},
        valid_entities=valid_entities,
    )
    assert parsed is None
    assert any("ETCH-99" in e and "CH-Z" in e for e in errors)

    # Negative/Boundary: empty valid_entities (e.g., CUSTOM_UPLOAD without routing) MUST block fabricated entities
    parsed_custom_bad, errors_custom_bad = verify_report(
        base_report,
        {"ONNX-01", "STAT-01"},
        valid_entities=set(),
    )
    assert parsed_custom_bad is None
    assert any("ETCH-99" in e and "root_cause_hypotheses" in e for e in errors_custom_bad)

    # Happy boundary: standalone CUSTOM_UPLOAD with empty root_cause_hypotheses passes when valid_entities=set()
    standalone_report = {**base_report, "root_cause_hypotheses": []}
    parsed_custom_ok, errors_custom_ok = verify_report(
        standalone_report,
        {"ONNX-01", "STAT-01"},
        valid_entities=set(),
    )
    assert parsed_custom_ok is not None and errors_custom_ok == []

    # Explicit opt-out: valid_entities=None skips entity grounding check
    parsed_opt_out, errors_opt_out = verify_report(
        base_report,
        {"ONNX-01", "STAT-01"},
        valid_entities=None,
    )
    assert parsed_opt_out is not None and errors_opt_out == []

    # Boundary: _format_tool_result_for_llm preserves evidence_id and valid JSON on bulky payloads
    bulky = {
        "ok": True,
        "rows": [{"wafer_id": f"W-{i:03d}", "note": "x" * 120} for i in range(30)],
        "sparklines": [[1.0] * 200],
        "causal_summary": "BCl3 Flow 异常振荡与腔室压力尖峰",
        "evidence_id": "FDC-01",
    }
    formatted = graph_mod._format_tool_result_for_llm(bulky, max_chars=1200)
    parsed_fmt = json.loads(formatted)
    assert parsed_fmt["evidence_id"] == "FDC-01"
    assert parsed_fmt["causal_summary"] == "BCl3 Flow 异常振荡与腔室压力尖峰"
    assert "sparklines" not in parsed_fmt


def test_followup_full_context_multiturn_whitespace_and_fallback(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "followup_full.db"
    sdb = YmsSqliteStore(db_path)

    long_summary = "边缘环异常确认由 ETCH-03 CH-B 引发。" + ("详细工艺说明" * 400)
    sdb.save_analysis(
        analysis_id="YMS-FU-001",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=80.28,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "is_composite": False,
            "severity": "high",
            "executive_summary": long_summary,
            "root_cause_hypotheses": [
                {
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "confidence": 0.95,
                    "rationale": "Fisher p=0.000003",
                    "evidence_ids": ["STAT-01", "SQL-01", "FDC-01"],
                }
            ],
            "cited_evidence_ids": ["ONNX-01", "STAT-01", "SQL-01", "FDC-01"],
            "eight_d_draft": {
                "d2_problem": "LOT-202612-01-W01 Edge-Ring 良率跌至 80.28%",
                "d3_containment": ["暂停 CH-B 派工"],
                "d4_root_cause": "Focus Ring RF 超限磨损",
                "d5_corrective_actions": ["更换 CH-B 聚焦环并跑 2 片控片"],
                "d6_verification": ["连续 2 批控片良率 >= 96%"],
            },
        },
        trace=[
            {
                "node": "commonality_engine",
                "data": {
                    "total_wafers": 25,
                    "abnormal_wafers": 8,
                    "normal_wafers": 17,
                    "suspects": [
                        {
                            "evidence_id": "STAT-01",
                            "step_id": "ETCH_MAIN",
                            "tool_id": "ETCH-03",
                            "chamber_id": "CH-B",
                            "p_value": 0.000003,
                        }
                    ],
                },
            },
            {
                "node": "tool_call",
                "data": {
                    "tool": "run_readonly_sql",
                    "arguments": {"sql": "SELECT chamber_id, AVG(contact_res_ohm) FROM v_wat_metrics"},
                    "result": {
                        "ok": True,
                        "evidence_id": "SQL-01",
                        "rows": [{"chamber_id": "CH-B", "avg_contact_res_ohm": 48.6}],
                    },
                },
            },
            {
                "node": "tool_call",
                "data": {
                    "tool": "query_fdc_equipment_health",
                    "arguments": {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"},
                    "result": {
                        "ok": True,
                        "connected": True,
                        "evidence_id": "FDC-01",
                        "causal_summary": "BCl3 Flow 振荡 z=6.868",
                        "sparklines": [[1.0] * 100],
                    },
                },
            },
        ],
        usage={"llm_calls": 2, "vlm_calls": 0, "total_tokens": 1200},
    )

    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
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

    captured_payloads: list[dict] = []
    raise_error = False

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": "基于 SQL-01 与 FDC-01，CH-B 接触电阻达 48.6 ohm，建议立即更换聚焦环。"}}]}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            if raise_error:
                raise httpx.ReadTimeout("upstream timeout")
            captured_payloads.append(json)
            return _FakeResp()

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeAsyncClient)
    client = TestClient(app)

    # Negative: whitespace-only question rejected with 422
    ws_resp = client.post("/api/yms/analyses/YMS-FU-001/followup", json={"question": "   \n  "})
    assert ws_resp.status_code == 422

    # Happy path: multi-turn history + full trace evidence (SQL-01, FDC-01, eight_d_draft) sent without truncation
    fu_resp = client.post(
        "/api/yms/analyses/YMS-FU-001/followup",
        json={
            "question": "那为什么先换聚焦环而不是先调工艺？",
            "history": [
                {"role": "user", "content": "CH-B 的接触电阻是多少？"},
                {"role": "assistant", "content": "SQL-01 显示 CH-B 平均接触电阻为 48.6 ohm。"},
            ],
        },
    )
    assert fu_resp.status_code == 200
    body = fu_resp.json()
    assert body["fallback"] is False
    assert "48.6" in body["answer"]

    sent_msgs = captured_payloads[-1]["messages"]
    sys_msg = sent_msgs[0]["content"]
    assert "更换 CH-B 聚焦环并跑 2 片控片" in sys_msg  # eight_d_draft preserved despite long summary
    assert "SQL-01" in sys_msg and "48.6" in sys_msg
    assert "FDC-01" in sys_msg and "BCl3 Flow 振荡 z=6.868" in sys_msg
    assert "sparklines" not in sys_msg
    assert sent_msgs[1] == {"role": "user", "content": "CH-B 的接触电阻是多少？"}
    assert sent_msgs[2] == {"role": "assistant", "content": "SQL-01 显示 CH-B 平均接触电阻为 48.6 ohm。"}
    assert sent_msgs[3] == {"role": "user", "content": "那为什么先换聚焦环而不是先调工艺？"}

    # Negative: upstream LLM timeout degrades gracefully instead of HTTP 500
    raise_error = True
    deg_resp = client.post(
        "/api/yms/analyses/YMS-FU-001/followup",
        json={"question": "请再确认一次结论"},
    )
    assert deg_resp.status_code == 200
    deg_body = deg_resp.json()
    assert deg_body["fallback"] is True
    assert "降级追问回复" in deg_body["answer"]

    # Contract: frontend App.jsx sends history in handleYmsFollowup
    app_jsx = (PROJECT_ROOT / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8")
    assert "ymsFollowups.slice" in app_jsx
    assert "history" in app_jsx


def test_stream_yms_rejects_uncalled_kb_and_fake_entity_then_recovers_and_persists(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "e2e_verify_retry.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    wafer_map = np.asarray(rec["wafer_map"], dtype=np.uint8)

    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=3,
    )

    llm_turn = 0
    captured_prompts: list[list[dict]] = []

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self._content = content

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": {"content": self._content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 80, "total_tokens": 180},
            }

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            nonlocal llm_turn
            llm_turn += 1
            captured_prompts.append(json["messages"])
            if llm_turn == 1:
                # Attempt 1: hallucinated uncalled KB-01 + fake entity ETCH-99 / CH-Z
                bad = {
                    "defect_pattern": "Edge-Ring",
                    "is_composite": False,
                    "severity": "high",
                    "executive_summary": "初稿引用了未调用的 KB-01 与虚构机台 ETCH-99",
                    "root_cause_hypotheses": [
                        {
                            "step_id": "ETCH_MAIN",
                            "tool_id": "ETCH-99",
                            "chamber_id": "CH-Z",
                            "confidence": 0.9,
                            "rationale": "fake",
                            "evidence_ids": ["STAT-01", "KB-01"],
                        }
                    ],
                    "cited_evidence_ids": ["ONNX-01", "STAT-01", "KB-01"],
                    "eight_d_draft": {
                        "d2_problem": "p",
                        "d3_containment": ["c"],
                        "d4_root_cause": "r",
                        "d5_corrective_actions": ["a"],
                        "d6_verification": ["v"],
                    },
                }
                return _FakeResp(json_module_dumps(bad))

            # Attempt 2 (reflect_retry): grounded on STAT-01 & ETCH-03 / CH-B
            good = {
                "defect_pattern": "Edge-Ring",
                "is_composite": False,
                "severity": "high",
                "executive_summary": "修正后仅引用已验证证据 ONNX-01 与 STAT-01（ETCH-03/CH-B）",
                "root_cause_hypotheses": [
                    {
                        "step_id": "ETCH_MAIN",
                        "tool_id": "ETCH-03",
                        "chamber_id": "CH-B",
                        "confidence": 0.95,
                        "rationale": "STAT-01 指向 ETCH-03 CH-B",
                        "evidence_ids": ["STAT-01"],
                    }
                ],
                "cited_evidence_ids": ["ONNX-01", "STAT-01"],
                "eight_d_draft": {
                    "d2_problem": "Edge-Ring 异常",
                    "d3_containment": ["暂停 CH-B"],
                    "d4_root_cause": "CH-B 聚焦环磨损",
                    "d5_corrective_actions": ["更换聚焦环"],
                    "d6_verification": ["控片验证 >=96%"],
                },
            }
            return _FakeResp(json_module_dumps(good))

    def json_module_dumps(obj: dict) -> str:
        return json.dumps(obj, ensure_ascii=False)

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    async def _run() -> list[dict]:
        events: list[dict] = []
        async for evt in graph_mod.stream_yms_analysis(
            wafer_map=wafer_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            events.append(evt)
        return events

    events = asyncio.run(_run())
    verify_evts = [e["data"] for e in events if e["event"] == "verify"]
    assert len(verify_evts) == 2
    assert verify_evts[0]["passed"] is False
    assert any("KB-01" in err for err in verify_evts[0]["errors"])
    assert any("ETCH-99" in err for err in verify_evts[0]["errors"])
    assert verify_evts[1]["passed"] is True

    # Retry prompt surfaced valid entities
    retry_prompt = captured_prompts[1][-1]["content"]
    assert "ETCH-03" in retry_prompt and "CH-B" in retry_prompt

    done_data = next(e["data"] for e in events if e["event"] == "done")
    assert done_data["report"]["generation_mode"] == "deepseek_verified:deepseek-chat"

    # Write -> Read-back verification
    saved = sdb.get_analysis(done_data["analysis_id"])
    assert saved is not None
    assert saved["report"]["root_cause_hypotheses"][0]["tool_id"] == "ETCH-03"


def test_graph_helpers_and_stream_branches_vlm_custom_breaker_and_fallbacks(tmp_path, monkeypatch) -> None:
    from dataclasses import replace as dc_replace
    from app.config import get_settings
    from app.vision.onnx_infer import VisionPrediction, WaferOnnxClassifier

    # 1. _extract_json_obj variants
    assert graph_mod._extract_json_obj('```json\n{"defect_pattern": "Scratch"}\n```') == {"defect_pattern": "Scratch"}
    assert graph_mod._extract_json_obj("[1, 2, 3]") is None
    assert graph_mod._extract_json_obj('思考后输出：{"severity": "high"} 完毕') == {"severity": "high"}
    assert graph_mod._extract_json_obj("文本 {bad-json}") is None
    assert graph_mod._extract_json_obj("no json object") is None

    # 2. _format_tool_result_for_llm: small pass-through, documents truncation, and double truncation to 2 items
    small_res = {"ok": True, "evidence_id": "SQL-01", "rows": [{"a": 1}]}
    assert json.loads(graph_mod._format_tool_result_for_llm(small_res, max_chars=2400))["evidence_id"] == "SQL-01"

    docs_payload = {
        "ok": True,
        "documents": [
            {
                "evidence_id": f"KB-{i:02d}",
                "defect_type": "Edge-Ring",
                "title": f"Title-{i}",
                "mechanism": "M" * 400,
                "wat_signature": "vt",
                "recommended_actions": ["a1", "a2", "a3"],
            }
            for i in range(5)
        ],
        "rows": [{"id": i, "payload": "Z" * 160} for i in range(10)],
    }
    formatted_docs = json.loads(graph_mod._format_tool_result_for_llm(docs_payload, max_chars=1250))
    assert len(formatted_docs["documents"]) == 3
    assert len(formatted_docs["documents"][0]["mechanism"]) == 200
    assert len(formatted_docs["documents"][0]["recommended_actions"]) == 2
    assert len(formatted_docs["rows"]) == 2
    assert formatted_docs["rows_truncated"] is True

    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    wafer_map = np.asarray(rec["wafer_map"], dtype=np.uint8)

    # 3. VLM review branch + composite secondary_label merge + CUSTOM_UPLOAD + LLM circuit breaker
    sdb_vlm = YmsSqliteStore(tmp_path / "graph_vlm_branches.db")
    low_conf_pred = VisionPrediction(
        top1_label="Edge-Ring",
        top1_prob=0.68,
        top2_label="Scratch",
        top2_prob=0.25,
        margin=0.43,
        probabilities={"Edge-Ring": 0.68, "Scratch": 0.25},
        needs_vlm_review=True,
        vlm_trigger_reasons=["low_confidence"],
        inference_ms=1.2,
        feature_summary={
            "radial_ring_fail_rates": [0.02, 0.04, 0.1, 0.2, 0.72],
            "edge_coverage_ratio": 0.75,
            "scratch_line_peak": 0.45,
            "composite_score": 0.35,
            "yield_pct": 80.5,
        },
        feature_vector=[0.1] * 28,
    )
    monkeypatch.setattr(WaferOnnxClassifier, "predict", lambda _self, _wm, settings=None: low_conf_pred)

    async def _fake_vlm_review(_wm, _pred, settings=None):
        return {
            "evidence_id": "VLM-01",
            "route": "vlm_reviewed",
            "model": "glm-4v-flash",
            "final_label": "Edge-Ring",
            "is_composite": True,
            "secondary_label": "Scratch",
            "visual_observation": "边缘环叠加划痕",
            "confidence": 0.89,
            "latency_ms": 15.0,
            "usage": {"total_tokens": 55},
        }

    monkeypatch.setattr(graph_mod, "review_wafer_with_vlm", _fake_vlm_review)

    async def _collect_stream(**kwargs) -> list[dict]:
        evts = []
        async for ev in graph_mod.stream_yms_analysis(**kwargs):
            evts.append(ev)
        return evts

    cfg_vlm_and_llm_breaker = dc_replace(
        get_settings(),
        deepseek_api_key="test-key",
        vlm_api_key="test-vlm-key",
        vision_vlm_enabled=True,
        sqlite_path=tmp_path / "graph_vlm_branches.db",
        max_daily_vlm_calls=5,
        max_daily_llm_calls=0,  # trigger daily_llm_circuit_breaker
    )
    vlm_events = asyncio.run(
        _collect_stream(
            wafer_map=wafer_map,
            wafer_id="CUSTOM-01",
            lot_id="CUSTOM_UPLOAD",
            force_deep=True,
            settings=cfg_vlm_and_llm_breaker,
            duckdb_store=ddb,
            sqlite_store=sdb_vlm,
        )
    )
    vlm_evt = next(e["data"] for e in vlm_events if e["event"] == "vlm_review")
    assert vlm_evt["route"] == "vlm_reviewed"
    comm_evt = next(e["data"] for e in vlm_events if e["event"] == "commonality")
    assert comm_evt == {"lot_id": "CUSTOM_UPLOAD", "total_wafers": 1, "abnormal_wafers": 1, "normal_wafers": 0, "suspects": []}
    done_vlm = next(e["data"] for e in vlm_events if e["event"] == "done")
    assert done_vlm["vision_route"] == "vlm_reviewed"
    assert done_vlm["report"]["defect_pattern"] == "Edge-Ring+Scratch"
    assert done_vlm["report"]["generation_mode"] == "deterministic_fallback:daily_llm_circuit_breaker"
    assert done_vlm["usage"]["vlm_calls"] == 1
    assert done_vlm["usage"]["total_tokens"] == 55

    # 3b. VLM disabled & VLM daily breaker must NOT crash on SimpleNamespace or burn VLM quota
    ns_vlm_disabled = SimpleNamespace(
        deepseek_api_key="",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="key-present",
        vlm_base_url="https://example.invalid/v1",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=tmp_path / "graph_vlm_disabled.db",
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=10,
        max_daily_vlm_calls=0,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=2,
    )
    sdb_disabled = YmsSqliteStore(tmp_path / "graph_vlm_disabled.db")
    disabled_evts = asyncio.run(
        _collect_stream(
            wafer_map=wafer_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=ns_vlm_disabled,
            duckdb_store=ddb,
            sqlite_store=sdb_disabled,
        )
    )
    assert next(e["data"] for e in disabled_evts if e["event"] == "vlm_review")["route"] == "text_fallback"
    assert sdb_disabled.get_observability_summary()["daily_quota"]["vlm_used"] == 0

    ns_vlm_breaker = SimpleNamespace(**{**ns_vlm_disabled.__dict__, "vision_vlm_enabled": True})
    breaker_evts = asyncio.run(
        _collect_stream(
            wafer_map=wafer_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=ns_vlm_breaker,
            duckdb_store=ddb,
            sqlite_store=sdb_disabled,
        )
    )
    vlm_breaker_data = next(e["data"] for e in breaker_evts if e["event"] == "vlm_review")
    assert "daily_vlm_circuit_breaker" in vlm_breaker_data["visual_observation"]

    # 4. Malformed tool JSON args + double verify failure -> deterministic fallback & llm_runtime_error fallback
    llm_mode = "double_verify_fail"
    step_call = 0

    class _FakeResp:
        def __init__(self, msg: dict) -> None:
            self._msg = msg

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": self._msg}], "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            nonlocal step_call
            if llm_mode == "runtime_error":
                raise httpx.ReadTimeout("simulated deepseek timeout")
            step_call += 1
            if step_call == 1:
                return _FakeResp(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc-bad-json",
                                "type": "function",
                                "function": {"name": "find_similar_wafers", "arguments": "{not-json"},
                            }
                        ],
                    }
                )
            # Both initial answer and reflect_retry return invalid report (missing required fields / unverified ID)
            return _FakeResp({"role": "assistant", "content": '{"defect_pattern": "Edge-Ring", "cited_evidence_ids": ["FAKE-99"]}'})

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    cfg_llm = dc_replace(
        get_settings(),
        deepseek_api_key="test-key",
        vlm_api_key="",
        vision_vlm_enabled=False,
        sqlite_path=tmp_path / "graph_llm_fallbacks.db",
        max_daily_llm_calls=50,
        max_agent_steps=2,
    )
    sdb_llm = YmsSqliteStore(tmp_path / "graph_llm_fallbacks.db")

    fail_evts = asyncio.run(
        _collect_stream(
            wafer_map=wafer_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg_llm,
            duckdb_store=ddb,
            sqlite_store=sdb_llm,
        )
    )
    bad_json_tc = next(e["data"] for e in fail_evts if e["event"] == "tool_call")
    assert bad_json_tc["tool"] == "find_similar_wafers"
    assert bad_json_tc["result"]["ok"] is False
    assert bad_json_tc["result"]["error_type"] == "invalid_arguments"
    verify_list = [e["data"] for e in fail_evts if e["event"] == "verify"]
    assert len(verify_list) == 2
    assert verify_list[0]["passed"] is False and verify_list[0]["attempt"] == 1
    assert verify_list[1]["passed"] is False and verify_list[1]["attempt"] == 2
    done_fail = next(e["data"] for e in fail_evts if e["event"] == "done")
    assert done_fail["report"]["generation_mode"].startswith("deterministic_fallback:verification_failed:")
    assert sdb_llm.get_analysis(done_fail["analysis_id"]) is not None

    llm_mode = "runtime_error"
    err_evts = asyncio.run(
        _collect_stream(
            wafer_map=wafer_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg_llm,
            duckdb_store=ddb,
            sqlite_store=sdb_llm,
        )
    )
    done_err = next(e["data"] for e in err_evts if e["event"] == "done")
    assert done_err["report"]["generation_mode"] == "deterministic_fallback:llm_runtime_error:ReadTimeout"
    assert sdb_llm.get_analysis(done_err["analysis_id"]) is not None


def test_pitfall_preservation_non_current_entity_exclusion_and_followup_quota(tmp_path, monkeypatch) -> None:
    # 1. Happy + boundary: bulky search_yms_knowledge payload preserves PITFALL-* warnings alongside top 3 positive docs
    bulky_knowledge = {
        "ok": True,
        "documents": [
            {
                "evidence_id": f"KB-0{i}",
                "source": "yms_process_kb",
                "defect_type": "Edge-Ring",
                "title": f"正例机理 {i}",
                "mechanism": "M" * 450,
                "wat_signature": "contact_res_ohm",
                "recommended_actions": ["a1", "a2", "a3"],
            }
            for i in range(1, 5)
        ]
        + [
            {
                "evidence_id": "PITFALL-REJ-1",
                "source": "rejected_pitfall",
                "defect_type": "Edge-Ring",
                "root_step": "CVD_OXIDE",
                "root_tool": "CVD-01",
                "root_chamber": "CH-A",
                "rejection_reason": "共性归因偏差",
                "title": "驳回避坑提示 PITFALL-REJ-1",
                "mechanism": "历史曾误判 CVD-01 CH-A，实际应排查 ETCH-03 CH-B",
                "wat_signature": "勿复刻 CVD-01",
                "recommended_actions": ["核实 WAT 与 FDC 数据"],
            }
        ],
    }
    compacted_llm = json.loads(graph_mod._format_tool_result_for_llm(bulky_knowledge, max_chars=1200))
    compacted_ids = [d["evidence_id"] for d in compacted_llm["documents"]]
    assert compacted_ids == ["KB-01", "KB-02", "KB-03", "PITFALL-REJ-1"]
    pitfall_doc = compacted_llm["documents"][-1]
    assert pitfall_doc["source"] == "rejected_pitfall"
    assert pitfall_doc["root_tool"] == "CVD-01"

    compacted_followup = main_mod._compact_tool_result(bulky_knowledge, row_limit=2)
    assert [d["evidence_id"] for d in compacted_followup["documents"]] == ["KB-01", "KB-02", "KB-03", "PITFALL-REJ-1"]

    # 2. Negative/grounding: rejected_pitfall & verified_case_memory in evidence_catalog must NOT enter valid_entities
    entities_custom = collect_valid_entities(
        commonality={"suspects": []},
        evidence_catalog={
            "PITFALL-REJ-1": bulky_knowledge["documents"][-1],
            "CASE-HIST-9": {
                "evidence_id": "CASE-HIST-9",
                "source": "verified_case_memory",
                "root_step": "LITHO_DUV",
                "root_tool": "SCAN-04",
                "root_chamber": "STAGE-1",
            },
        },
        routing=[],
    )
    assert entities_custom == set()

    # On a real lot with ETCH-03/CH-B in commonality, citing rejected CVD-01/CH-A from PITFALL-REJ-1 must fail verify_report
    real_entities = collect_valid_entities(
        commonality={
            "suspects": [{"evidence_id": "STAT-01", "step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}]
        },
        evidence_catalog={"PITFALL-REJ-1": bulky_knowledge["documents"][-1]},
    )
    assert real_entities == {("ETCH_MAIN", "ETCH-03", "CH-B")}
    bad_pitfall_report = {
        "defect_pattern": "Edge-Ring",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "误引用了驳回案例中的 CVD-01",
        "root_cause_hypotheses": [
            {
                "step_id": "CVD_OXIDE",
                "tool_id": "CVD-01",
                "chamber_id": "CH-A",
                "confidence": 0.85,
                "rationale": "误把 PITFALL 当根因",
                "evidence_ids": ["PITFALL-REJ-1"],
            }
        ],
        "cited_evidence_ids": ["STAT-01", "PITFALL-REJ-1"],
        "eight_d_draft": {
            "d2_problem": "p",
            "d3_containment": ["c"],
            "d4_root_cause": "r",
            "d5_corrective_actions": ["a"],
            "d6_verification": ["v"],
        },
    }
    parsed_bad, errs_bad = verify_report(
        bad_pitfall_report,
        {"STAT-01", "PITFALL-REJ-1"},
        valid_entities=real_entities,
    )
    assert parsed_bad is None
    assert any("CVD-01" in e for e in errs_bad)

    # 3. Followup quota circuit breaker + token write -> read-back in observability
    db_path = tmp_path / "followup_quota.db"
    sdb = YmsSqliteStore(db_path)
    sdb.save_analysis(
        analysis_id="YMS-FU-QUOTA",
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=80.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 聚焦环异常",
            "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
        },
        trace=[],
        usage={},
    )
    cfg_state = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        sqlite_path=db_path,
        max_daily_llm_calls=1,
        max_daily_vlm_calls=5,
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg_state)

    class _QuotaResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": {"content": "首次追问回复：STAT-01 确认 CH-B 异常。"}}],
                "usage": {"total_tokens": 135},
            }

    class _QuotaAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return _QuotaResp()

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _QuotaAsyncClient)
    client = TestClient(app)

    # First call consumes the single daily LLM call & records 135 tokens
    ok_fu = client.post("/api/yms/analyses/YMS-FU-QUOTA/followup", json={"question": "请确认根因腔室"})
    assert ok_fu.status_code == 200
    assert ok_fu.json()["fallback"] is False

    # Write -> Read-back in observability
    obs = client.get("/api/hub/observability").json()
    assert obs["daily_quota"]["llm_used"] == 1
    assert obs["daily_quota"]["llm_remaining"] == 0
    assert obs["daily_quota"]["today_tokens"] == 135

    # Second call hits daily LLM circuit breaker and degrades safely
    tripped_fu = client.post("/api/yms/analyses/YMS-FU-QUOTA/followup", json={"question": "再次追问"})
    assert tripped_fu.status_code == 200
    tripped_body = tripped_fu.json()
    assert tripped_body["fallback"] is True
    assert "日调用限额熔断" in tripped_body["answer"]


def test_reflection_retry_turn_alternation_rag_defect_isolation_and_followup_composite(tmp_path, monkeypatch) -> None:
    from app.agent.verifier import build_deterministic_fallback_report

    # 1. Reflection retry preserves assistant draft and never emits tool -> user or user -> user
    db_path = tmp_path / "retry_turns.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    wafer_map = np.asarray(rec["wafer_map"], dtype=np.uint8)

    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=2,
    )

    captured_retry_msgs: list[list[dict]] = []
    call_idx = 0

    class _TurnResp:
        def __init__(self, message: dict) -> None:
            self._message = message

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": self._message}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            }

    class _TurnClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            nonlocal call_idx
            call_idx += 1
            captured_retry_msgs.append(list(json["messages"]))
            if call_idx == 1:
                return _TurnResp(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc-1",
                                "type": "function",
                                "function": {"name": "find_similar_wafers", "arguments": '{"top_k": 2}'},
                            }
                        ],
                    }
                )
            if call_idx == 2:
                # Invalid draft after tool call (uncalled KB-01)
                return _TurnResp(
                    {
                        "role": "assistant",
                        "content": json_dumps_safe(
                            {
                                "defect_pattern": "Edge-Ring",
                                "is_composite": False,
                                "severity": "high",
                                "executive_summary": "draft with uncalled KB-01",
                                "root_cause_hypotheses": [],
                                "cited_evidence_ids": ["KB-01"],
                                "eight_d_draft": {
                                    "d2_problem": "p",
                                    "d3_containment": ["c"],
                                    "d4_root_cause": "r",
                                    "d5_corrective_actions": ["a"],
                                    "d6_verification": ["v"],
                                },
                            }
                        ),
                    }
                )
            # Retry recovers cleanly
            return _TurnResp(
                {
                    "role": "assistant",
                    "content": json_dumps_safe(
                        {
                            "defect_pattern": "Edge-Ring",
                            "is_composite": False,
                            "severity": "high",
                            "executive_summary": "已修正引用 SIM-01 与 STAT-01",
                            "root_cause_hypotheses": [
                                {
                                    "step_id": "ETCH_MAIN",
                                    "tool_id": "ETCH-03",
                                    "chamber_id": "CH-B",
                                    "confidence": 0.94,
                                    "rationale": "STAT-01 & SIM-01 verified",
                                    "evidence_ids": ["STAT-01", "SIM-01"],
                                }
                            ],
                            "cited_evidence_ids": ["ONNX-01", "STAT-01", "SIM-01"],
                            "eight_d_draft": {
                                "d2_problem": "p",
                                "d3_containment": ["c"],
                                "d4_root_cause": "r",
                                "d5_corrective_actions": ["a"],
                                "d6_verification": ["v"],
                            },
                        }
                    ),
                }
            )

    def json_dumps_safe(obj: dict) -> str:
        return json.dumps(obj, ensure_ascii=False)

    monkeypatch.setattr(httpx, "AsyncClient", _TurnClient)

    async def _run_stream() -> list[dict]:
        evts = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=wafer_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            evts.append(ev)
        return evts

    evts = asyncio.run(_run_stream())
    assert len(captured_retry_msgs) == 3
    retry_roles = [m["role"] for m in captured_retry_msgs[2]]
    assert retry_roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert "draft with uncalled KB-01" in captured_retry_msgs[2][-2]["content"]
    done_ev = next(e["data"] for e in evts if e["event"] == "done")
    assert done_ev["report"]["generation_mode"] == "deepseek_verified:deepseek-chat"
    assert sdb.get_analysis(done_ev["analysis_id"]) is not None

    # 2. RAG defect mismatch isolation: Loc must NOT recall Edge-Loc KB, verified case, or pitfall
    rag_db = YmsSqliteStore(tmp_path / "rag_isolation.db")
    rag_db.save_analysis(
        analysis_id="YMS-ELOC-CONF",
        wafer_id="W-ELOC-1",
        lot_id="LOT-ELOC",
        vision_route="onnx_only",
        final_pattern="Edge-Loc",
        yield_pct=84.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Loc",
            "executive_summary": "涂胶机 EBR 喷嘴偏心导致单侧边缘局部缺陷",
            "root_cause_hypotheses": [
                {"step_id": "LITHO_DUV", "tool_id": "TRACK-02", "chamber_id": "EBR-1", "confidence": 0.9}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["校准 EBR 喷嘴"]},
        },
        trace=[],
        usage={},
    )
    rag_db.submit_review("YMS-ELOC-CONF", decision="confirmed")
    rag_db.save_analysis(
        analysis_id="YMS-ELOC-REJ",
        wafer_id="W-ELOC-2",
        lot_id="LOT-ELOC",
        vision_route="onnx_only",
        final_pattern="Edge-Loc",
        yield_pct=85.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Loc",
            "executive_summary": "误判 Edge-Loc 为 CMP",
            "root_cause_hypotheses": [
                {"step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "P-1", "confidence": 0.8}
            ],
        },
        trace=[],
        usage={},
    )
    rag_db.submit_review("YMS-ELOC-REJ", decision="rejected", rejection_reason="视觉误判")

    loc_hits = search_knowledge_and_cases(
        query="Loc",
        defect_type="Loc",
        sqlite_store=rag_db,
        top_k=4,
        include_pitfalls=True,
    )
    assert loc_hits
    assert loc_hits[0]["evidence_id"] == "KB-06"
    assert all(h["defect_type"] != "Edge-Loc" for h in loc_hits)

    # Querying with explicit tool keyword still matches non-defect fields safely
    tool_hits = search_knowledge_and_cases(
        query="Loc TRACK-02",
        defect_type="Loc",
        sqlite_store=rag_db,
        top_k=4,
        include_pitfalls=False,
    )
    assert any(h["source"] == "verified_case_memory" and h["root_tool"] == "TRACK-02" for h in tool_hits)

    # 3. Deterministic fallback ignores rejected_pitfall entries in kb_docs
    fallback_rep = build_deterministic_fallback_report(
        wafer_id="W-1",
        lot_id="LOT-1",
        final_pattern="Edge-Ring",
        is_composite=False,
        yield_pct=81.0,
        commonality={"suspects": []},
        kb_docs=[
            {
                "evidence_id": "PITFALL-BAD-1",
                "source": "rejected_pitfall",
                "mechanism": "错误归因不应进入 D4 根因",
                "recommended_actions": ["避坑项"],
            },
            {
                "evidence_id": "KB-01",
                "source": "yms_process_kb",
                "mechanism": "Focus Ring 磨损导致边缘环缺陷",
                "recommended_actions": ["检查 Focus Ring"],
            },
        ],
        vlm_result=None,
        fallback_reason="test",
    )
    assert "PITFALL-BAD-1" not in fallback_rep["cited_evidence_ids"]
    assert "KB-01" in fallback_rep["cited_evidence_ids"]
    assert "错误归因不应进入 D4 根因" not in fallback_rep["eight_d_draft"]["d4_root_cause"]

    # 4. Followup context exposes fdr_method & composite_unmasked and bounds bulky tool traces
    bulky_rec = {
        "analysis_id": "YMS-COMP-1",
        "wafer_id": "W-COMP",
        "lot_id": "LOT-COMP",
        "yield_pct": 72.0,
        "vision_route": "vlm_reviewed",
        "final_pattern": "Edge-Ring+Scratch",
        "status": "pending_review",
        "report": {"defect_pattern": "Edge-Ring+Scratch", "executive_summary": "双腔室复合异常"},
        "trace": [
            {
                "node": "commonality_engine",
                "data": {
                    "total_wafers": 25,
                    "abnormal_wafers": 12,
                    "normal_wafers": 13,
                    "fdr_method": "benjamini_hochberg",
                    "composite_unmasked": True,
                    "suspects": [],
                },
            }
        ]
        + [
            {
                "node": "tool_call",
                "data": {
                    "tool": "run_readonly_sql",
                    "arguments": {"sql": f"SELECT {i}"},
                    "result": {"ok": True, "evidence_id": f"SQL-{i:02d}", "rows": [{"x": "A" * 400} for _ in range(5)]},
                },
            }
            for i in range(1, 8)
        ],
    }
    ctx_obj = json.loads(main_mod._build_followup_context(bulky_rec, max_chars=2000))
    assert ctx_obj["evidence_trace"]["commonality"]["fdr_method"] == "benjamini_hochberg"
    assert ctx_obj["evidence_trace"]["commonality"]["composite_unmasked"] is True
    assert len(ctx_obj["evidence_trace"]["tool_evidences"]) == 4
    assert ctx_obj["evidence_trace"]["tool_evidences_truncated"] is True


def test_perspective_d_rag_aliases_vlm_label_norm_routing_context_and_verifier_guards(tmp_path, monkeypatch) -> None:
    from app.agent.verifier import build_deterministic_fallback_report, render_8d_markdown
    from app.vision.onnx_infer import VisionPrediction
    from app.vision import vlm_reviewer

    # 1. RAG Chinese alias recall & defect_type="" exact boundary inference (Loc vs Edge-Loc, composite query)
    scratch_hits = search_knowledge_and_cases(query="晶圆划痕怎么排查", defect_type="", sqlite_store=None, top_k=3)
    assert scratch_hits and scratch_hits[0]["evidence_id"] == "KB-03"

    mask_hits = search_knowledge_and_cases(query="掩膜污染局部团块", defect_type="", sqlite_store=None, top_k=3)
    assert mask_hits and mask_hits[0]["evidence_id"] == "KB-06"

    rf_hits = search_knowledge_and_cases(query="射频时长超限边缘环", defect_type="", sqlite_store=None, top_k=3)
    assert rf_hits and rf_hits[0]["evidence_id"] == "KB-01"

    rag_db = YmsSqliteStore(tmp_path / "rag_infer.db")
    rag_db.save_analysis(
        analysis_id="YMS-ELOC-P1",
        wafer_id="W-ELOC-9",
        lot_id="LOT-ELOC-9",
        vision_route="onnx_only",
        final_pattern="Edge-Loc",
        yield_pct=84.5,
        status="pending_review",
        report={"defect_pattern": "Edge-Loc", "executive_summary": "EBR 偏心"},
        trace=[],
        usage={},
    )
    rag_db.submit_review("YMS-ELOC-P1", decision="rejected", rejection_reason="视觉误判")

    loc_no_filter = search_knowledge_and_cases(query="Loc", defect_type="", sqlite_store=rag_db, top_k=4, include_pitfalls=True)
    assert loc_no_filter and loc_no_filter[0]["evidence_id"] == "KB-06"
    assert all(h["defect_type"] != "Edge-Loc" for h in loc_no_filter)

    comp_no_filter = search_knowledge_and_cases(query="Edge-Ring+Scratch", defect_type="", sqlite_store=None, top_k=3)
    assert {d["evidence_id"] for d in comp_no_filter[:2]} == {"KB-01", "KB-03"}
    assert search_knowledge_and_cases(query="", defect_type="", sqlite_store=None, top_k=3) == []

    # API contract check on /api/yms/knowledge/search
    client = TestClient(app)
    api_scratch = client.get("/api/yms/knowledge/search", params={"q": "晶圆划痕怎么排查", "top_k": 3})
    assert api_scratch.status_code == 200
    api_scratch_res = api_scratch.json()["results"]
    assert api_scratch_res and api_scratch_res[0]["evidence_id"] == "KB-03"
    assert api_scratch_res[0]["title"] and api_scratch_res[0]["mechanism"]

    api_loc = client.get("/api/yms/knowledge/search", params={"q": "Loc", "top_k": 3})
    assert api_loc.status_code == 200
    assert api_loc.json()["results"][0]["evidence_id"] == "KB-06"

    # 2. VLM label normalization: composite "Edge-Ring+Scratch", case/space variants, and rejecting "none" secondary
    pred = VisionPrediction(
        top1_label="Center",
        top1_prob=0.65,
        top2_label="Scratch",
        top2_prob=0.25,
        margin=0.40,
        probabilities={"Center": 0.65, "Scratch": 0.25},
        needs_vlm_review=True,
        vlm_trigger_reasons=["low_confidence"],
        inference_ms=1.0,
        feature_summary={"composite_score": 0.2},
        feature_vector=[0.0] * 28,
    )
    vlm_payloads = [
        {"final_label": "edge ring+scratch", "is_composite": False, "secondary_label": None, "confidence": 0.88},
        {"final_label": "near_full", "is_composite": False, "secondary_label": "none", "confidence": 0.91},
        {"final_label": "none", "is_composite": True, "secondary_label": "none", "confidence": 0.95},
    ]
    vlm_idx = 0

    class _VlmResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": json.dumps(self._payload)}}], "usage": {"total_tokens": 20}}

    class _VlmClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            nonlocal vlm_idx
            payload = vlm_payloads[vlm_idx]
            vlm_idx += 1
            return _VlmResp(payload)

    monkeypatch.setattr(httpx, "AsyncClient", _VlmClient)
    vlm_cfg = SimpleNamespace(
        vision_vlm_enabled=True,
        vlm_api_key="test-key",
        vlm_base_url="https://example.invalid/v1",
        vlm_model="glm-4v-flash",
    )
    wafer = np.ones((16, 16), dtype=np.uint8)
    r_comp = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wafer, pred, settings=vlm_cfg))
    assert r_comp["final_label"] == "Edge-Ring"
    assert r_comp["secondary_label"] == "Scratch"
    assert r_comp["is_composite"] is True

    r_nf = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wafer, pred, settings=vlm_cfg))
    assert r_nf["final_label"] == "Near-full"
    assert r_nf["secondary_label"] is None
    assert r_nf["is_composite"] is False

    r_none = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wafer, pred, settings=vlm_cfg))
    assert r_none["final_label"] == "none"
    assert r_none["secondary_label"] is None
    assert r_none["is_composite"] is False

    # 3. Verifier guards: blank fields, PITFALL-only / empty hypothesis evidence, top-level cited merge,
    #    composite dual-chamber fallback, and finite 8D confidence formatting
    valid_entities = {("ETCH_MAIN", "ETCH-03", "CH-B")}
    valid_eids = {"ONNX-01", "STAT-01", "SQL-01", "PITFALL-OLD1"}
    base_d8 = {
        "d2_problem": "Edge-Ring",
        "d3_containment": ["暂停 CH-B"],
        "d4_root_cause": "Focus Ring 磨损",
        "d5_corrective_actions": ["更换聚焦环"],
        "d6_verification": ["控片验证"],
    }

    # Negative: PITFALL-only hypothesis evidence & blank summary rejected
    pitfall_only_rep = {
        "defect_pattern": "   ",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "   ",
        "root_cause_hypotheses": [
            {
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "confidence": 0.9,
                "rationale": "仅引用避坑",
                "evidence_ids": ["PITFALL-OLD1"],
            }
        ],
        "cited_evidence_ids": ["ONNX-01", "PITFALL-OLD1"],
        "eight_d_draft": base_d8,
    }
    p_bad, errs_bad = verify_report(pitfall_only_rep, valid_eids, valid_entities=valid_entities)
    assert p_bad is None
    assert any("defect_pattern" in e for e in errs_bad)
    assert any("executive_summary" in e for e in errs_bad)
    assert any("non-PITFALL" in e for e in errs_bad)

    # Happy: hypothesis cites SQL-01 missing from cited_evidence_ids -> merged cleanly; PITFALL-* allowed in top-level
    merge_rep = {
        "defect_pattern": "Edge-Ring",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "已避开 PITFALL-OLD1 误判并由 STAT-01/SQL-01 确认 ETCH-03 CH-B",
        "root_cause_hypotheses": [
            {
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "confidence": 0.94,
                "rationale": "STAT-01 & SQL-01",
                "evidence_ids": ["STAT-01", "SQL-01"],
            }
        ],
        "cited_evidence_ids": ["ONNX-01", "PITFALL-OLD1"],
        "eight_d_draft": base_d8,
    }
    p_ok, errs_ok = verify_report(merge_rep, valid_eids, valid_entities=valid_entities)
    assert p_ok is not None and errs_ok == []
    assert p_ok.cited_evidence_ids == ["ONNX-01", "PITFALL-OLD1", "STAT-01", "SQL-01"]

    # Composite dual-chamber deterministic fallback includes both significant chambers
    dual_fb = build_deterministic_fallback_report(
        wafer_id="W-DUAL",
        lot_id="LOT-DUAL",
        final_pattern="Edge-Ring+Scratch",
        is_composite=True,
        yield_pct=71.2,
        commonality={
            "composite_unmasked": True,
            "suspects": [
                {
                    "evidence_id": "STAT-01",
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "p_value": 0.0002,
                    "p_value_fdr": 0.002,
                    "odds_ratio": 18.0,
                    "abnormal_coverage": 0.55,
                    "yield_delta_pct": -14.2,
                    "is_significant": True,
                },
                {
                    "evidence_id": "STAT-02",
                    "step_id": "CMP_POLISH",
                    "tool_id": "CMP-01",
                    "chamber_id": "PLATEN-2",
                    "p_value": 0.001,
                    "p_value_fdr": 0.008,
                    "odds_ratio": 14.5,
                    "abnormal_coverage": 0.50,
                    "yield_delta_pct": -12.6,
                    "is_significant": True,
                },
            ],
        },
        kb_docs=[],
        vlm_result=None,
        fallback_reason="test_dual",
    )
    assert "ETCH-03" in dual_fb["executive_summary"] and "CMP-01" in dual_fb["executive_summary"]
    assert "ETCH-03" in dual_fb["eight_d_draft"]["d3_containment"][0]
    assert "CMP-01" in dual_fb["eight_d_draft"]["d3_containment"][0]

    # 8D Markdown confidence column sanitizes non-finite & bool values
    md_bad_conf = render_8d_markdown(
        {
            "analysis_id": "YMS-CONF",
            "wafer_id": "W-1",
            "lot_id": "L-1",
            "yield_pct": 80.0,
            "report": {
                "defect_pattern": "Edge-Ring",
                "executive_summary": "ok",
                "root_cause_hypotheses": [
                    {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B", "confidence": float("inf"), "evidence_ids": ["STAT-01"]},
                    {"step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "P-2", "confidence": True, "evidence_ids": ["STAT-02"]},
                ],
                "cited_evidence_ids": ["STAT-01", "STAT-02"],
            },
        }
    )
    assert "| -- |" in md_bad_conf
    assert "inf" not in md_bad_conf.lower()

    # 4. E2E stream_yms_analysis exposes wafer_routing + BH-FDR/composite metadata in user_context,
    #    merges hypothesis evidence into cited_evidence_ids, and persists cleanly (Write -> Read-Back)
    db_path = tmp_path / "e2e_routing_ctx.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    captured_user_ctx: list[dict] = []

    class _CtxResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            rep = {
                "defect_pattern": "Edge-Ring",
                "is_composite": False,
                "severity": "high",
                "executive_summary": "已核对 wafer_routing 与 STAT-01，锁定 ETCH-03 CH-B",
                "root_cause_hypotheses": [
                    {
                        "step_id": "ETCH_MAIN",
                        "tool_id": "ETCH-03",
                        "chamber_id": "CH-B",
                        "confidence": 0.95,
                        "rationale": "当前晶圆过站 CH-B 且 BH-FDR 显著",
                        "evidence_ids": ["STAT-01"],
                    }
                ],
                "cited_evidence_ids": ["ONNX-01"],  # intentionally omits STAT-01 to verify auto-merge
                "eight_d_draft": base_d8,
            }
            return {
                "choices": [{"message": {"role": "assistant", "content": json.dumps(rep, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
            }

    class _CtxClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            user_msg = json["messages"][1]["content"]
            payload_json = user_msg.split("\n", 1)[1]
            captured_user_ctx.append(json_loads_safe(payload_json))
            return _CtxResp()

    def json_loads_safe(s: str) -> dict:
        return json.loads(s)

    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=2,
    )
    monkeypatch.setattr(httpx, "AsyncClient", _CtxClient)

    async def _run_ctx_stream() -> list[dict]:
        evts = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=np.asarray(rec["wafer_map"], dtype=np.uint8),
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            evts.append(ev)
        return evts

    evts = asyncio.run(_run_ctx_stream())
    assert captured_user_ctx
    uctx = captured_user_ctx[0]
    assert isinstance(uctx.get("wafer_routing"), list) and len(uctx["wafer_routing"]) > 0
    assert any(r["tool_id"] == "ETCH-03" and r["chamber_id"] == "CH-B" for r in uctx["wafer_routing"])
    assert uctx["commonality_summary"]["fdr_method"] == "benjamini_hochberg"
    assert uctx["commonality_summary"]["tested_chambers"] > 0
    assert "composite_unmasked" in uctx["commonality_summary"]

    done_data = next(e["data"] for e in evts if e["event"] == "done")
    aid = done_data["analysis_id"]
    assert done_data["report"]["cited_evidence_ids"] == ["ONNX-01", "STAT-01"]

    # Write -> Read-Back via API JSON & 8D Markdown
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    read_json = client.get(f"/api/yms/analyses/{aid}").json()
    assert read_json["report"]["cited_evidence_ids"] == ["ONNX-01", "STAT-01"]
    read_md = client.get(f"/api/yms/analyses/{aid}/report.md")
    assert read_md.status_code == 200
    assert "`ONNX-01`, `STAT-01`" in read_md.text


def test_p1_19_custom_upload_empty_valid_entities_guard_and_vlm_fallback_secondary_sanitization(
    tmp_path,
    monkeypatch,
) -> None:
    from app.vision.onnx_infer import VisionPrediction, WaferOnnxClassifier
    from app.vision import vlm_reviewer

    # 1. _text_feature_fallback never leaks secondary_label="none", normalizes variants, and guards non-finite scores
    def _make_pred(top1: str, top2: str, comp_score) -> VisionPrediction:
        return VisionPrediction(
            top1_label=top1,
            top1_prob=0.66,
            top2_label=top2,
            top2_prob=0.22,
            margin=0.44,
            probabilities={top1: 0.66, top2: 0.22},
            needs_vlm_review=True,
            vlm_trigger_reasons=["composite_suspected"],
            inference_ms=1.1,
            feature_summary={
                "radial_ring_fail_rates": [0.02, 0.04, 0.1, 0.2, 0.68],
                "edge_coverage_ratio": 0.72,
                "scratch_line_peak": 0.35,
                "composite_score": comp_score,
                "yield_pct": 81.2,
            },
            feature_vector=[0.0] * 28,
        )

    fb_none_sec = vlm_reviewer._text_feature_fallback(_make_pred("Edge-Ring", "none", 0.72), reason="vlm_not_configured")
    assert fb_none_sec["final_label"] == "Edge-Ring"
    assert fb_none_sec["is_composite"] is True
    assert fb_none_sec["secondary_label"] is None

    fb_none_primary = vlm_reviewer._text_feature_fallback(_make_pred("none", "Edge-Ring", 0.68), reason="vlm_not_configured")
    assert fb_none_primary["final_label"] == "none"
    assert fb_none_primary["is_composite"] is False
    assert fb_none_primary["secondary_label"] is None

    fb_same_sec = vlm_reviewer._text_feature_fallback(_make_pred("Edge-Ring", "Edge-Ring", 0.65), reason="vlm_not_configured")
    assert fb_same_sec["secondary_label"] is None

    fb_norm = vlm_reviewer._text_feature_fallback(_make_pred("edge ring", "scratch", 0.65), reason="vlm_not_configured")
    assert fb_norm["final_label"] == "Edge-Ring"
    assert fb_norm["secondary_label"] == "Scratch"
    assert fb_norm["is_composite"] is True

    for weird_score in (float("nan"), float("inf"), True, "0.9"):
        fb_weird = vlm_reviewer._text_feature_fallback(_make_pred("Edge-Ring", "Scratch", weird_score), reason="test")
        assert fb_weird["is_composite"] is False
        assert fb_weird["secondary_label"] is None

    # 2. E2E CUSTOM_UPLOAD stream: blocks hallucinated tool/chamber when valid_entities==set(),
    #    guides reflection retry to root_cause_hypotheses=[], never appends '+none', and persists cleanly
    db_path = tmp_path / "p1_19_custom_upload.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")

    pred_none_sec = _make_pred("Edge-Ring", "none", 0.72)
    monkeypatch.setattr(WaferOnnxClassifier, "predict", lambda _self, _wm, settings=None: pred_none_sec)

    call_n = 0
    captured_msgs: list[list[dict]] = []

    class _CustomResp:
        def __init__(self, obj: dict) -> None:
            self._obj = obj

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": {"role": "assistant", "content": json.dumps(self._obj, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 30, "total_tokens": 70},
            }

    class _CustomClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            nonlocal call_n
            call_n += 1
            captured_msgs.append(list(json["messages"]))
            base_d8 = {
                "d2_problem": "独立 CSV 晶圆呈现 Edge-Ring 失效",
                "d3_containment": ["隔离当前上传晶圆待工程复核"],
                "d4_root_cause": "缺少 MES 过站数据，仅据空间特征建议排查刻蚀边缘工艺",
                "d5_corrective_actions": ["核对对应批次过站机台与聚焦环状态"],
                "d6_verification": ["补充 MES 过站信息后复跑共性归因"],
            }
            if call_n == 1:
                # Attempt 1 hallucinates ETCH-99 / CH-Z despite CUSTOM_UPLOAD having no routing/commonality
                return _CustomResp(
                    {
                        "defect_pattern": "Edge-Ring",
                        "is_composite": True,
                        "severity": "critical",
                        "executive_summary": "虚构归因至 ETCH-99 CH-Z",
                        "root_cause_hypotheses": [
                            {
                                "step_id": "ETCH_MAIN",
                                "tool_id": "ETCH-99",
                                "chamber_id": "CH-Z",
                                "confidence": 0.9,
                                "rationale": "hallucinated tool on standalone CSV",
                                "evidence_ids": ["ONNX-01"],
                            }
                        ],
                        "cited_evidence_ids": ["ONNX-01", "VLM-01"],
                        "eight_d_draft": base_d8,
                    }
                )
            # Attempt 2 obeys reflection retry guidance with root_cause_hypotheses=[]
            return _CustomResp(
                {
                    "defect_pattern": "Edge-Ring",
                    "is_composite": True,
                    "severity": "critical",
                    "executive_summary": "独立 CSV 上传无 MES 过站实体，仅基于 ONNX-01 与 VLM-01 给出边缘环排查建议。",
                    "root_cause_hypotheses": [],
                    "cited_evidence_ids": ["ONNX-01", "VLM-01"],
                    "eight_d_draft": base_d8,
                }
            )

    monkeypatch.setattr(httpx, "AsyncClient", _CustomClient)
    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=2,
    )

    wafer = np.ones((16, 16), dtype=np.uint8)
    wafer[0, :] = 2

    async def _run_custom() -> list[dict]:
        evts = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=wafer,
            wafer_id="CUSTOM-CSV-19",
            lot_id="CUSTOM_UPLOAD",
            force_deep=True,
            include_wafer_snapshot=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            evts.append(ev)
        return evts

    evts = asyncio.run(_run_custom())
    vlm_ev = next(e["data"] for e in evts if e["event"] == "vlm_review")
    assert vlm_ev["route"] == "text_fallback"
    assert vlm_ev["secondary_label"] is None

    verify_evts = [e["data"] for e in evts if e["event"] == "verify"]
    assert len(verify_evts) == 2
    assert verify_evts[0]["passed"] is False
    assert any("ETCH-99" in err for err in verify_evts[0]["errors"])
    assert verify_evts[1]["passed"] is True

    # Retry prompt explicitly guides LLM to set root_cause_hypotheses to []
    retry_user_prompt = captured_msgs[1][-1]["content"]
    assert "root_cause_hypotheses" in retry_user_prompt and "[]" in retry_user_prompt

    done_ev = next(e["data"] for e in evts if e["event"] == "done")
    assert done_ev["report"]["defect_pattern"] == "Edge-Ring"
    assert "+none" not in done_ev["report"]["defect_pattern"].lower()
    assert done_ev["report"]["root_cause_hypotheses"] == []
    assert done_ev["report"]["generation_mode"] == "deepseek_verified:deepseek-chat"

    # Write -> Read-Back via API
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    client = TestClient(app)
    persisted = client.get(f"/api/yms/analyses/{done_ev['analysis_id']}").json()
    assert persisted["final_pattern"] == "Edge-Ring"
    assert persisted["report"]["root_cause_hypotheses"] == []


def test_round56_perspective_d_rag_aliases_routing_fallback_proactive_pitfalls_and_followup_turns(
    tmp_path,
    monkeypatch,
) -> None:
    from app.agent.knowledge import search_rejected_pitfalls
    from app.agent.verifier import build_deterministic_fallback_report

    # 1. RAG defect_type normalization: space/underscore variants, Chinese aliases, composite labels,
    #    'none' sentinel handling, and strict Edge-Loc vs Loc isolation
    for variant_dt, expected_id in [
        ("Edge Ring", "KB-01"),
        ("edge_ring", "KB-01"),
        ("边缘环", "KB-01"),
        ("Edge Loc", "KB-05"),
        ("near_full", "KB-08"),
        ("划痕", "KB-03"),
    ]:
        hits = search_knowledge_and_cases(query="", defect_type=variant_dt, sqlite_store=None, top_k=3)
        assert hits, f"Expected non-empty recall for defect_type={variant_dt!r}"
        assert hits[0]["evidence_id"] == expected_id

    # Composite mixed Chinese + English underscore variant boosts both KB-01 & KB-03
    comp_hits = search_knowledge_and_cases(query="", defect_type="Edge_Ring+划痕", sqlite_store=None, top_k=3)
    assert {d["evidence_id"] for d in comp_hits[:2]} == {"KB-01", "KB-03"}

    # Sentinel defect_type="none" / "正常" must NOT force defect_mismatch on lexical query
    none_sentinel_hits = search_knowledge_and_cases(
        query="聚焦环磨损 接触电阻",
        defect_type="none",
        sqlite_store=None,
        top_k=3,
    )
    assert none_sentinel_hits and none_sentinel_hits[0]["evidence_id"] == "KB-01"
    assert search_knowledge_and_cases(query="", defect_type="none", sqlite_store=None, top_k=3) == []

    # Space-variant "Edge Loc" in query without defect_type must match KB-05 and NOT boost KB-06 (Loc)
    edge_loc_space = search_knowledge_and_cases(query="Edge Loc", defect_type="", sqlite_store=None, top_k=4)
    assert edge_loc_space and edge_loc_space[0]["evidence_id"] == "KB-05"
    assert all(d["evidence_id"] != "KB-06" for d in edge_loc_space)

    # API contract on /api/yms/knowledge/search with Chinese alias & space variant
    client = TestClient(app)
    api_zh = client.get("/api/yms/knowledge/search", params={"q": "接触电阻", "defect_type": "边缘环", "top_k": 3})
    assert api_zh.status_code == 200
    assert api_zh.json()["results"][0]["evidence_id"] == "KB-01"
    assert api_zh.json()["results"][0]["title"] and api_zh.json()["results"][0]["mechanism"]

    api_sp = client.get("/api/yms/knowledge/search", params={"q": "", "defect_type": "Edge Ring", "top_k": 3})
    assert api_sp.status_code == 200
    assert api_sp.json()["results"][0]["evidence_id"] == "KB-01"

    # 2. Verifier strictness: blank 8D fields / empty action list / blank hypothesis rationale rejected
    valid_entities = {("ETCH_MAIN", "ETCH-03", "CH-B")}
    valid_eids = {"ONNX-01", "STAT-01"}
    blank_8d_report = {
        "defect_pattern": "Edge-Ring",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "ETCH-03 CH-B 异常",
        "root_cause_hypotheses": [
            {
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "confidence": 0.9,
                "rationale": "   ",
                "evidence_ids": ["STAT-01"],
            }
        ],
        "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        "eight_d_draft": {
            "d2_problem": "   ",
            "d3_containment": ["  "],
            "d4_root_cause": "",
            "d5_corrective_actions": [],
            "d6_verification": ["控片验证"],
        },
    }
    parsed_blank, errs_blank = verify_report(blank_8d_report, valid_eids, valid_entities=valid_entities)
    assert parsed_blank is None
    assert any("d2_problem" in e for e in errs_blank)
    assert any("d4_root_cause" in e for e in errs_blank)
    assert any("d3_containment" in e for e in errs_blank)
    assert any("d5_corrective_actions" in e for e in errs_blank)
    assert any("rationale" in e for e in errs_blank)

    # 3. Routing-aware deterministic fallback on dual-chamber composite lot
    dual_commonality = {
        "composite_unmasked": True,
        "suspects": [
            {
                "evidence_id": "STAT-01",
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "p_value": 0.0002,
                "p_value_fdr": 0.001,
                "odds_ratio": 18.0,
                "abnormal_coverage": 0.55,
                "yield_delta_pct": -14.0,
                "is_significant": True,
            },
            {
                "evidence_id": "STAT-02",
                "step_id": "CMP_POLISH",
                "tool_id": "CMP-01",
                "chamber_id": "PLATEN-2",
                "p_value": 0.0009,
                "p_value_fdr": 0.004,
                "odds_ratio": 15.0,
                "abnormal_coverage": 0.50,
                "yield_delta_pct": -11.5,
                "is_significant": True,
            },
        ],
    }
    # Wafer visited ONLY CMP-01/PLATEN-2 (and healthy ETCH-02/CH-A) -> must NOT blame unvisited ETCH-03/CH-B
    fb_cmp_only = build_deterministic_fallback_report(
        wafer_id="W-CMP-ONLY",
        lot_id="LOT-COMP",
        final_pattern="Scratch",
        is_composite=False,
        yield_pct=83.0,
        commonality=dual_commonality,
        kb_docs=[],
        vlm_result=None,
        fallback_reason="no_key",
        wafer_routing=[
            {"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-A"},
            {"step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "PLATEN-2"},
        ],
    )
    assert len(fb_cmp_only["root_cause_hypotheses"]) == 1
    assert fb_cmp_only["root_cause_hypotheses"][0]["tool_id"] == "CMP-01"
    assert fb_cmp_only["root_cause_hypotheses"][0]["chamber_id"] == "PLATEN-2"
    assert "ETCH-03" not in fb_cmp_only["executive_summary"]

    # Wafer visited NEITHER significant chamber -> root_cause_hypotheses=[] with explicit explanation
    fb_unvisited = build_deterministic_fallback_report(
        wafer_id="W-CLEAN-ROUTE",
        lot_id="LOT-COMP",
        final_pattern="Random",
        is_composite=False,
        yield_pct=88.0,
        commonality=dual_commonality,
        kb_docs=[],
        vlm_result=None,
        fallback_reason="no_key",
        wafer_routing=[
            {"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-A"},
            {"step_id": "CMP_POLISH", "tool_id": "CMP-02", "chamber_id": "PLATEN-1"},
        ],
    )
    assert fb_unvisited["root_cause_hypotheses"] == []
    assert "未经过批次显著嫌疑腔室" in fb_unvisited["executive_summary"]
    assert "ONNX-01" in fb_unvisited["cited_evidence_ids"]

    # 4. Write -> Read-Back E2E: Reject a bad analysis -> proactive PITFALL-* injection into stream_yms_analysis
    #    user_context (without calling search_yms_knowledge) + wafer_visited annotation + follow-up history normalization
    db_path = tmp_path / "round56_e2e.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None

    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=2,
    )
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)

    # Seed and reject a bad analysis via HTTP review API (using variant spacing 'Edge Ring')
    sdb.save_analysis(
        analysis_id="YMS-REJ-56",
        wafer_id="LOT-202612-01-W02",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge Ring",
        yield_pct=81.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge Ring",
            "executive_summary": "误将 Edge Ring 归因于 CVD-01 CH-A",
            "root_cause_hypotheses": [
                {"step_id": "CVD_OXIDE", "tool_id": "CVD-01", "chamber_id": "CH-A", "confidence": 0.85}
            ],
        },
        trace=[],
        usage={},
    )
    rev_resp = client.post(
        "/api/yms/analyses/YMS-REJ-56/review",
        json={"decision": "rejected", "rejection_reason": "共性归因偏差", "reviewer_note": "勿误判 CVD-01，应查 ETCH-03 CH-B"},
    )
    assert rev_resp.status_code == 200
    assert search_rejected_pitfalls(query="", defect_type="边缘环", sqlite_store=sdb, top_k=2)[0]["evidence_id"] == "PITFALL-REJ-56"

    captured_stream_ctx: list[dict] = []
    captured_followup_msgs: list[list[dict]] = []

    class _E2EResp:
        def __init__(self, content: str) -> None:
            self._content = content

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": {"role": "assistant", "content": self._content}}],
                "usage": {"prompt_tokens": 35, "completion_tokens": 25, "total_tokens": 60},
            }

    class _E2EClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            msgs = json["messages"]
            if "已完成归因上下文" in msgs[0]["content"]:
                captured_followup_msgs.append(list(msgs))
                return _E2EResp("已参考 PITFALL-REJ-56 避开 CVD-01 误判，确认根因为 ETCH-03 CH-B（STAT-01）。")
            payload_str = msgs[1]["content"].split("\n", 1)[1]
            captured_stream_ctx.append(json_loads_56(payload_str))
            rep = {
                "defect_pattern": "Edge-Ring",
                "is_composite": False,
                "severity": "high",
                "executive_summary": "避开 PITFALL-REJ-56 历史误判，结合过站与 STAT-01 确认 ETCH-03 CH-B。",
                "root_cause_hypotheses": [
                    {
                        "step_id": "ETCH_MAIN",
                        "tool_id": "ETCH-03",
                        "chamber_id": "CH-B",
                        "confidence": 0.95,
                        "rationale": "STAT-01 显著且 wafer_visited=true",
                        "evidence_ids": ["STAT-01"],
                    }
                ],
                "cited_evidence_ids": ["ONNX-01", "STAT-01", "PITFALL-REJ-56"],
                "eight_d_draft": {
                    "d2_problem": "Edge-Ring 良率异常",
                    "d3_containment": ["临时 Hold ETCH-03 CH-B"],
                    "d4_root_cause": "CH-B 聚焦环磨损",
                    "d5_corrective_actions": ["更换 CH-B 聚焦环"],
                    "d6_verification": ["控片良率 >= 96%"],
                },
            }
            return _E2EResp(json_dumps_56(rep))

    def json_loads_56(s: str) -> dict:
        return json.loads(s)

    def json_dumps_56(obj: dict) -> str:
        return json.dumps(obj, ensure_ascii=False)

    monkeypatch.setattr(httpx, "AsyncClient", _E2EClient)
    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _E2EClient)

    async def _run_e2e() -> list[dict]:
        out = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=np.asarray(rec["wafer_map"], dtype=np.uint8),
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            out.append(ev)
        return out

    evts = asyncio.run(_run_e2e())
    assert captured_stream_ctx
    uctx = captured_stream_ctx[0]
    assert any(p["evidence_id"] == "PITFALL-REJ-56" for p in uctx["rejected_pitfalls"])
    assert uctx["commonality_top_suspects"][0]["wafer_visited"] is True
    assert uctx["matched_fdc_bridges"][0]["wafer_visited"] is True

    done_data = next(e["data"] for e in evts if e["event"] == "done")
    new_aid = done_data["analysis_id"]
    assert "PITFALL-REJ-56" in done_data["report"]["cited_evidence_ids"]
    assert done_data["report"]["generation_mode"] == "deepseek_verified:deepseek-chat"

    # Read-back via GET /api/yms/analyses/{id} confirms persisted pitfall_guard trace
    persisted = client.get(f"/api/yms/analyses/{new_aid}").json()
    assert any(t.get("node") == "pitfall_guard" for t in persisted["trace"])

    # Follow-up with orphan leading assistant turn + consecutive user turns + trailing user turn
    fu_resp = client.post(
        f"/api/yms/analyses/{new_aid}/followup",
        json={
            "question": "这次分析是否避开了历史误判？",
            "history": [
                {"role": "assistant", "content": "孤立开场助手回复应被丢弃"},
                {"role": "user", "content": "先确认机台"},
                {"role": "user", "content": "是 ETCH-03 吗"},
                {"role": "assistant", "content": "是的，ETCH-03 CH-B"},
                {"role": "user", "content": "那历史驳回案例呢？"},
            ],
        },
    )
    assert fu_resp.status_code == 200
    assert fu_resp.json()["fallback"] is False
    assert captured_followup_msgs
    sent_fu = captured_followup_msgs[0]
    assert [m["role"] for m in sent_fu] == ["system", "user", "assistant", "user"]
    assert "PITFALL-REJ-56" in sent_fu[0]["content"]
    assert "先确认机台\n是 ETCH-03 吗" == sent_fu[1]["content"]
    assert "那历史驳回案例呢？\n这次分析是否避开了历史误判？" == sent_fu[3]["content"]


def test_round61_p1_22_entity_grounding_scope_and_fallback_kb_trace_followup(
    tmp_path,
    monkeypatch,
) -> None:
    from app.agent.verifier import build_deterministic_fallback_report

    # 1. Unit scoping rules for collect_valid_entities:
    #    (a) Standalone CUSTOM_UPLOAD must return set() even when SQL/HIST/FDC tools returned cross-lot entities
    cross_lot_catalog = {
        "SQL-01": {
            "ok": True,
            "evidence_id": "SQL-01",
            "rows": [
                {"lot_id": "LOT-202612-01", "step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"},
                {"lot_id": "LOT-202612-02", "step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "PLATEN-2"},
            ],
        },
        "HIST-01": {
            "ok": True,
            "evidence_id": "HIST-01",
            "step_id": "ETCH_MAIN",
            "tool_id": "ETCH-03",
            "recent_records": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-A"},
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"},
            ],
        },
        "FDC-01": {
            "ok": True,
            "connected": True,
            "evidence_id": "FDC-01",
            "step_id": "ETCH_MAIN",
            "tool_id": "ETCH-03",
            "chamber_id": "CH-B",
        },
    }
    assert (
        collect_valid_entities(
            commonality={"lot_id": "CUSTOM_UPLOAD", "suspects": []},
            evidence_catalog=cross_lot_catalog,
            routing=[],
            lot_id="CUSTOM_UPLOAD",
        )
        == set()
    )
    assert (
        collect_valid_entities(
            commonality={"lot_id": "CUSTOM_UPLOAD", "suspects": []},
            evidence_catalog=cross_lot_catalog,
            routing=[],
        )
        == set()
    )
    # Empty-suspects commonality without routing must also refuse cross-lot SQL leakage
    assert (
        collect_valid_entities(
            commonality={"lot_id": "LOT-UNKNOWN", "suspects": [], "duckdb_unavailable": True},
            evidence_catalog=cross_lot_catalog,
            routing=[],
            lot_id="LOT-UNKNOWN",
        )
        == set()
    )

    #    (b) Regular wafer with MES routing: ONLY chambers visited by this wafer are valid targets
    wafer_only_cmp_routing = [
        {"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-A"},
        {"step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "PLATEN-2"},
    ]
    lot_commonality = {
        "lot_id": "LOT-COMP",
        "suspects": [
            {"evidence_id": "STAT-01", "step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"},
            {"evidence_id": "STAT-02", "step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "PLATEN-2"},
        ],
    }
    scoped_regular = collect_valid_entities(
        commonality=lot_commonality,
        evidence_catalog=cross_lot_catalog,
        routing=wafer_only_cmp_routing,
        lot_id="LOT-COMP",
    )
    assert scoped_regular == {
        ("ETCH_MAIN", "ETCH-02", "CH-A"),
        ("CMP_POLISH", "CMP-01", "PLATEN-2"),
    }
    assert ("ETCH_MAIN", "ETCH-03", "CH-B") not in scoped_regular
    assert ("ETCH_MAIN", "ETCH-03", "CH-A") not in scoped_regular

    #    (c) Lot-scoped CSV without per-wafer routing allows same-lot suspects/rows and filters other lot_id rows
    lot_scoped_no_routing = collect_valid_entities(
        commonality={
            "lot_id": "LOT-202612-01",
            "suspects": [{"evidence_id": "STAT-01", "step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
        },
        evidence_catalog={
            "SQL-01": cross_lot_catalog["SQL-01"],
        },
        routing=[],
        lot_id="LOT-202612-01",
    )
    assert ("ETCH_MAIN", "ETCH-03", "CH-B") in lot_scoped_no_routing
    assert ("CMP_POLISH", "CMP-01", "PLATEN-2") not in lot_scoped_no_routing

    # 2. E2E standalone CUSTOM_UPLOAD: even after LLM calls run_readonly_sql returning real fab chambers,
    #    verifier MUST block cross-lot attribution and guide retry to root_cause_hypotheses=[]
    db_path = tmp_path / "round61_p1_22.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")

    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=3,
    )

    custom_step = 0
    custom_retry_prompts: list[str] = []

    class _StepResp:
        def __init__(self, msg: dict) -> None:
            self._msg = msg

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": self._msg}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 25, "total_tokens": 55},
            }

    class _CustomSqlClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            nonlocal custom_step
            custom_step += 1
            base_d8 = {
                "d2_problem": "独立 CSV 晶圆呈现 Edge-Ring 失效",
                "d3_containment": ["隔离当前上传晶圆待工程复核"],
                "d4_root_cause": "独立上传缺少 MES 过站路由，仅提供工艺方向建议",
                "d5_corrective_actions": ["核对实际过站刻蚀机台聚焦环状态"],
                "d6_verification": ["补充 MES 过站信息后复跑归因"],
            }
            if custom_step == 1:
                return _StepResp(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc-cross-sql",
                                "type": "function",
                                "function": {
                                    "name": "run_readonly_sql",
                                    "arguments": json_dumps_61(
                                        {
                                            "sql": "SELECT step_id, tool_id, chamber_id FROM v_lot_routing WHERE tool_id = 'ETCH-03' LIMIT 3",
                                            "purpose": "参考历史刻蚀腔室",
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                )
            if custom_step == 2:
                # Improperly attributes standalone upload to cross-lot ETCH-03/CH-B from SQL-01
                return _StepResp(
                    {
                        "role": "assistant",
                        "content": json_dumps_61(
                            {
                                "defect_pattern": "Edge-Ring",
                                "is_composite": False,
                                "severity": "high",
                                "executive_summary": "误用跨批次 SQL-01 归因至 ETCH-03 CH-B",
                                "root_cause_hypotheses": [
                                    {
                                        "step_id": "ETCH_MAIN",
                                        "tool_id": "ETCH-03",
                                        "chamber_id": "CH-B",
                                        "confidence": 0.88,
                                        "rationale": "SQL-01 returned ETCH-03 CH-B from another lot",
                                        "evidence_ids": ["SQL-01"],
                                    }
                                ],
                                "cited_evidence_ids": ["ONNX-01", "SQL-01"],
                                "eight_d_draft": base_d8,
                            }
                        ),
                    }
                )
            custom_retry_prompts.append(str(json["messages"][-1]["content"]))
            return _StepResp(
                {
                    "role": "assistant",
                    "content": json_dumps_61(
                        {
                            "defect_pattern": "Edge-Ring",
                            "is_composite": False,
                            "severity": "high",
                            "executive_summary": "独立 CSV 上传无 MES 过站，禁止跨批次归因。",
                            "root_cause_hypotheses": [],
                            "cited_evidence_ids": ["ONNX-01", "SQL-01"],
                            "eight_d_draft": base_d8,
                        }
                    ),
                }
            )

    def json_dumps_61(obj: dict) -> str:
        return json.dumps(obj, ensure_ascii=False)

    monkeypatch.setattr(httpx, "AsyncClient", _CustomSqlClient)
    custom_wafer = np.ones((16, 16), dtype=np.uint8)
    custom_wafer[0, :] = 2
    custom_wafer[-1, :] = 2

    async def _collect_stream(**kwargs) -> list[dict]:
        out = []
        async for ev in graph_mod.stream_yms_analysis(**kwargs):
            out.append(ev)
        return out

    custom_evts = asyncio.run(
        _collect_stream(
            wafer_map=custom_wafer,
            wafer_id="CUSTOM-P1-22",
            lot_id="CUSTOM_UPLOAD",
            force_deep=True,
            include_wafer_snapshot=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        )
    )
    custom_verifies = [e["data"] for e in custom_evts if e["event"] == "verify"]
    assert len(custom_verifies) == 2
    assert custom_verifies[0]["passed"] is False
    assert any("ETCH-03" in err and "root_cause_hypotheses" in err for err in custom_verifies[0]["errors"])
    assert custom_verifies[1]["passed"] is True
    assert custom_retry_prompts and "[]" in custom_retry_prompts[0]
    custom_done = next(e["data"] for e in custom_evts if e["event"] == "done")
    assert custom_done["report"]["root_cause_hypotheses"] == []
    # Verified LLM path must NOT emit fallback_knowledge node
    custom_persisted = sdb.get_analysis(custom_done["analysis_id"])
    assert custom_persisted is not None
    assert not any(t.get("node") == "fallback_knowledge" for t in custom_persisted["trace"])

    # 3. E2E regular wafer: inspect_commonality_detail returns unvisited CH-A alongside visited CH-B;
    #    verifier MUST block attributing to unvisited CH-A and accept visited CH-B on retry
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    w01_routing = ddb.get_wafer_routing(rec["wafer_id"])
    w01_visited = {(r["step_id"], r["tool_id"], r["chamber_id"]) for r in w01_routing}
    assert ("ETCH_MAIN", "ETCH-03", "CH-B") in w01_visited
    assert ("ETCH_MAIN", "ETCH-03", "CH-A") not in w01_visited

    reg_step = 0
    reg_retry_prompts: list[str] = []

    class _UnvisitedChamberClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            nonlocal reg_step
            reg_step += 1
            base_d8 = {
                "d2_problem": "LOT-202612-01-W01 Edge-Ring 异常",
                "d3_containment": ["暂停 ETCH-03 CH-B 派工"],
                "d4_root_cause": "ETCH-03 CH-B 聚焦环磨损",
                "d5_corrective_actions": ["更换 CH-B 聚焦环"],
                "d6_verification": ["连续 2 批控片良率 >= 96%"],
            }
            if reg_step == 1:
                return _StepResp(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc-hist",
                                "type": "function",
                                "function": {
                                    "name": "inspect_commonality_detail",
                                    "arguments": json_dumps_61({"step_id": "ETCH_MAIN", "tool_id": "ETCH-03"}),
                                },
                            }
                        ],
                    }
                )
            if reg_step == 2:
                # Wrongly attributes W01 to unvisited ETCH-03/CH-A surfaced by HIST-01
                return _StepResp(
                    {
                        "role": "assistant",
                        "content": json_dumps_61(
                            {
                                "defect_pattern": "Edge-Ring",
                                "is_composite": False,
                                "severity": "high",
                                "executive_summary": "误归因至未过站腔室 ETCH-03 CH-A",
                                "root_cause_hypotheses": [
                                    {
                                        "step_id": "ETCH_MAIN",
                                        "tool_id": "ETCH-03",
                                        "chamber_id": "CH-A",
                                        "confidence": 0.9,
                                        "rationale": "HIST-01 showed CH-A record",
                                        "evidence_ids": ["HIST-01"],
                                    }
                                ],
                                "cited_evidence_ids": ["ONNX-01", "HIST-01"],
                                "eight_d_draft": base_d8,
                            }
                        ),
                    }
                )
            reg_retry_prompts.append(str(json["messages"][-1]["content"]))
            return _StepResp(
                {
                    "role": "assistant",
                    "content": json_dumps_61(
                        {
                            "defect_pattern": "Edge-Ring",
                            "is_composite": False,
                            "severity": "high",
                            "executive_summary": "已按实际过站路由修正归因至 ETCH-03 CH-B",
                            "root_cause_hypotheses": [
                                {
                                    "step_id": "ETCH_MAIN",
                                    "tool_id": "ETCH-03",
                                    "chamber_id": "CH-B",
                                    "confidence": 0.95,
                                    "rationale": "STAT-01 显著且 W01 实访 CH-B",
                                    "evidence_ids": ["STAT-01", "HIST-01"],
                                }
                            ],
                            "cited_evidence_ids": ["ONNX-01", "STAT-01", "HIST-01"],
                            "eight_d_draft": base_d8,
                        }
                    ),
                }
            )

    monkeypatch.setattr(httpx, "AsyncClient", _UnvisitedChamberClient)
    reg_evts = asyncio.run(
        _collect_stream(
            wafer_map=np.asarray(rec["wafer_map"], dtype=np.uint8),
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        )
    )
    reg_verifies = [e["data"] for e in reg_evts if e["event"] == "verify"]
    assert len(reg_verifies) == 2
    assert reg_verifies[0]["passed"] is False
    assert any("ETCH-03" in err and "CH-A" in err for err in reg_verifies[0]["errors"])
    assert reg_verifies[1]["passed"] is True
    assert reg_retry_prompts
    entity_section = reg_retry_prompts[0].split("已验证的实体列表", 1)[1]
    assert "('ETCH_MAIN', 'ETCH-03', 'CH-B')" in entity_section
    assert "('ETCH_MAIN', 'ETCH-03', 'CH-A')" not in entity_section
    reg_done = next(e["data"] for e in reg_evts if e["event"] == "done")
    assert reg_done["report"]["root_cause_hypotheses"][0]["chamber_id"] == "CH-B"

    # 4. Write -> Read-Back -> Follow-up reuse for deterministic fallback KB/CASE trace persistence
    #    First confirm a verified Edge-Ring case so deterministic fallback cites both KB-01 and CASE-*
    sdb.save_analysis(
        analysis_id="YMS-SEED-CASE-61",
        wafer_id="LOT-202612-01-W03",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=78.4,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "Edge-Ring 历史确认案例：ETCH-03 CH-B Focus Ring 边缘损耗",
            "root_cause_hypotheses": [
                {
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "confidence": 0.96,
                    "rationale": "RF hours > 360h",
                    "evidence_ids": ["STAT-01"],
                }
            ],
            "eight_d_draft": {
                "d5_corrective_actions": ["立即更换 ETCH-03 CH-B Focus Ring 并执行 2 片控片验证"],
            },
            "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        },
        trace=[],
        usage={},
    )
    confirm_res = sdb.submit_review("YMS-SEED-CASE-61", decision="confirmed")
    seeded_case_id = str(confirm_res["case_id"] or "")
    assert seeded_case_id.startswith("CASE-")

    cfg_offline = SimpleNamespace(**{**cfg.__dict__, "deepseek_api_key": ""})
    fb_evts = asyncio.run(
        _collect_stream(
            wafer_map=np.asarray(rec["wafer_map"], dtype=np.uint8),
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg_offline,
            duckdb_store=ddb,
            sqlite_store=sdb,
        )
    )
    fb_done = next(e["data"] for e in fb_evts if e["event"] == "done")
    fb_aid = fb_done["analysis_id"]
    fb_cited = fb_done["report"]["cited_evidence_ids"]
    assert fb_done["report"]["generation_mode"] == "deterministic_fallback:no_deepseek_api_key"
    assert "KB-01" in fb_cited
    assert seeded_case_id in fb_cited
    assert "KB-01" in fb_done["evidence_catalog"]
    assert seeded_case_id in fb_done["evidence_catalog"]

    # Read-Back via API confirms fallback_knowledge trace persisted cleanly
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    client = TestClient(app)
    fb_persisted = client.get(f"/api/yms/analyses/{fb_aid}").json()
    fb_kb_node = next((t for t in fb_persisted["trace"] if t.get("node") == "fallback_knowledge"), None)
    assert fb_kb_node is not None
    fb_trace_docs = fb_kb_node["data"]["documents"]
    fb_trace_eids = {d["evidence_id"] for d in fb_trace_docs}
    assert {"KB-01", seeded_case_id} <= fb_trace_eids
    case_trace_doc = next(d for d in fb_trace_docs if d["evidence_id"] == seeded_case_id)
    assert case_trace_doc["source"] == "verified_case_memory"
    assert case_trace_doc["root_tool"] == "ETCH-03" and case_trace_doc["root_chamber"] == "CH-B"

    # Follow-up Q&A reuses persisted fallback_knowledge (both KB-01 and CASE-*)
    captured_fu_sys: list[str] = []

    class _FollowupClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            captured_fu_sys.append(str(json["messages"][0]["content"]))
            return _StepResp({"role": "assistant", "content": f"基于 KB-01 与 {seeded_case_id}，建议更换 CH-B 聚焦环。"})

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FollowupClient)
    fu_resp = client.post(
        f"/api/yms/analyses/{fb_aid}/followup",
        json={"question": "降级报告引用的知识库和历史案例具体依据是什么？"},
    )
    assert fu_resp.status_code == 200
    assert fu_resp.json()["fallback"] is False
    assert captured_fu_sys
    fu_ctx_json = captured_fu_sys[0].split("已完成归因上下文：", 1)[1]
    fu_ctx = json.loads(fu_ctx_json)
    fu_fb_docs = fu_ctx["evidence_trace"]["fallback_knowledge"]
    assert {d["evidence_id"] for d in fu_fb_docs} >= {"KB-01", seeded_case_id}
    assert any(d["evidence_id"] == seeded_case_id and d["root_chamber"] == "CH-B" for d in fu_fb_docs)

    # Boundary: _build_followup_context strips rejected_pitfall from fallback_knowledge & build_deterministic_fallback_report dedups actions
    dirty_ctx = json.loads(
        main_mod._build_followup_context(
            {
                "analysis_id": "YMS-DIRTY-FB",
                "wafer_id": "W-1",
                "lot_id": "L-1",
                "report": {"defect_pattern": "Edge-Ring"},
                "trace": [
                    {
                        "node": "fallback_knowledge",
                        "data": {
                            "documents": [
                                {"evidence_id": "PITFALL-X", "source": "rejected_pitfall", "title": "bad", "mechanism": "bad"},
                                {"evidence_id": "KB-01", "source": "yms_process_kb", "title": "ok", "mechanism": "focus ring"},
                            ]
                        },
                    }
                ],
            }
        )
    )
    assert [d["evidence_id"] for d in dirty_ctx["evidence_trace"]["fallback_knowledge"]] == ["KB-01"]

    dedup_fb = build_deterministic_fallback_report(
        wafer_id="W-DEDUP",
        lot_id="L-1",
        final_pattern="Edge-Ring",
        is_composite=False,
        yield_pct=82.0,
        commonality={"suspects": []},
        kb_docs=[
            {"evidence_id": "KB-01", "source": "yms_process_kb", "mechanism": "M1", "recommended_actions": ["更换聚焦环", "跑控片"]},
            {"evidence_id": "CASE-1", "source": "verified_case_memory", "mechanism": "M2", "recommended_actions": ["更换聚焦环", "核查 RF"]},
        ],
        vlm_result=None,
        fallback_reason="test",
    )
    assert dedup_fb["eight_d_draft"]["d5_corrective_actions"] == ["更换聚焦环", "跑控片", "核查 RF"]


def test_round68_perspective_d_rag_cross_chamber_isolation_zh_recall_routing_followup_and_verifier_norm(
    tmp_path,
    monkeypatch,
) -> None:
    from app.agent.knowledge import search_rejected_pitfalls

    # 1. Tokenization hygiene: suppress generic 'ch' and pure-digit suffixes while keeping domain sub-tokens
    toks_eq = _tokenize("ETCH-02 CVD-02 CH-A CH-B LOT-202612-01 Edge-Ring ETCH_MAIN")
    assert {"etch-02", "cvd-02", "ch-a", "ch-b", "edge-ring", "edge", "ring", "etch_main", "etch", "main"} <= toks_eq
    for noise_tok in ("ch", "01", "02", "202612"):
        assert noise_tok not in toks_eq

    # 2. Cross-chamber / cross-tool RAG isolation + Chinese free-text alias recall (CASE-* & PITFALL-*)
    db_path = tmp_path / "round68_rag_and_routing.db"
    sdb = YmsSqliteStore(db_path)

    # Seed confirmed & rejected records across different tools/chambers/patterns
    def _save_case(aid: str, wid: str, pat: str, step: str, tool: str, ch: str, summary: str, decision: str) -> None:
        sdb.save_analysis(
            analysis_id=aid,
            wafer_id=wid,
            lot_id="LOT-R68",
            vision_route="onnx_only",
            final_pattern=pat,
            yield_pct=79.5,
            status="pending_review",
            report={
                "defect_pattern": pat,
                "executive_summary": summary,
                "root_cause_hypotheses": [
                    {
                        "step_id": step,
                        "tool_id": tool,
                        "chamber_id": ch,
                        "confidence": 0.92,
                        "rationale": f"{tool} {ch} evidence",
                        "evidence_ids": ["STAT-01"],
                    }
                ],
                "eight_d_draft": {"d5_corrective_actions": [f"点检 {tool} {ch}"]},
                "cited_evidence_ids": ["ONNX-01", "STAT-01"],
            },
            trace=[],
            usage={},
        )
        if decision == "confirmed":
            sdb.submit_review(aid, decision="confirmed")
        else:
            sdb.submit_review(aid, decision="rejected", rejection_reason="共性归因偏差", reviewer_note=f"勿误判 {tool} {ch}")

    # Unrelated Center records sharing CH-A, CH-B, tool number '02', or tool prefix 'ETCH-'
    _save_case("YMS-R68-CONF-CVD", "W-1", "Center", "CVD_OXIDE", "CVD-02", "CH-A", "CVD-02 CH-A 喷淋头微堵", "confirmed")
    _save_case("YMS-R68-REJ-CVD-A", "W-2", "Center", "CVD_OXIDE", "CVD-02", "CH-A", "误判 CVD-02 CH-A", "rejected")
    _save_case("YMS-R68-REJ-CVD-B", "W-3", "Center", "CVD_OXIDE", "CVD-02", "CH-B", "误判 CVD-02 CH-B", "rejected")
    _save_case("YMS-R68-REJ-ETCH03", "W-4", "Center", "ETCH_MAIN", "ETCH-03", "CH-A", "误判 ETCH-03 CH-A", "rejected")
    # Donut records with English defect_pattern and NO Chinese word "甜甜圈" in summary
    _save_case("YMS-R68-CONF-DONUT", "W-5", "Donut", "LITHO_DUV", "SCAN-04", "STAGE-1", "SCAN-04 中环真空吸附离焦", "confirmed")
    _save_case("YMS-R68-REJ-DONUT", "W-6", "Donut", "LITHO_DUV", "SCAN-04", "STAGE-2", "误判 STAGE-2 离焦", "rejected")

    # Negative: querying Edge-Ring on ETCH-02 CH-A MUST NOT pull any Center pitfall/case from CVD-02 CH-A/CH-B or ETCH-03 CH-A
    isolated_pitfalls = search_rejected_pitfalls(
        query="Edge-Ring ETCH-02 CH-A",
        defect_type="Edge-Ring",
        sqlite_store=sdb,
        top_k=4,
    )
    assert isolated_pitfalls == []

    isolated_kb = search_knowledge_and_cases(
        query="Edge-Ring ETCH-02 CH-A",
        defect_type="Edge-Ring",
        sqlite_store=sdb,
        top_k=4,
        include_pitfalls=True,
    )
    assert isolated_kb and isolated_kb[0]["evidence_id"] == "KB-01"
    assert all(h["source"] != "rejected_pitfall" for h in isolated_kb)
    assert all(h["source"] != "verified_case_memory" for h in isolated_kb)

    # Boundary: same exact tool ETCH-03 + CH-A with different defect_type DOES still recall ETCH-03 pitfall
    same_tool_pitfalls = search_rejected_pitfalls(
        query="Edge-Ring ETCH-03 CH-A",
        defect_type="Edge-Ring",
        sqlite_store=sdb,
        top_k=4,
    )
    assert [p["evidence_id"] for p in same_tool_pitfalls] == ["PITFALL-R68-REJ-ETCH03"]

    # Boundary: bare chamber query with empty defect_type still works
    bare_ch_hits = search_knowledge_and_cases(query="CH-A", defect_type="", sqlite_store=sdb, top_k=6, include_pitfalls=True)
    assert any(h["source"] == "verified_case_memory" and h["root_chamber"] == "CH-A" for h in bare_ch_hits)

    # Happy: Chinese free-text alias "甜甜圈" without defect_type recalls KB-04, English Donut CASE-*, and Donut PITFALL-*
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    client = TestClient(app)
    zh_donut_resp = client.get("/api/yms/knowledge/search", params={"q": "甜甜圈", "top_k": 4})
    assert zh_donut_resp.status_code == 200
    zh_donut_hits = zh_donut_resp.json()["results"]
    assert zh_donut_hits[0]["evidence_id"] == "KB-04"
    assert any(h["source"] == "verified_case_memory" and h["defect_type"] == "Donut" and h["title"] and h["mechanism"] for h in zh_donut_hits)
    assert any(h["evidence_id"] == "PITFALL-R68-REJ-DONUT" for h in zh_donut_hits)

    # Negative/Isolation: Chinese free-text "边缘局部" infers Edge-Loc and does not leak KB-01 (Edge-Ring) or KB-06 (Loc)
    zh_eloc_hits = search_knowledge_and_cases(query="边缘局部", defect_type="", sqlite_store=None, top_k=4)
    assert [d["evidence_id"] for d in zh_eloc_hits] == ["KB-05"]

    # 3. Verifier whitespace normalization & evidence_id deduplication
    padded_report = {
        "defect_pattern": "  Edge-Ring  ",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "  ETCH-03 CH-B 聚焦环磨损  ",
        "root_cause_hypotheses": [
            {
                "step_id": " ETCH_MAIN ",
                "tool_id": " ETCH-03 ",
                "chamber_id": " CH-B ",
                "confidence": 0.94,
                "rationale": "  STAT-01 显著  ",
                "evidence_ids": [" STAT-01 ", "STAT-01", "ONNX-01"],
            }
        ],
        "cited_evidence_ids": [" ONNX-01 ", "ONNX-01"],
        "eight_d_draft": {
            "d2_problem": "  Edge-Ring 良率下降  ",
            "d3_containment": ["  Hold CH-B  "],
            "d4_root_cause": "  聚焦环磨损  ",
            "d5_corrective_actions": ["  更换聚焦环  "],
            "d6_verification": ["  控片 >=96%  "],
        },
    }
    norm_parsed, norm_errs = verify_report(
        padded_report,
        {"ONNX-01", "STAT-01"},
        valid_entities={("ETCH_MAIN", "ETCH-03", "CH-B")},
    )
    assert norm_parsed is not None and norm_errs == []
    assert norm_parsed.defect_pattern == "Edge-Ring"
    assert norm_parsed.root_cause_hypotheses[0].step_id == "ETCH_MAIN"
    assert norm_parsed.root_cause_hypotheses[0].tool_id == "ETCH-03"
    assert norm_parsed.root_cause_hypotheses[0].chamber_id == "CH-B"
    assert norm_parsed.root_cause_hypotheses[0].evidence_ids == ["STAT-01", "ONNX-01"]
    assert norm_parsed.cited_evidence_ids == ["ONNX-01", "STAT-01"]

    # 4. E2E Write -> Read-Back -> Follow-up:
    #    (a) ReAct max_agent_steps appends explicit JSON nudge after tool turn;
    #    (b) wafer_routing persisted in trace & surfaced in followup context with wafer_visited annotation;
    #    (c) NaN/Inf in trace sanitized cleanly by _build_followup_context;
    #    (d) Visited suspects prioritized for FDC bridge hints.
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None

    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=1,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)

    llm_calls_msgs: list[list[dict]] = []
    fu_sys_contents: list[str] = []

    class _R68Resp:
        def __init__(self, msg: dict) -> None:
            self._msg = msg

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": self._msg}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 20, "total_tokens": 45},
            }

    class _R68Client:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            msgs = list(json["messages"])
            if "已完成归因上下文" in str(msgs[0].get("content") or ""):
                fu_sys_contents.append(str(msgs[0]["content"]))
                return _R68Resp({"role": "assistant", "content": "该晶圆实访 ETCH-03 CH-B（wafer_visited=true）。"})
            llm_calls_msgs.append(msgs)
            if len(llm_calls_msgs) == 1:
                return _R68Resp(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc-r68-1",
                                "type": "function",
                                "function": {"name": "find_similar_wafers", "arguments": '{"top_k": 2}'},
                            }
                        ],
                    }
                )
            return _R68Resp({"role": "assistant", "content": json_dumps_r68(padded_report)})

    def json_dumps_r68(obj: dict) -> str:
        return json.dumps(obj, ensure_ascii=False)

    monkeypatch.setattr(httpx, "AsyncClient", _R68Client)
    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _R68Client)

    async def _run_r68() -> list[dict]:
        out = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=np.asarray(rec["wafer_map"], dtype=np.uint8),
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            out.append(ev)
        return out

    r68_evts = asyncio.run(_run_r68())
    assert len(llm_calls_msgs) == 2
    # Final step (allow_tools=False after tool turn) appended explicit user JSON nudge
    assert llm_calls_msgs[1][-1]["role"] == "user"
    assert "JSON" in llm_calls_msgs[1][-1]["content"]

    r68_done = next(e["data"] for e in r68_evts if e["event"] == "done")
    r68_aid = r68_done["analysis_id"]
    assert r68_done["report"]["root_cause_hypotheses"][0]["tool_id"] == "ETCH-03"
    assert r68_done["report"]["root_cause_hypotheses"][0]["chamber_id"] == "CH-B"

    # Read-back via API: persisted trace contains wafer_routing node
    persisted_r68 = client.get(f"/api/yms/analyses/{r68_aid}").json()
    routing_node = next((t for t in persisted_r68["trace"] if t.get("node") == "wafer_routing"), None)
    assert routing_node is not None
    assert any(r["tool_id"] == "ETCH-03" and r["chamber_id"] == "CH-B" for r in routing_node["data"]["routing"])

    # Follow-up Q&A receives wafer_routing & wafer_visited on commonality suspects
    fu_r68 = client.post(f"/api/yms/analyses/{r68_aid}/followup", json={"question": "这片晶圆实际过了哪个刻蚀腔室？"})
    assert fu_r68.status_code == 200
    assert fu_r68.json()["fallback"] is False
    assert fu_sys_contents
    fu_ctx_obj = json.loads(fu_sys_contents[0].split("已完成归因上下文：", 1)[1])
    assert any(r["tool_id"] == "ETCH-03" and r["chamber_id"] == "CH-B" for r in fu_ctx_obj["evidence_trace"]["wafer_routing"])
    etch_suspect = next(
        s for s in fu_ctx_obj["evidence_trace"]["commonality"]["suspects"]
        if s["tool_id"] == "ETCH-03" and s["chamber_id"] == "CH-B"
    )
    assert etch_suspect["wafer_visited"] is True

    # Boundary: _build_followup_context sanitizes NaN/Inf cleanly with strict JSON
    nan_ctx_str = main_mod._build_followup_context(
        {
            "analysis_id": "YMS-NAN-FU",
            "wafer_id": "W-NAN",
            "lot_id": "L-NAN",
            "yield_pct": float("nan"),
            "report": {"defect_pattern": "Edge-Ring", "executive_summary": "test"},
            "trace": [
                {
                    "node": "wafer_routing",
                    "data": {"routing": [{"step_seq": 1, "step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-A"}]},
                },
                {
                    "node": "commonality_engine",
                    "data": {
                        "suspects": [
                            {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B", "odds_ratio": float("inf")},
                            {"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-A", "odds_ratio": 1.2},
                        ]
                    },
                },
            ],
        }
    )
    nan_ctx = json.loads(nan_ctx_str)
    assert nan_ctx["meta"]["yield_pct"] is None
    assert nan_ctx["evidence_trace"]["commonality"]["suspects"][0]["odds_ratio"] is None
    assert nan_ctx["evidence_trace"]["commonality"]["suspects"][0]["wafer_visited"] is False
    assert nan_ctx["evidence_trace"]["commonality"]["suspects"][1]["wafer_visited"] is True


def test_round72_p1_28_un_lotted_entity_leakage_empty_draft_retry_and_custom_upload_case(
    tmp_path,
    monkeypatch,
) -> None:
    from app.agent import bad_case_replay as replay_mod
    from app.analytics.commonality import run_lot_commonality_analysis
    from app.utils import is_custom_upload_lot, normalize_lot_id

    # 1. Unit scoping: missing per-wafer routing must NOT harvest un-lotted SQL/HIST/FDC rows
    assert normalize_lot_id("  custom_upload  ") == "CUSTOM_UPLOAD"
    assert normalize_lot_id("Custom_Upload") == "CUSTOM_UPLOAD"
    assert normalize_lot_id("  ", default="CUSTOM_UPLOAD") == "CUSTOM_UPLOAD"
    assert normalize_lot_id(" LOT-202612-01 ") == "LOT-202612-01"
    assert is_custom_upload_lot("custom_upload") is True
    assert is_custom_upload_lot("LOT-202612-01") is False

    mixed_catalog = {
        "SQL-01": {
            "ok": True,
            "evidence_id": "SQL-01",
            "rows": [
                # Explicitly same-lot row -> allowed
                {"lot_id": "LOT-202612-01", "step_id": "CVD_OXIDE", "tool_id": "CVD-02", "chamber_id": "CH-A"},
                # Explicitly other-lot row -> blocked
                {"lot_id": "LOT-202612-02", "step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "PLATEN-2"},
                # Un-lotted SQL row (e.g. SELECT step_id, tool_id, chamber_id FROM v_tool_history) -> blocked
                {"step_id": "LITHO_DUV", "tool_id": "SCAN-04", "chamber_id": "STAGE-1"},
            ],
        },
        "SQL-02": {
            "ok": True,
            "evidence_id": "SQL-02",
            "lot_id": "LOT-202612-01",
            "rows": [
                # Inherits parent payload lot_id -> allowed
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-A"},
                # Child overrides with foreign lot_id -> blocked
                {"lot_id": "LOT-202612-09", "step_id": "CMP_POLISH", "tool_id": "CMP-09", "chamber_id": "PLATEN-9"},
            ],
        },
        "HIST-01": {
            "ok": True,
            "evidence_id": "HIST-01",
            "step_id": "CMP_POLISH",
            "tool_id": "CMP-01",
            "recent_records": [
                {"step_id": "CMP_POLISH", "tool_id": "CMP-01", "chamber_id": "PLATEN-1"},
            ],
        },
        "FDC-01": {
            "ok": True,
            "connected": True,
            "evidence_id": "FDC-01",
            "step_id": "ETCH_MAIN",
            "tool_id": "ETCH-02",
            "chamber_id": "CH-B",
        },
    }
    scoped_no_route = collect_valid_entities(
        commonality={
            "lot_id": "LOT-202612-01",
            "suspects": [
                {"evidence_id": "STAT-01", "step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
            ],
        },
        evidence_catalog=mixed_catalog,
        routing=[],
        lot_id="LOT-202612-01",
    )
    assert scoped_no_route == {
        ("ETCH_MAIN", "ETCH-03", "CH-B"),
        ("CVD_OXIDE", "CVD-02", "CH-A"),
        ("ETCH_MAIN", "ETCH-02", "CH-A"),
    }
    assert ("LITHO_DUV", "SCAN-04", "STAGE-1") not in scoped_no_route
    assert ("CMP_POLISH", "CMP-01", "PLATEN-1") not in scoped_no_route
    assert ("CMP_POLISH", "CMP-01", "PLATEN-2") not in scoped_no_route
    assert ("CMP_POLISH", "CMP-09", "PLATEN-9") not in scoped_no_route
    assert ("ETCH_MAIN", "ETCH-02", "CH-B") not in scoped_no_route

    # Case-variant custom_upload returns empty set even with populated catalog
    assert (
        collect_valid_entities(
            commonality={"lot_id": "custom_upload", "suspects": []},
            evidence_catalog=mixed_catalog,
            routing=[],
            lot_id=" Custom_Upload ",
        )
        == set()
    )

    # 2. E2E empty-draft reflection retry: both step-0 empty draft and post-tool max_agent_steps empty draft
    #    MUST never emit consecutive 'user' -> 'user' messages (HTTP 400 on DeepSeek) and must recover cleanly.
    db_path = tmp_path / "round72_p1_28.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    w01_map = np.asarray(rec["wafer_map"], dtype=np.uint8)

    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=1,
    )

    valid_w01_report = {
        "defect_pattern": "Edge-Ring",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "重试恢复：基于 STAT-01 确认 ETCH-03 CH-B 聚焦环磨损",
        "root_cause_hypotheses": [
            {
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "confidence": 0.95,
                "rationale": "STAT-01 显著且过站确认 CH-B",
                "evidence_ids": ["STAT-01"],
            }
        ],
        "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        "eight_d_draft": {
            "d2_problem": "Edge-Ring 良率下降",
            "d3_containment": ["暂停 CH-B 派工"],
            "d4_root_cause": "Focus Ring 磨损",
            "d5_corrective_actions": ["更换 CH-B 聚焦环"],
            "d6_verification": ["连续 2 批控片 >= 96%"],
        },
    }

    def _assert_no_adjacent_user(msgs: list[dict]) -> None:
        roles = [m.get("role") for m in msgs]
        for a, b in zip(roles, roles[1:]):
            assert not (a == "user" and b == "user"), f"Consecutive user messages detected: {roles}"

    class _StrictAlternationResp:
        def __init__(self, msg: dict) -> None:
            self._msg = msg

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": self._msg}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            }

    comm_lot01 = run_lot_commonality_analysis(ddb, lot_id="LOT-202612-01", top_k=6)
    lot01_suspect_ents = {
        (s["step_id"], s["tool_id"], s["chamber_id"]) for s in (comm_lot01.get("suspects") or [])
    }
    hist_probe = ddb.execute_readonly_sql(
        "SELECT DISTINCT step_id, tool_id, chamber_id FROM v_tool_history LIMIT 20",
        max_limit=20,
    )
    non_suspect_ent = next(
        (r["step_id"], r["tool_id"], r["chamber_id"])
        for r in hist_probe["rows"]
        if (r["step_id"], r["tool_id"], r["chamber_id"]) not in lot01_suspect_ents
    )
    ns_step, ns_tool, ns_ch = non_suspect_ent

    scenario = {"mode": "step0_empty", "turn": 0}
    recorded_role_seqs: list[list[str]] = []

    class _StrictAlternationClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            msgs = list(json["messages"])
            _assert_no_adjacent_user(msgs)
            recorded_role_seqs.append([m["role"] for m in msgs])
            scenario["turn"] += 1
            t = scenario["turn"]
            mode = scenario["mode"]

            if mode == "step0_empty":
                if t == 1:
                    return _StrictAlternationResp({"role": "assistant", "content": "   \n  "})
                return _StrictAlternationResp({"role": "assistant", "content": json_dumps_72(valid_w01_report)})

            if mode == "final_step_empty":
                if t == 1:
                    return _StrictAlternationResp(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc-72-1",
                                    "type": "function",
                                    "function": {"name": "find_similar_wafers", "arguments": '{"top_k": 2}'},
                                }
                            ],
                        }
                    )
                if t == 2:
                    # Final step (allow_tools=False after user JSON nudge) returns empty content with ignored tool_calls
                    return _StrictAlternationResp(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc-ignored",
                                    "type": "function",
                                    "function": {"name": "find_similar_wafers", "arguments": '{"top_k": 1}'},
                                }
                            ],
                        }
                    )
                return _StrictAlternationResp({"role": "assistant", "content": json_dumps_72(valid_w01_report)})

            if mode == "un_lotted_sql":
                if t == 1:
                    return _StrictAlternationResp(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc-72-sql",
                                    "type": "function",
                                    "function": {
                                        "name": "run_readonly_sql",
                                        "arguments": json_dumps_72(
                                            {
                                                "sql": (
                                                    "SELECT step_id, tool_id, chamber_id FROM v_tool_history "
                                                    f"WHERE step_id = '{ns_step}' AND tool_id = '{ns_tool}' "
                                                    f"AND chamber_id = '{ns_ch}' LIMIT 2"
                                                ),
                                                "purpose": f"查 {ns_tool} {ns_ch} 历史（无 lot_id 字段）",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    )
                if t == 2:
                    # Tries to blame non-suspect entity from un-lotted v_tool_history row on LOT-202612-01 (no per-wafer routing)
                    bad_rep = {
                        **valid_w01_report,
                        "root_cause_hypotheses": [
                            {
                                "step_id": ns_step,
                                "tool_id": ns_tool,
                                "chamber_id": ns_ch,
                                "confidence": 0.9,
                                "rationale": f"SQL-01 returned {ns_tool}/{ns_ch} without lot_id",
                                "evidence_ids": ["SQL-01"],
                            }
                        ],
                        "cited_evidence_ids": ["ONNX-01", "SQL-01"],
                    }
                    return _StrictAlternationResp({"role": "assistant", "content": json_dumps_72(bad_rep)})
                return _StrictAlternationResp({"role": "assistant", "content": json_dumps_72(valid_w01_report)})

            # custom_upload_variant
            return _StrictAlternationResp(
                {
                    "role": "assistant",
                    "content": json_dumps_72(
                        {
                            **valid_w01_report,
                            "root_cause_hypotheses": [],
                            "cited_evidence_ids": ["ONNX-01"],
                        }
                    ),
                }
            )

    def json_dumps_72(obj: dict) -> str:
        return json.dumps(obj, ensure_ascii=False)

    monkeypatch.setattr(httpx, "AsyncClient", _StrictAlternationClient)

    async def _collect(**kwargs) -> list[dict]:
        evts = []
        async for ev in graph_mod.stream_yms_analysis(**kwargs):
            evts.append(ev)
        return evts

    # 2a. Step-0 empty draft -> assistant placeholder inserted -> strict alternation -> verified recovery
    evts_s0 = asyncio.run(
        _collect(
            wafer_map=w01_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        )
    )
    assert recorded_role_seqs[-1] == ["system", "user", "assistant", "user"]
    done_s0 = next(e["data"] for e in evts_s0 if e["event"] == "done")
    assert done_s0["report"]["generation_mode"] == "deepseek_verified:deepseek-chat"

    # 2b. Final-step (post-tool + user JSON nudge) empty draft -> assistant placeholder inserted -> verified recovery
    scenario["mode"] = "final_step_empty"
    scenario["turn"] = 0
    recorded_role_seqs.clear()
    evts_fs = asyncio.run(
        _collect(
            wafer_map=w01_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        )
    )
    assert recorded_role_seqs[-1] == ["system", "user", "assistant", "tool", "user", "assistant", "user"]
    done_fs = next(e["data"] for e in evts_fs if e["event"] == "done")
    assert done_fs["report"]["generation_mode"] == "deepseek_verified:deepseek-chat"

    # 2c. Lot-scoped CSV without per-wafer routing: un-lotted v_tool_history CMP-01 row MUST be rejected
    scenario["mode"] = "un_lotted_sql"
    scenario["turn"] = 0
    evts_unlotted = asyncio.run(
        _collect(
            wafer_map=w01_map,
            wafer_id="CSV-NO-ROUTE-72",
            lot_id="LOT-202612-01",
            force_deep=True,
            include_wafer_snapshot=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        )
    )
    verifies_unlotted = [e["data"] for e in evts_unlotted if e["event"] == "verify"]
    assert len(verifies_unlotted) == 2
    assert verifies_unlotted[0]["passed"] is False
    assert any(ns_tool in err and ns_ch in err for err in verifies_unlotted[0]["errors"])
    assert verifies_unlotted[1]["passed"] is True
    done_unlotted = next(e["data"] for e in evts_unlotted if e["event"] == "done")
    assert done_unlotted["report"]["root_cause_hypotheses"][0]["tool_id"] == "ETCH-03"

    # 3. CUSTOM_UPLOAD case-variant canonicalization across /api/yms/analyses/stream, graph.py, and bad_case_replay.py
    scenario["mode"] = "custom_upload_variant"
    scenario["turn"] = 0
    commonality_calls: list[str] = []
    orig_comm_with_routing = graph_mod.run_lot_commonality_with_wafer_routing

    def _spy_comm_with_routing(store, *, lot_id: str, wafer_id: str, top_k: int = 6):
        commonality_calls.append(lot_id)
        return orig_comm_with_routing(store, lot_id=lot_id, wafer_id=wafer_id, top_k=top_k)

    monkeypatch.setattr(graph_mod, "run_lot_commonality_with_wafer_routing", _spy_comm_with_routing)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    monkeypatch.setattr(main_mod.YmsDuckDBStore, "from_settings", lambda _c=None: ddb)

    csv_rows = ["1,1,2,2,1,1"] * 6
    client = TestClient(app)
    resp = client.post(
        "/api/yms/analyses/stream",
        json={
            "csv_text": "\n".join(csv_rows),
            "wafer_id": "CUSTOM-CASE-72",
            "lot_id": "  custom_upload  ",
            "force_deep": True,
        },
    )
    assert resp.status_code == 200
    assert commonality_calls == []

    sse_events: list[tuple[str, dict]] = []
    cur_ev = ""
    for line in resp.text.splitlines():
        if line.startswith("event: "):
            cur_ev = line[len("event: "):].strip()
        elif line.startswith("data: "):
            sse_events.append((cur_ev, json.loads(line[len("data: "):])))
    comm_payload = next(d for ev, d in sse_events if ev == "commonality")
    done_payload = next(d for ev, d in sse_events if ev == "done")
    assert comm_payload["lot_id"] == "CUSTOM_UPLOAD"
    assert comm_payload["total_wafers"] == 1 and comm_payload["suspects"] == []
    assert done_payload["lot_id"] == "CUSTOM_UPLOAD"
    assert done_payload["report"]["root_cause_hypotheses"] == []

    # Write -> Read-Back via API confirms canonical lot_id and snapshot persisted
    persisted_custom = client.get(f"/api/yms/analyses/{done_payload['analysis_id']}").json()
    assert persisted_custom["lot_id"] == "CUSTOM_UPLOAD"
    ingest_node = next(t for t in persisted_custom["trace"] if t.get("node") == "ingest_and_classify")
    assert isinstance(ingest_node["data"].get("wafer_map_snapshot"), dict)

    # Direct graph call with mixed-case Custom_Upload and include_wafer_snapshot=False still snapshots & skips DuckDB
    direct_evts = asyncio.run(
        _collect(
            wafer_map=w01_map,
            wafer_id="DIRECT-CUSTOM-72",
            lot_id="Custom_Upload",
            force_deep=True,
            include_wafer_snapshot=False,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        )
    )
    assert commonality_calls == []
    direct_done = next(e["data"] for e in direct_evts if e["event"] == "done")
    assert direct_done["lot_id"] == "CUSTOM_UPLOAD"
    direct_persisted = sdb.get_analysis(direct_done["analysis_id"])
    assert direct_persisted is not None and direct_persisted["lot_id"] == "CUSTOM_UPLOAD"
    direct_ingest = next(t for t in direct_persisted["trace"] if t.get("node") == "ingest_and_classify")
    assert isinstance(direct_ingest["data"].get("wafer_map_snapshot"), dict)

    # Bad-case replay skips DuckDB commonality for lowercase/mixed-case custom_upload records
    replay_comm_calls: list[str] = []
    orig_replay_comm = replay_mod.run_lot_commonality_analysis

    def _spy_replay_comm(store, *, lot_id: str, top_k: int = 6):
        replay_comm_calls.append(lot_id)
        return orig_replay_comm(store, lot_id=lot_id, top_k=top_k)

    monkeypatch.setattr(replay_mod, "run_lot_commonality_analysis", _spy_replay_comm)
    replay_res = replay_mod.run_bad_case_replay(
        sdb,
        ddb,
        cfg,
        bad_cases=[
            {
                "analysis_id": "YMS-LEGACY-LOWER-72",
                "wafer_id": "CUSTOM-LEGACY-72",
                "lot_id": " custom_upload ",
                "predicted_pattern": "Edge-Ring",
                "yield_pct": 81.2,
                "rejection_reason": "视觉误判",
            }
        ],
    )
    assert replay_comm_calls == []
    assert replay_res["total_bad_cases"] == 1
    assert replay_res["items"][0]["lot_id"] == "CUSTOM_UPLOAD"
    assert replay_res["items"][0]["replay_top_suspect"] is None


def test_round78_rag_explicit_defect_chinese_alias_isolation_and_vlm_resilience(
    tmp_path,
    monkeypatch,
) -> None:
    from app.agent.knowledge import search_rejected_pitfalls
    from app.vision import vlm_reviewer
    from app.vision.onnx_infer import VisionPrediction, WaferOnnxClassifier

    # 1. RAG: explicit defect_type + same-defect Chinese alias in query MUST NOT leak sub-tokens like "边缘" to Edge-Loc/Center
    db_path = tmp_path / "round78_rag_vlm.db"
    sdb = YmsSqliteStore(db_path)

    # Seed an Edge-Loc rejected pitfall & an Edge-Loc confirmed case mentioning "边缘"
    sdb.save_analysis(
        analysis_id="YMS-R78-ELOC-REJ",
        wafer_id="LOT-202612-02-W01",
        lot_id="LOT-202612-02",
        vision_route="onnx_only",
        final_pattern="Edge-Loc",
        yield_pct=84.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Loc",
            "executive_summary": "单侧边缘局部失效误判",
            "root_cause_hypotheses": [{"step_id": "LITHO_DUV", "tool_id": "SCAN-04", "chamber_id": "STAGE-1"}],
        },
        trace=[],
        usage={},
    )
    sdb.submit_review(
        "YMS-R78-ELOC-REJ",
        decision="rejected",
        rejection_reason="视觉误判",
        reviewer_note="单侧边缘位置与 EBR 偏心无关",
    )
    sdb.save_analysis(
        analysis_id="YMS-R78-ELOC-OK",
        wafer_id="LOT-202612-02-W02",
        lot_id="LOT-202612-02",
        vision_route="onnx_only",
        final_pattern="Edge-Loc",
        yield_pct=83.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Loc",
            "executive_summary": "单侧边缘局部 EBR 偏心确认",
            "root_cause_hypotheses": [{"step_id": "LITHO_DUV", "tool_id": "SCAN-04", "chamber_id": "STAGE-1"}],
            "eight_d_draft": {"d5_corrective_actions": ["校准涂胶机边缘去边喷嘴"]},
        },
        trace=[],
        usage={},
    )
    sdb.submit_review("YMS-R78-ELOC-OK", decision="confirmed")

    # Happy & isolation: query="边缘环缺陷" with defect_type="Edge-Ring" returns ONLY KB-01 (no Edge-Loc / Center / pitfall leak)
    er_hits = search_knowledge_and_cases(
        query="边缘环缺陷",
        defect_type="Edge-Ring",
        sqlite_store=sdb,
        top_k=6,
        include_pitfalls=True,
    )
    assert [h["evidence_id"] for h in er_hits] == ["KB-01"]
    assert (
        search_rejected_pitfalls(
            query="边缘环缺陷",
            defect_type="Edge-Ring",
            sqlite_store=sdb,
            top_k=3,
        )
        == []
    )

    # Mechanism terms alongside Chinese defect alias still work cleanly
    mech_hits = search_knowledge_and_cases(
        query="边缘环 聚焦环磨损 接触电阻",
        defect_type="Edge-Ring",
        sqlite_store=sdb,
        top_k=4,
    )
    assert mech_hits[0]["evidence_id"] == "KB-01"

    # Intentional cross-defect query ("划痕 机械手" with defect_type="Edge-Ring") still recalls KB-03 (Scratch)
    cross_hits = search_knowledge_and_cases(
        query="划痕 机械手",
        defect_type="Edge-Ring",
        sqlite_store=None,
        top_k=4,
    )
    assert {"KB-01", "KB-03"} <= {h["evidence_id"] for h in cross_hits}

    # API contract on /api/yms/knowledge/search
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    client = TestClient(app)
    api_er = client.get("/api/yms/knowledge/search", params={"q": "边缘环缺陷", "defect_type": "Edge-Ring", "top_k": 6})
    assert api_er.status_code == 200
    assert [r["evidence_id"] for r in api_er.json()["results"]] == ["KB-01"]

    # 2. VLM reviewer: Chinese label normalization, none+secondary promotion, NaN summary guard, and non-JSON fallback (no 0.80 inflation)
    assert vlm_reviewer._parse_vlm_labels(
        {"final_label": "边缘环+划痕", "is_composite": True},
        fallback_label="Random",
        default_composite=False,
    ) == ("Edge-Ring", "Scratch", True)
    assert vlm_reviewer._parse_vlm_labels(
        {"final_label": "甜甜圈", "secondary_label": "无", "is_composite": False},
        fallback_label="Random",
        default_composite=False,
    ) == ("Donut", None, False)
    assert vlm_reviewer._parse_vlm_labels(
        {"final_label": "none", "secondary_label": "Scratch", "is_composite": True},
        fallback_label="Edge-Ring",
        default_composite=False,
    ) == ("Scratch", None, False)

    low_pred = VisionPrediction(
        top1_label="Edge-Ring",
        top1_prob=0.58,
        top2_label="Scratch",
        top2_prob=0.31,
        margin=0.27,
        probabilities={"Edge-Ring": 0.58, "Scratch": 0.31},
        needs_vlm_review=True,
        vlm_trigger_reasons=["low_confidence"],
        inference_ms=1.1,
        feature_summary={
            "yield_pct": 81.0,
            "radial_ring_fail_rates": [0.02, 0.03, 0.05, 0.10, 0.65],
            "edge_coverage_ratio": 0.72,
            "scratch_line_peak": float("nan"),
            "composite_score": 0.25,
        },
        feature_vector=[0.1] * 28,
    )
    vlm_cfg = SimpleNamespace(
        vision_vlm_enabled=True,
        vlm_api_key="test-vlm-key",
        vlm_base_url="https://vlm.invalid/v1",
        vlm_model="glm-4v-flash",
    )

    vlm_reply_text = "抱歉，我无法识别该图像。"
    sent_vlm_prompts: list[str] = []

    class _VlmResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": {"content": vlm_reply_text}}],
                "usage": {"total_tokens": 18},
            }

    class _VlmClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            sent_vlm_prompts.append(str(json["messages"][0]["content"][0]["text"]))
            return _VlmResp()

    monkeypatch.setattr(httpx, "AsyncClient", _VlmClient)
    wm = np.ones((16, 16), dtype=np.uint8)
    wm[0, :] = 2

    # Non-JSON refusal text MUST degrade to text_fallback without inflating confidence to 0.80
    res_refusal = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wm, low_pred, settings=vlm_cfg))
    assert res_refusal["route"] == "text_fallback"
    assert "vlm_invalid_json" in res_refusal["visual_observation"]
    assert res_refusal["confidence"] == 0.58
    assert "NaN" not in sent_vlm_prompts[-1]

    # Empty VLM text also degrades cleanly
    vlm_reply_text = "   "
    res_empty = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wm, low_pred, settings=vlm_cfg))
    assert res_empty["route"] == "text_fallback"
    assert "vlm_invalid_json" in res_empty["visual_observation"]

    # Valid Chinese JSON response succeeds as vlm_reviewed with canonical English labels
    vlm_reply_text = json.dumps(
        {
            "final_label": "边缘环",
            "is_composite": True,
            "secondary_label": "划痕",
            "visual_observation": "外环红点叠加斜向划痕",
            "confidence": 0.91,
        },
        ensure_ascii=False,
    )
    res_zh = asyncio.run(vlm_reviewer.review_wafer_with_vlm(wm, low_pred, settings=vlm_cfg))
    assert res_zh["route"] == "vlm_reviewed"
    assert res_zh["final_label"] == "Edge-Ring"
    assert res_zh["secondary_label"] == "Scratch"
    assert res_zh["is_composite"] is True
    assert res_zh["confidence"] == 0.91

    # Prompt canonical label contract
    assert "Edge-Ring+Scratch" in graph_mod.SYSTEM_PROMPT
    assert "严禁附加中文括号说明" in graph_mod.SYSTEM_PROMPT

    # 3. Write -> Read-Back E2E: non-JSON VLM reply inside stream_yms_analysis persists vision_route=text_fallback & vlm_calls=0
    vlm_reply_text = "非结构化说明文本，无 JSON"
    monkeypatch.setattr(WaferOnnxClassifier, "predict", lambda _self, _wm, settings=None: low_pred)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    cfg = SimpleNamespace(
        deepseek_api_key="",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="test-vlm-key",
        vlm_base_url="https://vlm.invalid/v1",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=True,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=2,
    )

    async def _run_vlm_bad_json() -> list[dict]:
        out = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=wm,
            wafer_id="CUSTOM-R78-VLM",
            lot_id="CUSTOM_UPLOAD",
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            out.append(ev)
        return out

    evts = asyncio.run(_run_vlm_bad_json())
    vlm_evt = next(e["data"] for e in evts if e["event"] == "vlm_review")
    assert vlm_evt["route"] == "text_fallback"
    done_evt = next(e["data"] for e in evts if e["event"] == "done")
    assert done_evt["vision_route"] == "text_fallback"
    assert done_evt["usage"]["vlm_calls"] == 0

    persisted = client.get(f"/api/yms/analyses/{done_evt['analysis_id']}").json()
    assert persisted["vision_route"] == "text_fallback"
    assert persisted["usage"]["vlm_calls"] == 0


def test_round81_p1_31_defect_pattern_normalization_and_malformed_tool_args(tmp_path, monkeypatch) -> None:
    """Round 81 (YMS-P1-31): canonical defect_pattern normalization, Chinese/bracket rejection,
    strict malformed tool-arg invalid_arguments handling, and anti-signature-split case merge."""
    from app.agent.tools import YmsToolExecutor
    from app.agent.verifier import (
        CANONICAL_DEFECT_CLASSES,
        build_deterministic_fallback_report,
        normalize_defect_pattern,
    )
    from app.vision.features import DEFECT_CLASSES

    # 1. Contract: verifier canonical class tuple matches vision DEFECT_CLASSES 1:1
    assert CANONICAL_DEFECT_CLASSES == tuple(DEFECT_CLASSES)

    # 2. Happy & boundary normalization for single & composite defect_pattern
    for raw_in, expected in (
        ("Edge-Ring", "Edge-Ring"),
        ("  edge-ring  ", "Edge-Ring"),
        ("edge_ring", "Edge-Ring"),
        ("Edge Ring", "Edge-Ring"),
        ("EdgeRing", "Edge-Ring"),
        ("NEAR_FULL", "Near-full"),
        ("Near-Full", "Near-full"),
        ("edge_loc", "Edge-Loc"),
        ("NONE", "none"),
        ("edge_ring + scratch", "Edge-Ring+Scratch"),
        ("Edge-Ring+Scratch", "Edge-Ring+Scratch"),
        ("Edge-Ring+Edge-Ring", "Edge-Ring"),
        ("donut + center + scratch", "Donut+Center+Scratch"),
    ):
        norm, err = normalize_defect_pattern(raw_in)
        assert err is None, f"unexpected error for {raw_in!r}: {err}"
        assert norm == expected

    # 3. Negative cases: empty, Chinese, parentheses/brackets, invalid separators, unknown labels, none+defect
    for bad_raw in (
        "",
        "   ",
        "Edge-Ring（边缘环）",
        "Edge-Ring (边缘环状缺陷)",
        "Edge-Ring (Focus Ring)",
        "Edge-Ring+Scratch（复合缺陷）",
        "[Edge-Ring]",
        "边缘环",
        "边缘环+划痕",
        "Edge-Ring 边缘环",
        "Edge-Ring/Scratch",
        "Edge-Ring, Scratch",
        "Edge-Ring+",
        "+Scratch",
        "Edge-Ring++Scratch",
        "-Edge-Ring",
        "Edge-Ring-",
        "UnknownDefect",
        "Edge-Ring+Unknown",
        "none+Scratch",
        "Edge-Ring+none",
        "none+none",
    ):
        norm, err = normalize_defect_pattern(bad_raw)
        assert norm is None, f"should reject {bad_raw!r}, got {norm!r}"
        assert err is not None and "defect_pattern" in err

    # 4. verify_report normalizes canonical variants & syncs is_composite; rejects Chinese/parentheses
    base_valid = {
        "defect_pattern": "edge_ring + scratch",
        "is_composite": False,
        "severity": "critical",
        "executive_summary": "双腔室复合缺陷确认",
        "root_cause_hypotheses": [
            {
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "confidence": 0.93,
                "rationale": "STAT-01 指向 ETCH-03 CH-B",
                "evidence_ids": ["STAT-01"],
            }
        ],
        "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        "eight_d_draft": {
            "d2_problem": "Edge-Ring+Scratch 异常",
            "d3_containment": ["暂停 CH-B"],
            "d4_root_cause": "聚焦环磨损叠加机械划伤",
            "d5_corrective_actions": ["更换聚焦环并排查传输路径"],
            "d6_verification": ["控片验证 >=96%"],
        },
    }
    parsed_comp, errs_comp = verify_report(
        base_valid,
        {"ONNX-01", "STAT-01"},
        valid_entities={("ETCH_MAIN", "ETCH-03", "CH-B")},
    )
    assert errs_comp == [] and parsed_comp is not None
    assert parsed_comp.defect_pattern == "Edge-Ring+Scratch"
    assert parsed_comp.is_composite is True

    parsed_none, errs_none = verify_report(
        {
            **base_valid,
            "defect_pattern": "NONE",
            "is_composite": True,
            "severity": "normal",
            "root_cause_hypotheses": [],
            "cited_evidence_ids": ["ONNX-01"],
        },
        {"ONNX-01"},
        valid_entities=set(),
    )
    assert errs_none == [] and parsed_none is not None
    assert parsed_none.defect_pattern == "none"
    assert parsed_none.is_composite is False

    parsed_zh_bad, errs_zh_bad = verify_report(
        {**base_valid, "defect_pattern": "Edge-Ring（边缘环）"},
        {"ONNX-01", "STAT-01"},
        valid_entities={("ETCH_MAIN", "ETCH-03", "CH-B")},
    )
    assert parsed_zh_bad is None
    assert any("defect_pattern" in e and "parenthetical" in e for e in errs_zh_bad)

    fb_rep = build_deterministic_fallback_report(
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        final_pattern="edge_ring + scratch",
        is_composite=False,
        yield_pct=78.0,
        commonality={"suspects": []},
        kb_docs=[],
        vlm_result=None,
        fallback_reason="unit_test",
    )
    assert fb_rep["defect_pattern"] == "Edge-Ring+Scratch"
    assert fb_rep["is_composite"] is True

    # 5. Strict tool-call argument parser unit coverage
    assert graph_mod._parse_tool_call_arguments("find_similar_wafers", None) == ({}, None)
    assert graph_mod._parse_tool_call_arguments("find_similar_wafers", "") == ({}, None)
    assert graph_mod._parse_tool_call_arguments("find_similar_wafers", "   ") == ({}, None)
    assert graph_mod._parse_tool_call_arguments("find_similar_wafers", {"top_k": 3}) == ({"top_k": 3}, None)
    assert graph_mod._parse_tool_call_arguments("find_similar_wafers", '{"top_k": 3}') == ({"top_k": 3}, None)
    for bad_arg in ("{not-json", '{"sql": "SELECT', "[1, 2]", "123", "null", '"str"', '{"top_k": NaN}', [1, 2], 42):
        parsed_arg, arg_err = graph_mod._parse_tool_call_arguments("find_similar_wafers", bad_arg)
        assert parsed_arg == {}
        assert arg_err is not None and "find_similar_wafers" in arg_err

    # 6. Full E2E + Write -> Read-Back: malformed tool JSON -> explicit invalid_arguments (no executor call) ->
    #    LLM self-recovers -> Chinese bracket defect_pattern blocked on attempt 1 -> reflection retry fixes to
    #    variant English -> normalized & merged into single verified_case without signature split.
    db_path = tmp_path / "round81_p1_31.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    wafer_map = np.asarray(rec["wafer_map"], dtype=np.uint8)

    executed_tool_calls: list[tuple[str, dict]] = []
    orig_execute = YmsToolExecutor.execute

    def _spy_execute(self, tool_name: str, arguments: dict):
        executed_tool_calls.append((tool_name, dict(arguments) if isinstance(arguments, dict) else {}))
        return orig_execute(self, tool_name, arguments)

    monkeypatch.setattr(YmsToolExecutor, "execute", _spy_execute)

    run_mode = "run1_malformed_and_reflect"
    call_idx = 0
    captured_messages: list[list[dict]] = []

    class _FakeResp81:
        def __init__(self, msg: dict) -> None:
            self._msg = msg

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": self._msg}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
            }

    def _make_report(pattern_str: str) -> str:
        return json.dumps(
            {
                "defect_pattern": pattern_str,
                "is_composite": False,
                "severity": "high",
                "executive_summary": "ETCH-03 CH-B 聚焦环磨损引发边缘环良率异常",
                "root_cause_hypotheses": [
                    {
                        "step_id": "ETCH_MAIN",
                        "tool_id": "ETCH-03",
                        "chamber_id": "CH-B",
                        "confidence": 0.94,
                        "rationale": "STAT-01 共性检验显著指向 ETCH-03 CH-B",
                        "evidence_ids": ["STAT-01"],
                    }
                ],
                "cited_evidence_ids": ["ONNX-01", "STAT-01"],
                "eight_d_draft": {
                    "d2_problem": "LOT-202612-01-W01 出现边缘环缺陷",
                    "d3_containment": ["暂停 CH-B 派工"],
                    "d4_root_cause": "CH-B Focus Ring 磨损",
                    "d5_corrective_actions": ["更换 CH-B Focus Ring"],
                    "d6_verification": ["连续 2 批控片良率 >= 96%"],
                },
            },
            ensure_ascii=False,
        )

    class _FakeClient81:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            nonlocal call_idx
            call_idx += 1
            captured_messages.append(list(json["messages"]))
            if run_mode == "run1_malformed_and_reflect":
                if call_idx == 1:
                    return _FakeResp81(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc-malformed-json",
                                    "type": "function",
                                    "function": {"name": "find_similar_wafers", "arguments": '{"top_k": '},
                                },
                                {
                                    "id": "tc-non-object-json",
                                    "type": "function",
                                    "function": {"name": "run_readonly_sql", "arguments": "[1, 2]"},
                                },
                            ],
                        }
                    )
                if call_idx == 2:
                    return _FakeResp81(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc-recovered",
                                    "type": "function",
                                    "function": {"name": "find_similar_wafers", "arguments": '{"top_k": 2}'},
                                }
                            ],
                        }
                    )
                if call_idx == 3:
                    # Initial draft violates defect_pattern rule with Chinese parentheses
                    return _FakeResp81({"role": "assistant", "content": _make_report("Edge-Ring（边缘环）")})
                # Reflection retry fixes to lowercase/underscore English variant -> must normalize to "Edge-Ring"
                return _FakeResp81({"role": "assistant", "content": _make_report("edge_ring")})

            # Run 2: outputs space-separated variant "Edge Ring" -> must normalize & merge into same verified_case
            return _FakeResp81({"role": "assistant", "content": _make_report("Edge Ring")})

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient81)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)

    cfg = SimpleNamespace(
        deepseek_api_key="test-key",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="https://example.invalid/v1",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=3,
    )

    async def _run_stream(wid: str) -> list[dict]:
        out = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=wafer_map,
            wafer_id=wid,
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=cfg,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            out.append(ev)
        return out

    evts1 = asyncio.run(_run_stream(rec["wafer_id"]))
    tc_evts1 = [e["data"] for e in evts1 if e["event"] == "tool_call"]
    assert len(tc_evts1) == 3
    assert tc_evts1[0]["result"]["ok"] is False
    assert tc_evts1[0]["result"]["error_type"] == "invalid_arguments"
    assert "Malformed JSON" in tc_evts1[0]["result"]["error"]
    assert tc_evts1[1]["result"]["ok"] is False
    assert tc_evts1[1]["result"]["error_type"] == "invalid_arguments"
    assert "JSON object" in tc_evts1[1]["result"]["error"]
    assert tc_evts1[2]["result"]["ok"] is True
    assert tc_evts1[2]["result"]["evidence_id"] == "SIM-01"
    # Executor was ONLY invoked once (for the recovered call), never for malformed args
    assert executed_tool_calls == [("find_similar_wafers", {"top_k": 2})]

    # Step 2 tool feedback exposed invalid_arguments to LLM
    step2_tool_msgs = [m for m in captured_messages[1] if m.get("role") == "tool"]
    assert len(step2_tool_msgs) == 2
    assert all(json.loads(m["content"])["error_type"] == "invalid_arguments" for m in step2_tool_msgs)

    # Attempt 1 rejected Chinese parentheses; reflection prompt included defect_pattern guidance; attempt 2 normalized
    verify_evts1 = [e["data"] for e in evts1 if e["event"] == "verify"]
    assert len(verify_evts1) == 2
    assert verify_evts1[0]["passed"] is False
    assert any("defect_pattern" in e for e in verify_evts1[0]["errors"])
    assert verify_evts1[1]["passed"] is True
    assert "defect_pattern 必须严格为标准英文类别" in captured_messages[3][-1]["content"]

    done1 = next(e["data"] for e in evts1 if e["event"] == "done")
    aid1 = done1["analysis_id"]
    assert done1["report"]["defect_pattern"] == "Edge-Ring"

    client = TestClient(app)
    read1 = client.get(f"/api/yms/analyses/{aid1}").json()
    assert read1["final_pattern"] == "Edge-Ring"
    assert read1["report"]["defect_pattern"] == "Edge-Ring"

    # Confirm Run 1 -> Run 2 with "Edge Ring" -> Confirm Run 2 -> verify NO signature split in verified_cases
    rev1 = client.post(f"/api/yms/analyses/{aid1}/review", json={"decision": "confirmed"})
    assert rev1.status_code == 200
    cid1 = rev1.json()["case_id"]
    assert cid1 and rev1.json()["merged"] is False

    run_mode = "run2_variant_merge"
    call_idx = 0
    evts2 = asyncio.run(_run_stream("LOT-202612-01-W02"))
    done2 = next(e["data"] for e in evts2 if e["event"] == "done")
    aid2 = done2["analysis_id"]
    assert done2["report"]["defect_pattern"] == "Edge-Ring"

    rev2 = client.post(f"/api/yms/analyses/{aid2}/review", json={"decision": "confirmed"})
    assert rev2.status_code == 200
    assert rev2.json()["case_id"] == cid1
    assert rev2.json()["merged"] is True

    active_cases = client.get("/api/yms/cases", params={"status": "active"}).json()["cases"]
    assert len(active_cases) == 1
    assert active_cases[0]["case_id"] == cid1
    assert active_cases[0]["defect_pattern"] == "Edge-Ring"
    assert active_cases[0]["hit_count"] == 2


def test_round87_perspective_d_rag_vlm_labels_verifier_and_fallback_pitfalls(tmp_path, monkeypatch) -> None:
    """Round 87 (Perspective D): RAG parenthetical/cross-step precision, VLM label resilience, verifier dedup/none guard, and fallback pitfall flywheel."""
    from app.agent.knowledge import (
        _parse_defect_parts,
        clear_knowledge_caches,
        search_rejected_pitfalls,
    )
    from app.agent.verifier import build_deterministic_fallback_report
    from app.vision.vlm_reviewer import _normalize_defect_label, _parse_vlm_labels

    clear_knowledge_caches()

    # 1. RAG defect_type parsing: parenthetical annotations & Chinese conjunctions must not collapse to 0 hits
    assert _parse_defect_parts("Edge-Ring（边缘环）") == frozenset({"edge-ring"})
    assert _parse_defect_parts("Edge-Ring(边缘环)+Scratch(划痕)") == frozenset({"edge-ring", "scratch"})
    assert _parse_defect_parts("边缘环与划痕") == frozenset({"edge-ring", "scratch"})
    assert _parse_defect_parts("Edge-Loc（单侧边缘局部）") == frozenset({"edge-loc"})
    assert _parse_defect_parts("none（无缺陷）") == frozenset()

    annot_kb = search_knowledge_and_cases(
        query="Edge-Ring",
        defect_type="Edge-Ring（边缘环）",
        sqlite_store=None,
        top_k=3,
    )
    assert annot_kb and annot_kb[0]["evidence_id"] == "KB-01"

    comp_annot_kb = search_knowledge_and_cases(
        query="边缘环与划痕",
        defect_type="Edge-Ring(边缘环)+Scratch(划痕)",
        sqlite_store=None,
        top_k=3,
    )
    assert {d["evidence_id"] for d in comp_annot_kb[:2]} == {"KB-01", "KB-03"}

    # Legacy DB rows with parenthetical defect_pattern still match canonical queries, while cross-defect + different-tool
    # queries must NOT falsely match unrelated cases/pitfalls solely via shared generic step 'ETCH_MAIN'.
    sdb = YmsSqliteStore(tmp_path / "round87_rag.db")
    legacy_case = {
        "case_id": "CASE-LEGACY-01",
        "defect_pattern": "Edge-Ring（边缘环）",
        "root_step": "ETCH_MAIN",
        "root_tool": "ETCH-03",
        "root_chamber": "CH-B",
        "summary": "聚焦环磨损导致边缘环",
        "corrective_action": "更换聚焦环",
        "hit_count": 2,
    }
    other_tool_center_case = {
        "case_id": "CASE-OTHER-CENTER",
        "defect_pattern": "Center",
        "root_step": "ETCH_MAIN",
        "root_tool": "ETCH-02",
        "root_chamber": "CH-A",
        "summary": "中心喷淋头微堵",
        "corrective_action": "清洁喷淋头",
        "hit_count": 3,
    }
    same_tool_center_case = {
        "case_id": "CASE-SAME-TOOL-CENTER",
        "defect_pattern": "Center",
        "root_step": "ETCH_MAIN",
        "root_tool": "ETCH-03",
        "root_chamber": "CH-A",
        "summary": "ETCH-03 中心气流偏置",
        "corrective_action": "校准中心 MFC",
        "hit_count": 1,
    }
    other_tool_center_pitfall = {
        "analysis_id": "YMS-PF-OTHER",
        "wafer_id": "LOT-202612-02-W01",
        "predicted_pattern": "Center",
        "root_step": "ETCH_MAIN",
        "root_tool": "ETCH-02",
        "root_chamber": "CH-A",
        "rejection_reason": "共性归因偏差",
        "reviewer_note": "非 ETCH-02 问题",
        "executive_summary": "误判 ETCH-02",
    }
    legacy_er_pitfall = {
        "analysis_id": "YMS-PF-LEGACY",
        "wafer_id": "LOT-202612-01-W02",
        "predicted_pattern": "Edge-Ring（边缘环）",
        "root_step": "ETCH_MAIN",
        "root_tool": "ETCH-03",
        "root_chamber": "CH-B",
        "rejection_reason": "证据不足",
        "reviewer_note": "需先核对 FDC 波形",
        "executive_summary": "初判 ETCH-03 CH-B",
    }

    hits_cross_step = search_knowledge_and_cases(
        query="Edge-Ring ETCH_MAIN ETCH-03 CH-B",
        defect_type="Edge-Ring",
        top_k=6,
        verified_cases=[legacy_case, other_tool_center_case, same_tool_center_case],
        rejected_bad_cases=[other_tool_center_pitfall, legacy_er_pitfall],
    )
    hit_ids = [h["evidence_id"] for h in hits_cross_step]
    assert "CASE-LEGACY-01" in hit_ids
    assert "CASE-SAME-TOOL-CENTER" in hit_ids  # Same tool ETCH-03 still recalled
    assert "CASE-OTHER-CENTER" not in hit_ids  # Different defect + different tool NOT recalled via ETCH_MAIN
    assert "PITFALL-PF-LEGACY" in hit_ids
    assert "PITFALL-PF-OTHER" not in hit_ids

    # Open step-only query without specific tool_id still recalls ETCH_MAIN cases
    open_step_pitfalls = search_rejected_pitfalls(
        query="ETCH_MAIN",
        defect_type="Edge-Ring",
        rejected_bad_cases=[other_tool_center_pitfall],
        top_k=2,
    )
    assert [p["evidence_id"] for p in open_step_pitfalls] == ["PITFALL-PF-OTHER"]

    # 2. VLM label parsing: preserve Chinese parenthetical & conjunction classifications instead of discarding to ONNX fallback
    assert _normalize_defect_label("Edge-Ring（边缘环）") == "Edge-Ring"
    assert _normalize_defect_label("Scratch (划痕)") == "Scratch"
    assert _normalize_defect_label("（边缘环）") == "Edge-Ring"
    assert _normalize_defect_label("none（无缺陷）") == "none"
    assert _normalize_defect_label("Edge-Ring（非none）") == "Edge-Ring"

    assert _parse_vlm_labels(
        {"final_label": "Edge-Ring（边缘环）", "secondary_label": "Scratch（划痕）", "is_composite": True},
        fallback_label="Random",
        default_composite=False,
    ) == ("Edge-Ring", "Scratch", True)
    assert _parse_vlm_labels(
        {"final_label": "Edge-Ring、Scratch", "secondary_label": None, "is_composite": False},
        fallback_label="Random",
        default_composite=False,
    ) == ("Edge-Ring", "Scratch", True)
    assert _parse_vlm_labels(
        {"final_label": "边缘环叠加划痕", "secondary_label": None, "is_composite": True},
        fallback_label="Random",
        default_composite=False,
    ) == ("Edge-Ring", "Scratch", True)
    assert _parse_vlm_labels(
        {"final_label": "none（无缺陷）", "secondary_label": None, "is_composite": True},
        fallback_label="Random",
        default_composite=True,
    ) == ("none", None, False)

    # 3. Verifier anti-hallucination: reject duplicate chamber hypotheses, blank entity fields, and 'none' + non-empty hypotheses
    valid_base = {
        "defect_pattern": "Edge-Ring",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "ETCH-03 CH-B 聚焦环磨损",
        "root_cause_hypotheses": [
            {
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "confidence": 0.92,
                "rationale": "Fisher 显著",
                "evidence_ids": ["STAT-01"],
            }
        ],
        "cited_evidence_ids": ["ONNX-01", "STAT-01"],
        "eight_d_draft": {
            "d2_problem": "边缘环良率异常",
            "d3_containment": ["暂停 CH-B"],
            "d4_root_cause": "聚焦环磨损",
            "d5_corrective_actions": ["更换聚焦环"],
            "d6_verification": ["控片 >=96%"],
        },
    }
    dup_rep = {
        **valid_base,
        "root_cause_hypotheses": [valid_base["root_cause_hypotheses"][0], dict(valid_base["root_cause_hypotheses"][0])],
    }
    p_dup, err_dup = verify_report(dup_rep, {"ONNX-01", "STAT-01"}, valid_entities={("ETCH_MAIN", "ETCH-03", "CH-B")})
    assert p_dup is None and any("Duplicate" in e for e in err_dup)

    blank_ent_rep = {
        **valid_base,
        "root_cause_hypotheses": [
            {
                "step_id": " ",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "confidence": 0.8,
                "rationale": "r",
                "evidence_ids": ["STAT-01"],
            }
        ],
    }
    p_blank, err_blank = verify_report(blank_ent_rep, {"ONNX-01", "STAT-01"}, valid_entities=None)
    assert p_blank is None and any("non-empty step_id" in e for e in err_blank)

    none_with_hyp = {**valid_base, "defect_pattern": "none", "severity": "normal"}
    p_none_bad, err_none_bad = verify_report(
        none_with_hyp, {"ONNX-01", "STAT-01"}, valid_entities={("ETCH_MAIN", "ETCH-03", "CH-B")}
    )
    assert p_none_bad is None and any("defect_pattern is 'none'" in e for e in err_none_bad)

    # Fallback without pitfalls stays clean
    fb_no_pf = build_deterministic_fallback_report(
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        final_pattern="Edge-Ring",
        is_composite=False,
        yield_pct=79.0,
        commonality={"suspects": []},
        kb_docs=[],
        vlm_result=None,
        fallback_reason="unit_no_pf",
        pitfalls=[],
    )
    assert "历史驳回避坑警示" not in fb_no_pf["eight_d_draft"]["d4_root_cause"]
    assert all(not eid.startswith("PITFALL-") for eid in fb_no_pf["cited_evidence_ids"])

    # 4. E2E Write -> Read-Back closed loop: offline fallback surfaces tool-matched CASE-* and PITFALL-* guard
    db_path = tmp_path / "round87_fallback_e2e.db"
    sdb_e2e = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    wafer_map = np.asarray(rec["wafer_map"], dtype=np.uint8)

    # Seed competing Edge-Ring verified cases: ETCH-02 (hit_count=3) vs ETCH-03 CH-B (hit_count=1)
    for i in range(3):
        aid_c2 = f"YMS-C2-{i}"
        sdb_e2e.save_analysis(
            analysis_id=aid_c2,
            wafer_id=f"LOT-202612-99-W0{i+1}",
            lot_id="LOT-202612-99",
            vision_route="onnx_only",
            final_pattern="Edge-Ring",
            yield_pct=82.0,
            status="pending_review",
            report={
                "defect_pattern": "Edge-Ring",
                "executive_summary": "ETCH-02 CH-A 边缘环异常",
                "root_cause_hypotheses": [
                    {"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-A", "confidence": 0.9, "rationale": "r", "evidence_ids": ["STAT-01"]}
                ],
                "eight_d_draft": {"d5_corrective_actions": ["点检 ETCH-02 CH-A"]},
                "cited_evidence_ids": ["STAT-01"],
            },
            trace=[],
            usage={},
        )
        sdb_e2e.submit_review(aid_c2, decision="confirmed")

    sdb_e2e.save_analysis(
        analysis_id="YMS-C3-MATCH",
        wafer_id="LOT-202612-01-W09",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=80.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 聚焦环磨损导致边缘环",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B", "confidence": 0.95, "rationale": "r", "evidence_ids": ["STAT-01"]}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["更换 ETCH-03 CH-B 聚焦环"]},
            "cited_evidence_ids": ["STAT-01"],
        },
        trace=[],
        usage={},
    )
    c3_id = sdb_e2e.submit_review("YMS-C3-MATCH", decision="confirmed")["case_id"]

    # Seed one matching Edge-Ring pitfall on ETCH-03 CH-B and one unrelated Center pitfall on ETCH-02 CH-A
    sdb_e2e.save_analysis(
        analysis_id="YMS-PF-MATCH87",
        wafer_id="LOT-202612-01-W02",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=81.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "误将 ETCH-03 CH-B 直接停机未查 FDC",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B", "confidence": 0.88, "rationale": "r", "evidence_ids": ["STAT-01"]}
            ],
            "cited_evidence_ids": ["STAT-01"],
        },
        trace=[],
        usage={},
    )
    sdb_e2e.submit_review(
        "YMS-PF-MATCH87",
        decision="rejected",
        rejection_reason="证据不足",
        reviewer_note="停机前务必核查 FDC BCl3 流量波形",
    )

    sdb_e2e.save_analysis(
        analysis_id="YMS-PF-UNREL87",
        wafer_id="LOT-202612-02-W01",
        lot_id="LOT-202612-02",
        vision_route="onnx_only",
        final_pattern="Center",
        yield_pct=83.0,
        status="pending_review",
        report={
            "defect_pattern": "Center",
            "executive_summary": "误判 ETCH-02 CH-A",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-A", "confidence": 0.85, "rationale": "r", "evidence_ids": ["STAT-01"]}
            ],
            "cited_evidence_ids": ["STAT-01"],
        },
        trace=[],
        usage={},
    )
    sdb_e2e.submit_review("YMS-PF-UNREL87", decision="rejected", rejection_reason="视觉误判")

    offline_cfg = SimpleNamespace(
        deepseek_api_key="",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="https://example.invalid/v1",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=3,
    )

    async def _run_offline() -> list[dict]:
        out = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=wafer_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=offline_cfg,
            duckdb_store=ddb,
            sqlite_store=sdb_e2e,
        ):
            out.append(ev)
        return out

    evts = asyncio.run(_run_offline())
    done_data = next(e["data"] for e in evts if e["event"] == "done")
    aid_fb = done_data["analysis_id"]
    rep_fb = done_data["report"]

    # Tool-matched verified case (ETCH-03 CH-B) and matching PITFALL-* are surfaced cleanly
    assert c3_id in rep_fb["cited_evidence_ids"]
    assert "PITFALL-PF-MATCH87" in rep_fb["cited_evidence_ids"]
    assert "PITFALL-PF-UNREL87" not in rep_fb["cited_evidence_ids"]
    assert all(
        all(not eid.startswith("PITFALL-") for eid in h["evidence_ids"])
        for h in rep_fb["root_cause_hypotheses"]
    )
    assert "PITFALL-PF-MATCH87" in rep_fb["eight_d_draft"]["d4_root_cause"]
    assert any("PITFALL-PF-MATCH87" in item for item in rep_fb["eight_d_draft"]["d3_containment"])
    assert "PITFALL-PF-MATCH87" in done_data["evidence_catalog"]

    # Read-back via HTTP API, 8D Markdown export, and followup context builder
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb_e2e)
    client = TestClient(app)
    read_fb = client.get(f"/api/yms/analyses/{aid_fb}").json()
    assert read_fb["analysis_id"] == aid_fb
    assert any(t.get("node") == "pitfall_guard" for t in read_fb["trace"])
    assert any(t.get("node") == "fallback_knowledge" for t in read_fb["trace"])

    md_resp = client.get(f"/api/yms/analyses/{aid_fb}/report.md")
    assert md_resp.status_code == 200
    assert "PITFALL-PF-MATCH87" in md_resp.text

    fu_ctx = json.loads(main_mod._build_followup_context(read_fb))
    pf_list = fu_ctx["evidence_trace"].get("rejected_pitfalls") or []
    assert any(p.get("evidence_id") == "PITFALL-PF-MATCH87" for p in pf_list)
    assert all(p.get("evidence_id") != "PITFALL-PF-UNREL87" for p in pf_list)


def test_round92_p1_33_none_wafer_zero_sig_lot_and_builtin_kb_mismatch_isolation(
    tmp_path,
    monkeypatch,
) -> None:
    """Round 92 (YMS-P1-33): prevent none/zero-significant-lot fallback hypotheses & KB pollution,
    and isolate built-in YMS_KNOWLEDGE_DOCS against cross-defect tool/chamber/step token crosstalk."""
    from app.agent.knowledge import clear_knowledge_caches
    from app.agent.verifier import build_deterministic_fallback_report
    from app.vision.onnx_infer import VisionPrediction, WaferOnnxClassifier

    clear_knowledge_caches()

    # 1. Built-in YMS_KNOWLEDGE_DOCS mismatch isolation: tool/chamber/step tokens must not pull unrelated manuals
    for query, defect_type, expected_id in (
        ("Edge-Ring ETCH-03 CH-B", "Edge-Ring", "KB-01"),
        ("Edge-Ring ETCH_MAIN ETCH-03 CH-B", "Edge-Ring", "KB-01"),
        ("Scratch CMP-01 PLATEN-2", "Scratch", "KB-03"),
        ("Edge-Ring SCAN-04 STAGE-1", "Edge-Ring", "KB-01"),
        ("Center CVD-02 CH-A", "Center", "KB-02"),
        ("Center CVD_OXIDE", "Center", "KB-02"),
    ):
        kb_hits = search_knowledge_and_cases(
            query=query,
            defect_type=defect_type,
            sqlite_store=None,
            top_k=6,
            include_pitfalls=False,
        )
        assert [h["evidence_id"] for h in kb_hits] == [expected_id], (
            f"Expected only [{expected_id}] for query={query!r}, defect_type={defect_type!r}, got {[h['evidence_id'] for h in kb_hits]}"
        )

    # Positive/non-regression: intentional cross-defect mechanism query & open step query remain intact
    cross_mech_hits = search_knowledge_and_cases(
        query="划痕 机械手",
        defect_type="Edge-Ring",
        sqlite_store=None,
        top_k=4,
        include_pitfalls=False,
    )
    assert {"KB-01", "KB-03"} <= {h["evidence_id"] for h in cross_mech_hits}

    open_step_hits = search_knowledge_and_cases(
        query="ETCH_MAIN",
        defect_type="",
        sqlite_store=None,
        top_k=4,
        include_pitfalls=False,
    )
    assert len(open_step_hits) == 4

    client = TestClient(app)
    api_kb = client.get(
        "/api/yms/knowledge/search",
        params={"q": "Edge-Ring ETCH-03 CH-B", "defect_type": "Edge-Ring", "top_k": 6},
    )
    assert api_kb.status_code == 200
    api_kb_results = api_kb.json()["results"]
    assert [r["evidence_id"] for r in api_kb_results if r.get("source") == "yms_process_kb"] == ["KB-01"]
    assert api_kb_results[0]["title"] and api_kb_results[0]["mechanism"]

    # 2. Verifier fallback self-consistency on 'none' normal wafer (high-yield & low-yield) and zero-significant-signal lot
    sig_commonality = {
        "lot_id": "LOT-202612-01",
        "suspects": [
            {
                "evidence_id": "STAT-01",
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-03",
                "chamber_id": "CH-B",
                "p_value": 0.0001,
                "p_value_fdr": 0.001,
                "odds_ratio": 20.0,
                "abnormal_coverage": 0.85,
                "yield_delta_pct": -14.5,
                "is_significant": True,
            }
        ],
    }
    routing_ch_b = [{"step_seq": 1, "step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}]
    polluting_kb = [
        {
            "evidence_id": "KB-01",
            "source": "yms_process_kb",
            "mechanism": "Focus Ring 磨损导致边缘环缺陷",
            "recommended_actions": ["更换 Focus Ring"],
        }
    ]
    polluting_pitfalls = [
        {
            "evidence_id": "PITFALL-OLD-92",
            "source": "rejected_pitfall",
            "root_step": "ETCH_MAIN",
            "root_tool": "ETCH-03",
            "root_chamber": "CH-B",
            "rejection_reason": "视觉误判",
            "reviewer_note": "勿误判",
        }
    ]

    for yld_val, expected_sev in ((97.8, "normal"), (88.5, "high")):
        fb_none = build_deterministic_fallback_report(
            wafer_id="LOT-202612-01-W20",
            lot_id="LOT-202612-01",
            final_pattern="NONE",
            is_composite=True,
            yield_pct=yld_val,
            commonality=sig_commonality,
            kb_docs=polluting_kb,
            vlm_result=None,
            fallback_reason="no_deepseek_api_key",
            wafer_routing=routing_ch_b,
            pitfalls=polluting_pitfalls,
        )
        assert fb_none["defect_pattern"] == "none"
        assert fb_none["is_composite"] is False
        assert fb_none["severity"] == expected_sev
        assert fb_none["root_cause_hypotheses"] == []
        assert fb_none["cited_evidence_ids"] == ["ONNX-01"]
        assert "临时 Hold" not in " ".join(fb_none["eight_d_draft"]["d3_containment"])
        assert "出现 none 缺陷" not in fb_none["eight_d_draft"]["d2_problem"]
        assert "Focus Ring" not in fb_none["eight_d_draft"]["d4_root_cause"]
        # Fallback report must strictly pass verify_report with zero contradictions
        parsed_none, errs_none = verify_report(
            fb_none,
            {"ONNX-01", "STAT-01"},
            valid_entities={("ETCH_MAIN", "ETCH-03", "CH-B")},
        )
        assert parsed_none is not None and errs_none == []

    # Zero-significant-signal lot (all suspects have is_significant=False): must NOT fabricate hypotheses or Hold commands
    non_sig_commonality = {
        "lot_id": "LOT-NORMAL-92",
        "suspects": [
            {
                "evidence_id": "STAT-01",
                "step_id": "ETCH_MAIN",
                "tool_id": "ETCH-02",
                "chamber_id": "CH-A",
                "p_value": 0.62,
                "p_value_fdr": 1.0,
                "odds_ratio": 1.1,
                "abnormal_coverage": 0.25,
                "yield_delta_pct": -0.4,
                "is_significant": False,
            }
        ],
    }
    for route_arg in ([{"step_seq": 1, "step_id": "ETCH_MAIN", "tool_id": "ETCH-02", "chamber_id": "CH-A"}], []):
        fb_zerosig = build_deterministic_fallback_report(
            wafer_id="LOT-NORMAL-92-W01",
            lot_id="LOT-NORMAL-92",
            final_pattern="Center",
            is_composite=False,
            yield_pct=86.0,
            commonality=non_sig_commonality,
            kb_docs=[
                {
                    "evidence_id": "KB-02",
                    "source": "yms_process_kb",
                    "mechanism": "中心喷淋头微堵",
                    "recommended_actions": ["检查喷淋头"],
                }
            ],
            vlm_result=None,
            fallback_reason="no_deepseek_api_key",
            wafer_routing=route_arg,
        )
        assert fb_zerosig["root_cause_hypotheses"] == []
        assert "未检测到统计学显著的单一嫌疑腔室" in fb_zerosig["executive_summary"]
        assert "临时 Hold" not in " ".join(fb_zerosig["eight_d_draft"]["d3_containment"])
        assert fb_zerosig["cited_evidence_ids"] == ["ONNX-01", "KB-02"]
        parsed_zs, errs_zs = verify_report(
            fb_zerosig,
            {"ONNX-01", "KB-02", "STAT-01"},
            valid_entities={("ETCH_MAIN", "ETCH-02", "CH-A")},
        )
        assert parsed_zs is not None and errs_zs == []

    # 3. E2E stream_yms_analysis Write -> Read-Back:
    #    (a) 'none' normal wafer with force_deep=True offline fallback -> zero hypotheses, zero KB/pitfall pollution
    #    (b) Zero-significant-signal lot offline fallback -> zero hypotheses, only matching KB-01 (no KB-02/03 crosstalk)
    #    (c) LLM path on 'none' wafer & zero-sig lot -> empty matched_fdc_bridges, reflection retry clears bad 'none' hyp
    db_path = tmp_path / "round92_p1_33.db"
    sdb = YmsSqliteStore(db_path)
    ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    wafer_map = np.asarray(rec["wafer_map"], dtype=np.uint8)

    # Seed an Edge-Ring verified case & rejected pitfall on ETCH-03 CH-B to prove 'none' wafer never pulls them
    sdb.save_analysis(
        analysis_id="YMS-R92-SEED-OK",
        wafer_id="LOT-202612-01-W02",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=79.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "ETCH-03 CH-B 聚焦环磨损",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B", "confidence": 0.94}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
        },
        trace=[],
        usage={},
    )
    sdb.submit_review("YMS-R92-SEED-OK", decision="confirmed")
    sdb.save_analysis(
        analysis_id="YMS-R92-SEED-REJ",
        wafer_id="LOT-202612-01-W03",
        lot_id="LOT-202612-01",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=81.0,
        status="pending_review",
        report={
            "defect_pattern": "Edge-Ring",
            "executive_summary": "误判 ETCH-03 CH-B",
            "root_cause_hypotheses": [
                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B", "confidence": 0.85}
            ],
        },
        trace=[],
        usage={},
    )
    sdb.submit_review("YMS-R92-SEED-REJ", decision="rejected", rejection_reason="证据不足", reviewer_note="先查 FDC")

    pred_box = {
        "pred": VisionPrediction(
            top1_label="none",
            top1_prob=0.94,
            top2_label="Random",
            top2_prob=0.04,
            margin=0.90,
            probabilities={"none": 0.94, "Random": 0.04},
            needs_vlm_review=False,
            vlm_trigger_reasons=[],
            inference_ms=1.0,
            feature_summary={"yield_pct": 97.4, "composite_score": 0.02},
            feature_vector=[0.0] * 28,
        )
    }
    monkeypatch.setattr(WaferOnnxClassifier, "predict", lambda _self, _wm, settings=None: pred_box["pred"])

    offline_cfg = SimpleNamespace(
        deepseek_api_key="",
        deepseek_base_url="https://example.invalid/v1",
        deepseek_model="deepseek-chat",
        vlm_api_key="",
        vlm_base_url="https://example.invalid/v1",
        vlm_model="glm-4v-flash",
        vision_vlm_enabled=False,
        vision_vlm_confidence_threshold=0.78,
        vision_vlm_margin_threshold=0.18,
        onnx_model_path=BASE_DIR / "models" / "wafer_classifier.onnx",
        duckdb_path=BASE_DIR / "data" / "yms_analytics.duckdb",
        sqlite_path=db_path,
        registry_path=BASE_DIR / "config" / "agent_registry.json",
        fdc_base_url="http://127.0.0.1:8001",
        fdc_admin_api_key="",
        max_daily_llm_calls=50,
        max_daily_vlm_calls=50,
        normal_yield_fast_pass_threshold=96.0,
        max_agent_steps=2,
    )

    async def _collect_stream(cfg_obj, wid: str, lid: str) -> list[dict]:
        evts = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=wafer_map,
            wafer_id=wid,
            lot_id=lid,
            force_deep=True,
            settings=cfg_obj,
            duckdb_store=ddb,
            sqlite_store=sdb,
        ):
            evts.append(ev)
        return evts

    # (a) Normal 'none' wafer in abnormal LOT-202612-01 with force_deep=True
    none_evts = asyncio.run(_collect_stream(offline_cfg, rec["wafer_id"], rec["lot_id"]))
    none_done = next(e["data"] for e in none_evts if e["event"] == "done")
    none_rep = none_done["report"]
    assert none_rep["defect_pattern"] == "none"
    assert none_rep["severity"] == "normal"
    assert none_rep["root_cause_hypotheses"] == []
    assert none_rep["cited_evidence_ids"] == ["ONNX-01"]
    assert not any(k.startswith(("KB-", "CASE-", "PITFALL-")) for k in none_done["evidence_catalog"])

    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    read_none = client.get(f"/api/yms/analyses/{none_done['analysis_id']}").json()
    assert read_none["report"]["root_cause_hypotheses"] == []
    assert not any(t.get("node") in {"fallback_knowledge", "pitfall_guard"} for t in read_none["trace"])
    md_none = client.get(f"/api/yms/analyses/{none_done['analysis_id']}/report.md")
    assert md_none.status_code == 200
    assert "正常片（none）" in md_none.text
    assert "临时 Hold" not in md_none.text

    # (b) Edge-Ring wafer on zero-significant-signal lot (with no verified cases in a fresh DB):
    #     must produce 0 hypotheses AND cite ONLY KB-01 (no KB-02/KB-03 built-in KB crosstalk!)
    sdb_clean = YmsSqliteStore(tmp_path / "round92_clean.db")
    pred_box["pred"] = VisionPrediction(
        top1_label="Edge-Ring",
        top1_prob=0.92,
        top2_label="Random",
        top2_prob=0.05,
        margin=0.87,
        probabilities={"Edge-Ring": 0.92, "Random": 0.05},
        needs_vlm_review=False,
        vlm_trigger_reasons=[],
        inference_ms=1.0,
        feature_summary={"yield_pct": 82.0, "composite_score": 0.1},
        feature_vector=[0.1] * 28,
    )
    monkeypatch.setattr(
        graph_mod,
        "run_lot_commonality_analysis",
        lambda _ddb, lot_id, top_k=6: {
            "lot_id": lot_id,
            "total_wafers": 25,
            "abnormal_wafers": 2,
            "normal_wafers": 23,
            "tested_chambers": 8,
            "fdr_method": "benjamini_hochberg",
            "composite_unmasked": False,
            "suspects": [
                {
                    "evidence_id": "STAT-01",
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "p_value": 0.55,
                    "p_value_fdr": 1.0,
                    "odds_ratio": 1.2,
                    "abnormal_coverage": 0.5,
                    "yield_delta_pct": -0.5,
                    "is_significant": False,
                }
            ],
        },
    )
    zs_evts: list[dict] = []

    async def _run_zs():
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=wafer_map,
            wafer_id=rec["wafer_id"],
            lot_id=rec["lot_id"],
            force_deep=True,
            settings=SimpleNamespace(**{**offline_cfg.__dict__, "sqlite_path": tmp_path / "round92_clean.db"}),
            duckdb_store=ddb,
            sqlite_store=sdb_clean,
        ):
            zs_evts.append(ev)

    asyncio.run(_run_zs())
    zs_done = next(e["data"] for e in zs_evts if e["event"] == "done")
    assert zs_done["report"]["root_cause_hypotheses"] == []
    assert zs_done["report"]["cited_evidence_ids"] == ["ONNX-01", "KB-01"]
    assert "未检测到统计学显著的单一嫌疑腔室" in zs_done["report"]["executive_summary"]
    assert "临时 Hold" not in " ".join(zs_done["report"]["eight_d_draft"]["d3_containment"])

    # (c) LLM path on zero-sig lot & 'none' wafer: matched_fdc_bridges=[], reflection retry guides 'none' -> []
    pred_box["pred"] = VisionPrediction(
        top1_label="none",
        top1_prob=0.93,
        top2_label="Random",
        top2_prob=0.05,
        margin=0.88,
        probabilities={"none": 0.93, "Random": 0.05},
        needs_vlm_review=False,
        vlm_trigger_reasons=[],
        inference_ms=1.0,
        feature_summary={"yield_pct": 97.6, "composite_score": 0.01},
        feature_vector=[0.0] * 28,
    )
    llm_cfg = SimpleNamespace(**{**offline_cfg.__dict__, "deepseek_api_key": "test-key"})
    captured_contexts: list[dict] = []
    captured_retry_prompts: list[str] = []
    llm_step = 0

    class _NoneResp:
        def __init__(self, obj: dict) -> None:
            self._obj = obj

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": {"role": "assistant", "content": json.dumps(self._obj, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40},
            }

    class _NoneClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            nonlocal llm_step
            llm_step += 1
            msgs = json["messages"]
            if llm_step == 1:
                ctx_str = msgs[1]["content"].split("\n", 1)[1]
                captured_contexts.append(json_loads_92(ctx_str))
                # Attempt 1 erroneously emits a hypothesis on defect_pattern='none'
                return _NoneResp(
                    {
                        "defect_pattern": "none",
                        "is_composite": False,
                        "severity": "normal",
                        "executive_summary": "误给正常晶圆加了嫌疑腔室",
                        "root_cause_hypotheses": [
                            {
                                "step_id": "ETCH_MAIN",
                                "tool_id": "ETCH-03",
                                "chamber_id": "CH-B",
                                "confidence": 0.7,
                                "rationale": "should be rejected",
                                "evidence_ids": ["STAT-01"],
                            }
                        ],
                        "cited_evidence_ids": ["ONNX-01", "STAT-01"],
                        "eight_d_draft": {
                            "d2_problem": "正常晶圆",
                            "d3_containment": ["无需围堵"],
                            "d4_root_cause": "无缺陷",
                            "d5_corrective_actions": ["保持监控"],
                            "d6_verification": ["常规 SPC"],
                        },
                    }
                )
            captured_retry_prompts.append(str(msgs[-1]["content"]))
            return _NoneResp(
                {
                    "defect_pattern": "none",
                    "is_composite": False,
                    "severity": "normal",
                    "executive_summary": "正常晶圆（none），无空间缺陷，不输出嫌疑腔室假设。",
                    "root_cause_hypotheses": [],
                    "cited_evidence_ids": ["ONNX-01"],
                    "eight_d_draft": {
                        "d2_problem": "正常晶圆",
                        "d3_containment": ["正常放行"],
                        "d4_root_cause": "无空间缺陷模式",
                        "d5_corrective_actions": ["保持当前基线"],
                        "d6_verification": ["常规 SPC 抽检"],
                    },
                }
            )

    def json_loads_92(s: str) -> dict:
        return json.loads(s)

    monkeypatch.setattr(httpx, "AsyncClient", _NoneClient)
    llm_evts = asyncio.run(_collect_stream(llm_cfg, rec["wafer_id"], rec["lot_id"]))
    assert captured_contexts and captured_contexts[0]["matched_fdc_bridges"] == []
    assert captured_contexts[0]["rejected_pitfalls"] == []
    assert captured_retry_prompts and "defect_pattern='none'" in captured_retry_prompts[0]
    assert "[]" in captured_retry_prompts[0]
    llm_done = next(e["data"] for e in llm_evts if e["event"] == "done")
    assert llm_done["report"]["generation_mode"] == "deepseek_verified:deepseek-chat"
    assert llm_done["report"]["root_cause_hypotheses"] == []








