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

    # Boundary: empty valid_entities (e.g., CUSTOM_UPLOAD without routing) skips entity check
    parsed_custom, errors_custom = verify_report(
        base_report,
        {"ONNX-01", "STAT-01"},
        valid_entities=set(),
    )
    assert parsed_custom is not None and errors_custom == []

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

    monkeypatch.setattr(graph_mod.httpx, "AsyncClient", _FakeAsyncClient)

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
