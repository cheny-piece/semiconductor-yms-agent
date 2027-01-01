"""Tests for YMS A2A AgentCard, 0-Token fast-pass, confounder exclusion, and composite suspects."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import app


def _parse_sse_events(raw_text: str) -> list[dict]:
    events: list[dict] = []
    for block in raw_text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


def test_yms_agent_card_not_swallowed_by_spa() -> None:
    client = TestClient(app)
    resp = client.get("/.well-known/agent.json")
    assert resp.status_code == 200
    assert "application/json" in resp.headers["content-type"]
    card = resp.json()
    assert card["agent_id"] == "yms-agent"
    assert card["protocol_version"] == "a2a-fab-lite-1.0"
    assert card["stage"] == "post_cp_yms"
    assert "confounder_exclusion_reanalysis" in card["capabilities"]
    assert card["endpoints"] == {
        "agent_card": "/.well-known/agent.json",
        "task_stream": "/a2a/tasks/stream",
    }
    assert card["sla_timeout_ms"] == 15000


def test_yms_a2a_normal_zero_token_fast_pass() -> None:
    client = TestClient(app)
    resp = client.post(
        "/a2a/tasks/stream",
        json={
            "task_id": "yms-fast-01",
            "session_id": "sess-fast",
            "round": 1,
            "parameters": {"lot_id": "LOT-202612-06", "wafer_id": "LOT-202612-06-W01"},
        },
    )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    assert [e["event"] for e in events] == ["working", "completed"]
    art = events[-1]["artifact"]
    assert art["agent_id"] == "yms-agent"
    assert art["status"] == "normal"
    assert art["vision_route"] == "onnx_fast_pass"
    assert art["defect_pattern"] == "none"
    assert art["is_composite"] is False
    assert art["suspects"] == []
    assert art["wafer_snapshot"]["rows"] > 0
    assert art["wafer_snapshot"]["cols"] > 0
    assert any(e["evidence_id"] == "YMS:ONNX-01" for e in art["evidence_items"])


def test_yms_a2a_round2_confounder_exclusion_and_sql_wat_evidence() -> None:
    client = TestClient(app)

    # Round 1 on confounder lot LOT-202612-11 -> rank=1 is confounder ETCH-02 / CH-A
    r1 = client.post(
        "/a2a/tasks/stream",
        json={
            "task_id": "yms-conf-r1",
            "session_id": "sess-conf",
            "round": 1,
            "parameters": {"lot_id": "LOT-202612-11", "wafer_id": "LOT-202612-11-W01"},
        },
    )
    assert r1.status_code == 200
    art1 = _parse_sse_events(r1.text)[-1]["artifact"]
    assert art1["status"] == "anomaly"
    assert len(art1["suspects"]) >= 2
    assert art1["suspects"][0]["tool_id"] == "ETCH-02"
    assert art1["suspects"][0]["chamber_id"] == "CH-A"

    # Round 2 excluding falsified confounder ETCH-02 -> switches rank=1 to ETCH-03 / CH-B with YMS:SQL-* WAT/PM note
    r2 = client.post(
        "/a2a/tasks/stream",
        json={
            "task_id": "yms-conf-r2",
            "session_id": "sess-conf",
            "round": 2,
            "parameters": {
                "lot_id": "LOT-202612-11",
                "wafer_id": "LOT-202612-11-W01",
                "exclude_tools": ["ETCH-02"],
                "exclude_chambers": ["ETCH-02:CH-A"],
            },
        },
    )
    assert r2.status_code == 200
    art2 = _parse_sse_events(r2.text)[-1]["artifact"]
    assert art2["status"] == "anomaly"
    top = art2["suspects"][0]
    assert top["rank"] == 1
    assert top["step_id"] == "ETCH_MAIN"
    assert top["tool_id"] == "ETCH-03"
    assert top["chamber_id"] == "CH-B"
    assert top["p_value_fdr"] < 0.005
    assert top["evidence_id"] == "YMS:STAT-01"
    assert top["wat_evidence_id"] == "YMS:SQL-01"
    assert "420.0h" in top["wat_pm_note"] or "edge_cd" in top["wat_pm_note"]

    ev_ids = {e["evidence_id"] for e in art2["evidence_items"]}
    assert {"YMS:ONNX-01", "YMS:STAT-01", "YMS:SQL-01"}.issubset(ev_ids)


def test_yms_a2a_composite_dual_suspects_and_404_boundary() -> None:
    client = TestClient(app)
    comp = client.post(
        "/a2a/tasks/stream",
        json={
            "task_id": "yms-comp-01",
            "session_id": "sess-comp",
            "round": 1,
            "parameters": {"lot_id": "LOT-202612-05", "wafer_id": "LOT-202612-05-W01"},
        },
    )
    assert comp.status_code == 200
    art = _parse_sse_events(comp.text)[-1]["artifact"]
    assert art["is_composite"] is True
    assert art["defect_pattern"] == "Edge-Ring"
    assert art["secondary_pattern"] == "Scratch"
    steps = {s["step_id"] for s in art["suspects"]}
    assert "ETCH_MAIN" in steps and "CMP_POLISH" in steps

    nf = client.post(
        "/a2a/tasks/stream",
        json={"task_id": "yms-404", "parameters": {"lot_id": "LOT-NOT-EXIST"}},
    )
    assert nf.status_code == 404
