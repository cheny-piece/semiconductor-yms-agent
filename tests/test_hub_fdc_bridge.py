from __future__ import annotations

from fastapi.testclient import TestClient

from app.hub.fdc_client import query_fdc_equipment_sync, resolve_fdc_bridge_mapping
from app.main import app


def test_fdc_bridge_mapping_honest_not_connected() -> None:
    assert resolve_fdc_bridge_mapping("ETCH_MAIN", "ETCH-03", "CH-B") is not None
    assert resolve_fdc_bridge_mapping("CMP_POLISH", "CMP-01", "PLATEN-2") is None

    res = query_fdc_equipment_sync("CMP_POLISH", "CMP-01", "PLATEN-2")
    assert res["connected"] is False
    assert res["status"] == "not_connected"


def test_hub_agents_endpoint_lists_builtin_external_and_pluggable() -> None:
    client = TestClient(app)
    r = client.get("/api/hub/agents")
    assert r.status_code == 200
    body = r.json()
    ids = {a["id"] for a in body["agents"]}
    assert {"yms-agent", "fdc-agent", "ate-stdf-agent", "ecn-recipe-agent"}.issubset(ids)
    yms = next(a for a in body["agents"] if a["id"] == "yms-agent")
    assert yms["live_status"] == "online"


def test_hub_fdc_diagnostics_endpoint_unmapped_tool() -> None:
    client = TestClient(app)
    r = client.get(
        "/api/hub/fdc/diagnostics",
        params={"step_id": "LITHO_DUV", "tool_id": "SCAN-04", "chamber_id": "STAGE-1"},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "not_connected"
