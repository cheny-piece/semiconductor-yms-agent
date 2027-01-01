"""Regression tests for YMS isolated DuckDB sandbox fault injection (WM-811K + MixedWM38 + blind isolation)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.analytics import sim_sandbox
from app.main import app


@pytest.fixture(autouse=True)
def _isolate_yms_sim_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox_file = tmp_path / "yms_sim_sandbox_test.duckdb"
    monkeypatch.setattr(sim_sandbox, "get_sim_sandbox_path", lambda cfg=None: sandbox_file)
    yield
    sim_sandbox.reset_sim_sandbox()


def test_yms_sim_inject_blindness_a2a_readback_and_reset() -> None:
    with TestClient(app) as client:
        # 1. Negative path: non LOT-SIM- prefix must be rejected with 422
        r_bad = client.post(
            "/api/yms/sim/inject",
            json={"lot_id": "LOT-202612-99", "mode": "single_root", "pattern": "Edge-Ring"},
        )
        assert r_bad.status_code == 422

        # 2. Happy path: inject a coupled Conflict-A confounder lot into isolated sandbox
        r_inj = client.post(
            "/api/yms/sim/inject",
            json={
                "lot_id": "LOT-SIM-A001",
                "mode": "confounder",
                "pattern": "Scratch",
                "primary_root": ["CMP_POLISH", "CMP-01", "PLATEN-2"],
                "confounder": ["ETCH_MAIN", "ETCH-02", "CH-A"],
                "seed": 123456,
            },
        )
        assert r_inj.status_code == 200, r_inj.text
        inj = r_inj.json()
        assert inj["ok"] is True
        assert inj["lot_id"] == "LOT-SIM-A001"
        assert inj["trigger_wafer_id"] == "LOT-SIM-A001-W01"
        assert inj["wafer_count"] == 25
        assert inj["trigger_wafer_csv"] and inj["lot_routing_csv"]

        # 3. Write -> Read-Back across YMS workbench APIs + strict blindness check
        lots = client.get("/api/yms/lots").json()["lots"]
        assert any(l["lot_id"] == "LOT-SIM-A001" and l.get("is_simulated") for l in lots)

        wafers = client.get("/api/yms/lots/LOT-SIM-A001/wafers").json()["wafers"]
        assert len(wafers) == 25
        # Strict blindness: operational table NEVER leaks ground truth pattern or composite hint
        assert all(w["true_pattern"] == "SIM_UNLABELED" for w in wafers)
        assert all(w["is_composite"] is False for w in wafers)

        detail = client.get("/api/yms/wafers/LOT-SIM-A001-W01").json()
        assert detail["lot_id"] == "LOT-SIM-A001"
        assert len(detail["routing"]) >= 4

        # 4. A2A live endpoint runs real ONNX + Fisher commonality on the sandbox lot
        a2a_r = client.post(
            "/a2a/tasks/stream",
            json={
                "task_id": "t-sim-1",
                "session_id": "s-sim-1",
                "round": 1,
                "parameters": {"lot_id": "LOT-SIM-A001", "wafer_id": "LOT-SIM-A001-W01"},
            },
        )
        assert a2a_r.status_code == 200
        completed = None
        for line in a2a_r.text.splitlines():
            if line.startswith("data:"):
                ev = json.loads(line[5:].strip())
                if ev.get("event") == "completed":
                    completed = ev["artifact"]
        assert completed is not None
        assert completed["lot_id"] == "LOT-SIM-A001"
        assert len(completed.get("suspects") or []) >= 1

        # 5. Boundary: FIFO cap of 5 simulated lots evicts oldest cleanly
        for i in range(2, 7):
            r_more = client.post(
                "/api/yms/sim/inject",
                json={
                    "lot_id": f"LOT-SIM-A00{i}",
                    "mode": "single_root",
                    "pattern": "Edge-Ring",
                    "primary_root": ["ETCH_MAIN", "ETCH-03", "CH-B"],
                    "seed": 123450 + i,
                },
            )
            assert r_more.status_code == 200
        sim_only = [l for l in client.get("/api/yms/lots").json()["lots"] if l.get("is_simulated")]
        assert len(sim_only) == 5
        assert all(l["lot_id"] != "LOT-SIM-A001" for l in sim_only)

        # 6. Atomic reset removes all simulated lots without touching primary DuckDB
        r_rst = client.delete("/api/yms/sim/reset")
        assert r_rst.status_code == 200
        assert r_rst.json()["removed_lots"] == 5
        lots_after = client.get("/api/yms/lots").json()["lots"]
        assert not any(l.get("is_simulated") for l in lots_after)
        assert len(lots_after) >= 1
