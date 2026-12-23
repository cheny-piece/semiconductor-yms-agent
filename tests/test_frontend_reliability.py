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

    # 3. Boundary: all-zero map yields 0%, oversized > maxDim returns null
    all_zero = _run_parse_wafer_csv_local("0,0\n0,0\n")
    assert all_zero == {"waferMap": [[0, 0], [0, 0]], "yieldPct": 0}
    assert _run_parse_wafer_csv_local("1,1,1\n1,1,1\n", max_dim=2) is None

    # 4. Negative / user misoperation: empty, FDC sensor CSV, non-numeric matrix
    assert _run_parse_wafer_csv_local("   \n  ") is None
    assert _run_parse_wafer_csv_local("Time,Pressure,RF Pwr\n1,10.2,300\n") is None
    assert _run_parse_wafer_csv_local("foo,bar\nbaz,qux\n") is None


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
