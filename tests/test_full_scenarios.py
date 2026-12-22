from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.agent.verifier import build_deterministic_fallback_report, render_8d_markdown, verify_report
from app.analytics.sql_guard import SqlGuardError, validate_and_rewrite_sql
from app.config import Settings, get_settings
from app.db.sqlite_store import YmsSqliteStore
from app.hub.fdc_client import query_fdc_equipment_sync
from app.main import app
from app.vision.features import DEFECT_CLASSES, extract_wafer_features, parse_wafer_csv
from app.vision.onnx_infer import WaferOnnxClassifier
from app.vision.synthetic import generate_synthetic_wafer
from app.vision.vlm_reviewer import review_wafer_with_vlm


# =====================================================================
# Suite A: CSV 解析（正向、边界、负向/跨模块误上传）
# =====================================================================

def test_csv_parse_2d_matrix_and_irregular_rows() -> None:
    csv_text = "0,1,1,0\n1,2,2\n0,1,1,0\n"
    grid = parse_wafer_csv(csv_text)
    assert grid.shape == (3, 4)
    assert int((grid == 2).sum()) == 2
    assert int((grid == 1).sum()) == 5


def test_csv_parse_coordinate_strings_pass_fail() -> None:
    csv_text = "die_x,die_y,status\n10,20,pass\n11,20,fail\n10,21,ok\n11,21,defect\n"
    grid = parse_wafer_csv(csv_text)
    assert grid.shape == (2, 2)
    assert int((grid == 1).sum()) == 2
    assert int((grid == 2).sum()) == 2


@pytest.mark.parametrize(
    "bad_csv, expected_substr",
    [
        ("", "Empty"),
        ("Time,Step,Pressure,RF Pwr,Vat Valve\n10.1,4,1200,500,45\n", "格式不符合要求"),
        ("foo,bar,baz\nabc,def,ghi\n", "格式不符合要求"),
        ("x,y,status\n", "No valid coordinate"),
    ],
)
def test_csv_parse_rejects_malformed_and_fdc_timeseries(bad_csv: str, expected_substr: str) -> None:
    with pytest.raises(ValueError, match=expected_substr):
        parse_wafer_csv(bad_csv)


def test_csv_parse_rejects_oversized_dimension() -> None:
    row = ",".join(["1"] * 130)
    with pytest.raises(ValueError, match="exceed max allowed"):
        parse_wafer_csv(row + "\n" + row)


def test_wafer_features_rejects_all_zero_blank_wafer() -> None:
    with pytest.raises(ValueError, match="zero valid dies"):
        extract_wafer_features(np.zeros((16, 16), dtype=np.uint8))


def test_api_upload_rejects_fdc_csv_with_clean_chinese_422() -> None:
    client = TestClient(app)
    resp = client.post(
        "/api/yms/analyses/stream",
        json={"csv_text": "Time,Step,Pressure,Vat Valve\n11.2,4,1240,55\n"},
    )
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert "格式不符合要求" in detail
    assert "could not convert" not in detail


def test_api_upload_rejects_empty_request_and_oversized_csv() -> None:
    client = TestClient(app)
    r_empty = client.post("/api/yms/analyses/stream", json={})
    assert r_empty.status_code == 400

    big_csv = "1," * (1024 * 1024 + 50)
    r_big = client.post("/api/yms/analyses/stream", json={"csv_text": big_csv})
    assert r_big.status_code == 400


# =====================================================================
# Suite B: 视觉 ONNX 全 9 类、复合门控、VLM 无 Key 降级
# =====================================================================

@pytest.mark.parametrize("pattern", DEFECT_CLASSES)
def test_onnx_predicts_all_9_defect_classes(pattern: str) -> None:
    clf = WaferOnnxClassifier.get_instance()
    rng = np.random.default_rng(42 + DEFECT_CLASSES.index(pattern))
    wm = generate_synthetic_wafer(pattern, rng=rng, size=32)
    pred = clf.predict(wm)
    assert pred.top1_label in DEFECT_CLASSES
    assert len(pred.feature_vector) == 28
    assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=0.02)
    assert pred.inference_ms < 200.0


def test_composite_wafer_triggers_vlm_and_graceful_text_fallback() -> None:
    clf = WaferOnnxClassifier.get_instance()
    rng = np.random.default_rng(2026)
    wm = generate_synthetic_wafer("Edge-Ring", rng=rng, size=32, secondary_pattern="Scratch")
    pred = clf.predict(wm)
    assert pred.needs_vlm_review is True
    assert any("composite_pattern" in r or "low_confidence" in r for r in pred.vlm_trigger_reasons)

    # Disabled VLM should gracefully produce deterministic spatial summary without crashing
    cfg = get_settings()
    no_vlm_cfg = Settings(**{**cfg.__dict__, "vlm_api_key": "", "vision_vlm_enabled": False})
    res = asyncio.run(review_wafer_with_vlm(wm, pred, settings=no_vlm_cfg))
    assert res["route"] == "text_fallback"
    assert res["evidence_id"] == "VLM-01"
    assert "空间统计复核" in res["visual_observation"]


# =====================================================================
# Suite C: SQL 安全沙箱边界与对抗补全
# =====================================================================

@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   ;  ",
        "WITH t AS (SELECT * FROM wafers) SELECT * FROM t",
        "SELECT current_setting('threads') FROM v_wafer_summary",
        "SELECT * FROM main.v_wafer_summary",
        "SELECT * FROM v_wafer_summary WHERE " + "1=1 AND " * 600 + "1=1",
    ],
)
def test_sql_guard_extra_adversarial_and_boundary_cases(bad_sql: str) -> None:
    with pytest.raises(SqlGuardError):
        validate_and_rewrite_sql(bad_sql)


def test_sql_guard_clamps_excessive_limit_to_50() -> None:
    res = validate_and_rewrite_sql("SELECT wafer_id FROM v_wafer_summary LIMIT 9999", max_limit=50)
    assert "LIMIT 50" in res.sql.upper()
    assert res.enforced_limit == 50


# =====================================================================
# Suite D: 写后读闭环（HITL 确认沉淀 / 驳回不污染 / 8D 报告 / 追问 / 404）
# =====================================================================

def test_hitl_confirm_write_then_read_back_and_reject_isolation(tmp_path: Path) -> None:
    sdb = YmsSqliteStore(tmp_path / "test_hitl.db")
    rep = build_deterministic_fallback_report(
        wafer_id="LOT-202612-01-W01",
        lot_id="LOT-202612-01",
        final_pattern="Edge-Ring",
        is_composite=False,
        yield_pct=79.5,
        commonality={
            "suspects": [
                {
                    "evidence_id": "STAT-01",
                    "step_id": "ETCH_MAIN",
                    "tool_id": "ETCH-03",
                    "chamber_id": "CH-B",
                    "p_value": 0.0001,
                    "odds_ratio": 45.0,
                    "abnormal_coverage": 0.91,
                    "yield_delta_pct": -18.5,
                    "is_significant": True,
                }
            ]
        },
        kb_docs=[],
        vlm_result=None,
        fallback_reason="unit_test",
    )

    # Save two analyses: one to confirm, one to reject
    sdb.save_analysis("YMS-CONF01", "W01", "LOT-01", "onnx_only", "Edge-Ring", 79.5, "pending_review", rep, [], {})
    sdb.save_analysis("YMS-REJ01", "W02", "LOT-01", "onnx_only", "Edge-Ring", 80.1, "pending_review", rep, [], {})

    # 1. Confirm -> must write into verified_cases and appear on immediate read-back
    conf_res = sdb.submit_review("YMS-CONF01", "confirmed")
    assert conf_res["status"] == "confirmed"
    assert conf_res["case_id"] is not None

    cases_after_confirm = sdb.list_verified_cases()
    assert len(cases_after_confirm) == 1
    assert cases_after_confirm[0]["case_id"] == conf_res["case_id"]
    assert cases_after_confirm[0]["root_tool"] == "ETCH-03"
    assert cases_after_confirm[0]["root_chamber"] == "CH-B"

    # 2. Reject -> must NOT pollute verified_cases, but persist rejection_reason
    rej_res = sdb.submit_review("YMS-REJ01", "rejected", rejection_reason="视觉误判")
    assert rej_res["status"] == "rejected"
    assert rej_res["case_id"] is None
    assert len(sdb.list_verified_cases()) == 1
    rec_rej = sdb.get_analysis("YMS-REJ01")
    assert rec_rej is not None and rec_rej["rejection_reason"] == "视觉误判"

    # 3. 8D Markdown rendering contract
    rec_conf = sdb.get_analysis("YMS-CONF01")
    assert rec_conf is not None
    md = render_8d_markdown(rec_conf)
    for section in ("# 8D", "D2 / 问题描述", "D3 / 临时围堵", "D4 / 根因分析", "D5 / 永久纠正", "D6 / 效果验证", "STAT-01"):
        assert section in md


def test_api_404_contracts_and_daily_circuit_breaker(tmp_path: Path) -> None:
    client = TestClient(app)
    assert client.get("/api/yms/lots/NO-SUCH-LOT/wafers").status_code == 404
    assert client.get("/api/yms/wafers/NO-SUCH-WAFER").status_code == 404
    assert client.get("/api/yms/analyses/NO-SUCH-ID").status_code == 404
    assert client.get("/api/yms/analyses/NO-SUCH-ID/report.md").status_code == 404
    assert client.post("/api/yms/analyses/NO-SUCH-ID/review", json={"decision": "confirmed"}).status_code == 404

    sdb = YmsSqliteStore(tmp_path / "cb.db")
    assert sdb.check_and_increment_usage("llm", max_limit=2) is True
    assert sdb.check_and_increment_usage("llm", max_limit=2) is True
    assert sdb.check_and_increment_usage("llm", max_limit=2) is False


def test_verifier_rejects_empty_evidence_when_required() -> None:
    no_ev = {
        "defect_pattern": "Center",
        "is_composite": False,
        "severity": "high",
        "executive_summary": "summary",
        "root_cause_hypotheses": [],
        "cited_evidence_ids": [],
        "eight_d_draft": {
            "d2_problem": "p",
            "d3_containment": ["c"],
            "d4_root_cause": "r",
            "d5_corrective_actions": ["a"],
            "d6_verification": ["v"],
        },
    }
    parsed, errors = verify_report(no_ev, {"ONNX-01", "STAT-01"}, require_evidence=True)
    assert parsed is None
    assert any("zero evidence_ids" in e for e in errors)


# =====================================================================
# Suite E: Hub BFF 代理治理（去重 / 波形排序 / 422 兜底 / Favicon / 基准 / Mock FDC 契约）
# =====================================================================

def test_favicon_and_benchmarks_endpoints() -> None:
    client = TestClient(app)
    r_fav = client.get("/favicon.ico")
    assert r_fav.status_code == 200
    assert "image/svg+xml" in r_fav.headers["content-type"]

    r_bench = client.get("/api/hub/benchmarks")
    assert r_bench.status_code == 200
    body = r_bench.json()
    assert set(body.keys()) == {"vision", "commonality", "sql", "e2e", "load_test"}


def test_fdc_bridge_extracts_sparklines_and_chinese_shape_labels() -> None:
    mock_alarms = [{"wafer_id": "l2917", "experiment": "l29", "health_index": 0.0, "top_variable": "Pressure", "subsystem": "vacuum_pressure"}]
    mock_wafer = {
        "wafer_id": "l2917",
        "detection": {"health_index": 0.0},
        "multivariate": {"t2": 27.06, "spe": 646.43, "t2_threshold": 48.0, "spe_threshold": 57.6, "is_mv_anomaly": True},
        "top_contributors": [
            {"variable": "Pressure", "subsystem": "vacuum_pressure", "step": 4, "z_score": 6.61, "shape": "transient_spike", "shape_label": "瞬态尖峰"},
            {"variable": "RF Pwr", "subsystem": "bottom_rf", "step": 4, "z_score": 3.21, "shape": "step_shift", "shape_label": "台阶突变"},
        ],
        "causal_analysis": {
            "likely_upstream_roots": ["vacuum_pressure"],
            "likely_downstream_symptoms": [{"subsystem": "bottom_rf"}],
        },
        "plot_series": {
            "Pressure": [
                {"time": 104.0, "value": 1200.0, "ref": 1190.0, "ref_std": 5.0},
                {"time": 9.7, "value": 1240.0, "ref": 1188.0, "ref_std": 5.0},
            ]
        },
    }

    def _fake_get(url: str, **kwargs: Any) -> MagicMock:
        m = MagicMock()
        m.status_code = 200
        m.raise_for_status = lambda: None
        if url.endswith("/api/alarms"):
            m.json.return_value = mock_alarms
        elif "/api/wafers/" in url:
            m.json.return_value = mock_wafer
        else:
            m.json.return_value = []
        return m

    with patch("app.hub.fdc_client.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__.return_value.get.side_effect = _fake_get
        res = query_fdc_equipment_sync("ETCH_MAIN", "ETCH-03", "CH-B")

    assert res["connected"] is True
    assert res["fdc_wafer_id"] == "l2917"
    assert res["root_cause_sensors"][0]["variable"] == "Pressure"
    assert res["root_cause_sensors"][0]["shape_label"] == "瞬态尖峰"
    assert res["downstream_sensors"][0]["variable"] == "RF Pwr"
    # Sparkline must be time-sorted ascending!
    pts = res["sparklines"][0]["points"]
    assert [p["time"] for p in pts] == [9.7, 104.0]


def test_fdc_bridge_handles_upstream_timeout_gracefully() -> None:
    with patch("app.hub.fdc_client.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__.return_value.get.side_effect = httpx.ReadTimeout("timeout")
        res = query_fdc_equipment_sync("ETCH_MAIN", "ETCH-03", "CH-B")
    assert res["connected"] is False
    assert res["status"] == "fdc_unreachable"


def test_fdc_proxy_deduplicates_alarms_and_sorts_waveforms() -> None:
    client = TestClient(app)

    async def _fake_request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        if "/api/alarms" in url:
            payload = [
                {"wafer_id": "upload:dup.csv", "health_index": 0},
                {"wafer_id": "upload:dup.csv", "health_index": 0},
                {"wafer_id": "l2917", "health_index": 0},
            ]
            return httpx.Response(200, json=payload)
        if "/api/wafers/l2918" in url:
            payload = {
                "wafer_id": "l2918",
                "plot_series": {
                    "Pressure": [
                        {"time": 11.0, "value": 1200},
                        {"time": 104.0, "value": 1210},
                        {"time": 9.7, "value": 1195},
                    ]
                },
            }
            return httpx.Response(200, json=payload)
        if "/api/knowledge/cases" in url:
            assert "q=" in url
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    with patch("app.main.httpx.AsyncClient.request", new=_fake_request):
        r_alarms = client.get("/fdc-proxy/api/alarms")
        assert r_alarms.status_code == 200
        assert [a["wafer_id"] for a in r_alarms.json()] == ["upload:dup.csv", "l2917"]

        r_wafer = client.get("/fdc-proxy/api/wafers/l2918")
        assert r_wafer.status_code == 200
        times = [p["time"] for p in r_wafer.json()["plot_series"]["Pressure"]]
        assert times == [9.7, 11.0, 104.0]

        r_cases = client.get("/fdc-proxy/api/knowledge/cases")
        assert r_cases.status_code == 200
