from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sqlite3

import duckdb
from fastapi.testclient import TestClient
import pytest

from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import BASE_DIR, get_settings
from app.db.sqlite_store import YmsSqliteStore
import app.main as main_mod
from app.main import app


def _create_wafers_duckdb(db_path: Path, rows: list[tuple[str, str, float, str, bool, str]]) -> None:
    conn = duckdb.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE wafers (
            wafer_id VARCHAR PRIMARY KEY,
            lot_id VARCHAR,
            slot_no INTEGER,
            product_code VARCHAR,
            yield_pct DOUBLE,
            total_dies INTEGER,
            fail_dies INTEGER,
            is_abnormal BOOLEAN,
            true_pattern VARCHAR,
            is_composite BOOLEAN,
            created_date VARCHAR,
            wafer_map_json VARCHAR,
            feature_vec_json VARCHAR
        );
        CREATE VIEW v_wafer_summary AS
        SELECT wafer_id, lot_id, slot_no, product_code, yield_pct, total_dies, fail_dies,
               is_abnormal, true_pattern, is_composite, created_date FROM wafers;
        """
    )
    if rows:
        full_rows = [
            (wid, lid, idx + 1, "PROD-A", yld, 700, 50, abn, pat, False, "2026-12-24", "[]", vec_json)
            for idx, (wid, lid, yld, pat, abn, vec_json) in enumerate(rows)
        ]
        conn.executemany("INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", full_rows)
    conn.close()


def test_duckdb_feature_matrix_cache_hits_and_invalidation(tmp_path: Path, monkeypatch) -> None:
    YmsDuckDBStore.clear_feature_cache()
    db_path = tmp_path / "cached_wafers.duckdb"
    _create_wafers_duckdb(
        db_path,
        [
            ("W-01", "LOT-A", 82.5, "Edge-Ring", True, json.dumps([1.0, 0.0, 0.0, 0.0])),
            ("W-02", "LOT-A", 97.1, "none", False, json.dumps([0.0, 1.0, 0.0, 0.0])),
            ("W-BAD-JSON", "LOT-A", 80.0, "Scratch", True, "{bad-json"),
            ("W-ZERO", "LOT-A", 80.0, "Scratch", True, json.dumps([0.0, 0.0, 0.0, 0.0])),
            ("W-NAN", "LOT-A", 80.0, "Scratch", True, json.dumps([float("nan"), 1.0, 0.0, 0.0])),
            ("W-DIM2", "LOT-A", 91.0, "Center", True, json.dumps([1.0, 0.0])),
        ],
    )

    store = YmsDuckDBStore(db_path)
    orig_connect = store._connect
    connect_calls = 0

    def _counting_connect():
        nonlocal connect_calls
        connect_calls += 1
        return orig_connect()

    monkeypatch.setattr(store, "_connect", _counting_connect)

    # 1. Happy path: cold cache reads DuckDB once, subsequent queries hit in-process matrix cache
    first = store.find_similar_wafers([0.9, 0.1, 0.0, 0.0], exclude_wafer_id="W-02", top_k=5)
    second = store.find_similar_wafers([0.9, 0.1, 0.0, 0.0], exclude_wafer_id="W-02", top_k=5)
    assert connect_calls == 1
    assert len(first) == 1
    assert first[0]["wafer_id"] == "W-01"
    assert first[0]["similarity"] > 0.99
    assert second == first

    # Mutating returned dict must not pollute cached metadata
    first[0]["wafer_id"] = "MUTATED"
    third = store.find_similar_wafers([0.9, 0.1, 0.0, 0.0], exclude_wafer_id="W-02", top_k=5)
    assert third[0]["wafer_id"] == "W-01"
    assert connect_calls == 1

    # Dimension bucketing works cleanly for 2D vector without triggering DuckDB reload
    dim2 = store.find_similar_wafers([1.0, 0.0], top_k=3)
    assert [m["wafer_id"] for m in dim2] == ["W-DIM2"]
    assert connect_calls == 1

    # 2. Cache invalidation when DuckDB file is updated on disk
    conn = duckdb.connect(str(db_path))
    conn.execute(
        "INSERT INTO wafers VALUES ('W-03', 'LOT-A', 7, 'PROD-A', 79.0, 700, 140, TRUE, 'Edge-Ring', FALSE, '2026-12-24', '[]', ?)",
        [json.dumps([0.99, 0.01, 0.0, 0.0])],
    )
    conn.close()

    after_update = store.find_similar_wafers([1.0, 0.0, 0.0, 0.0], top_k=5)
    assert connect_calls == 2
    assert after_update[0]["wafer_id"] == "W-01"
    assert after_update[1]["wafer_id"] == "W-03"


def test_duckdb_feature_cache_boundaries_concurrency_and_eviction(tmp_path: Path) -> None:
    YmsDuckDBStore.clear_feature_cache()

    # Empty table returns [] cleanly
    empty_db = tmp_path / "empty_wafers.duckdb"
    _create_wafers_duckdb(empty_db, [])
    empty_store = YmsDuckDBStore(empty_db)
    assert empty_store.find_similar_wafers([1.0, 0.0, 0.0]) == []

    # Missing file raises FileNotFoundError
    missing_store = YmsDuckDBStore(tmp_path / "does_not_exist.duckdb")
    with pytest.raises(FileNotFoundError):
        missing_store.find_similar_wafers([1.0, 0.0, 0.0])

    # Negative inputs never crash or poison cache
    real_store = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    rec = real_store.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    for bad_k in (0, -2, "abc", None):
        assert real_store.find_similar_wafers(rec["feature_vec"], top_k=bad_k) == []  # type: ignore[arg-type]
    for bad_vec in (None, [], [[1.0, 2.0]], [0.0] * 28, [float("inf")] * 28):
        assert real_store.find_similar_wafers(bad_vec) == []  # type: ignore[arg-type]

    # Concurrent cold-cache lookups on real seeded DuckDB produce identical deterministic results
    YmsDuckDBStore.clear_feature_cache()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _i: real_store.find_similar_wafers(
                    rec["feature_vec"],
                    exclude_wafer_id=rec["wafer_id"],
                    top_k=5,
                ),
                range(12),
            )
        )
    assert all(r == results[0] and len(r) == 5 for r in results)
    assert all(m["wafer_id"] != rec["wafer_id"] for m in results[0])

    # Bounded LRU cache size never exceeds _MAX_FEATURE_CACHE_ENTRIES
    YmsDuckDBStore.clear_feature_cache()
    for idx in range(YmsDuckDBStore._MAX_FEATURE_CACHE_ENTRIES + 4):
        p = tmp_path / f"evict_{idx}.duckdb"
        _create_wafers_duckdb(p, [(f"W-{idx}", "LOT-E", 95.0, "none", False, json.dumps([1.0, 0.0]))])
        res = YmsDuckDBStore(p).find_similar_wafers([1.0, 0.0], top_k=1)
        assert res[0]["wafer_id"] == f"W-{idx}"
    assert len(YmsDuckDBStore._FEATURE_MATRIX_CACHE) <= YmsDuckDBStore._MAX_FEATURE_CACHE_ENTRIES


def test_sqlite_case_counts_sql_aggregation_and_api_write_readback(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "cases_count.db"
    sdb = YmsSqliteStore(db_path)
    cfg = replace(get_settings(), sqlite_path=db_path)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)

    client = TestClient(app)

    # 1. Empty boundary
    empty_resp = client.get("/api/yms/cases?status=all")
    assert empty_resp.status_code == 200
    assert empty_resp.json() == {"cases": [], "active_count": 0, "revoked_count": 0}

    # 2. Scale boundary > 200 cases: SQL COUNT must not cap at old limit=200
    with sqlite3.connect(str(db_path)) as conn:
        bulk_rows = []
        for i in range(205):
            bulk_rows.append(
                (
                    f"CASE-A-{i:03d}",
                    f"YMS-A-{i:03d}",
                    "Edge-Ring",
                    "ETCH_MAIN",
                    "ETCH-03",
                    "CH-B",
                    "summary",
                    "action",
                    "active" if i < 204 else "",  # blank legacy status also counts as active
                    None,
                    None,
                    1,
                    f"2026-12-24T00:{i // 60:02d}:{i % 60:02d}+00:00",
                )
            )
        for j in range(3):
            bulk_rows.append(
                (
                    f"CASE-R-{j:03d}",
                    f"YMS-R-{j:03d}",
                    "Scratch",
                    "CMP_POLISH",
                    "CMP-01",
                    "PLATEN-2",
                    "summary",
                    "action",
                    "revoked",
                    "旧结论",
                    "2026-12-24T01:00:00+00:00",
                    1,
                    f"2026-12-24T01:00:0{j}+00:00",
                )
            )
        conn.executemany(
            """
            INSERT INTO verified_cases (
                case_id, analysis_id, defect_pattern, root_step, root_tool, root_chamber,
                summary, corrective_action, status, revoked_reason, revoked_at, hit_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            bulk_rows,
        )

    counts = sdb.get_verified_case_counts()
    assert counts == {"active_count": 205, "revoked_count": 3}

    # Contract & invalid status fallback: page returns <=50 rows while counts reflect full SQL COUNT
    all_resp = client.get("/api/yms/cases?status=invalid_status")
    assert all_resp.status_code == 200
    body = all_resp.json()
    assert len(body["cases"]) == 50
    assert body["active_count"] == 205
    assert body["revoked_count"] == 3

    rev_resp = client.get("/api/yms/cases?status=revoked")
    assert rev_resp.status_code == 200
    assert len(rev_resp.json()["cases"]) == 3
    assert rev_resp.json()["active_count"] == 205
    assert rev_resp.json()["revoked_count"] == 3

    # 3. Write -> Read-back lifecycle (confirm -> revoke -> restore)
    sdb.save_analysis(
        analysis_id="YMS-NEW-CASE",
        wafer_id="LOT-202612-04-W01",
        lot_id="LOT-202612-04",
        vision_route="onnx_only",
        final_pattern="Donut",
        yield_pct=84.0,
        status="pending_review",
        report={
            "defect_pattern": "Donut",
            "executive_summary": "SCAN-04 STAGE-1 真空漂移",
            "root_cause_hypotheses": [
                {"step_id": "LITHO_DUV", "tool_id": "SCAN-04", "chamber_id": "STAGE-1", "confidence": 0.9}
            ],
            "eight_d_draft": {"d5_corrective_actions": ["点检真空吸盘"]},
        },
        trace=[],
        usage={},
    )
    confirm_resp = client.post("/api/yms/analyses/YMS-NEW-CASE/review", json={"decision": "confirmed"})
    assert confirm_resp.status_code == 200
    new_case_id = confirm_resp.json()["case_id"]
    assert new_case_id

    after_confirm = client.get("/api/yms/cases?status=all").json()
    assert after_confirm["active_count"] == 206
    assert after_confirm["revoked_count"] == 3

    assert client.post(f"/api/yms/cases/{new_case_id}/revoke", json={"reason": "复核撤回"}).status_code == 200
    after_revoke = client.get("/api/yms/cases?status=all").json()
    assert after_revoke["active_count"] == 205
    assert after_revoke["revoked_count"] == 4

    assert client.post(f"/api/yms/cases/{new_case_id}/restore").status_code == 200
    after_restore = client.get("/api/yms/cases?status=all").json()
    assert after_restore["active_count"] == 206
    assert after_restore["revoked_count"] == 3


def test_sqlite_session_deterministic_close_indexes_and_usage_sanitization(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "session_lifecycle.db"
    sdb = YmsSqliteStore(db_path)

    # 1. Verify schema indexes exist
    with sdb._session() as conn:
        idx_names = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
    assert {
        "idx_analyses_status_created",
        "idx_analyses_created",
        "idx_verified_cases_analysis_status",
        "idx_verified_cases_status_hits",
    } <= idx_names

    # 2. Verify _session deterministically closes connection on both normal exit and exception rollback
    orig_connect = sdb._connect
    close_calls = 0

    class _TrackedConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def __enter__(self):
            return self._inner.__enter__()

        def __exit__(self, exc_type, exc_val, exc_tb):
            return self._inner.__exit__(exc_type, exc_val, exc_tb)

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1
            self._inner.close()

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    monkeypatch.setattr(sdb, "_connect", lambda: _TrackedConn(orig_connect()))

    sdb.save_analysis(
        analysis_id="YMS-SESS-1",
        wafer_id="W-1",
        lot_id="LOT-1",
        vision_route="onnx_only",
        final_pattern="Edge-Ring",
        yield_pct=82.5,
        status="pending_review",
        report={"defect_pattern": "Edge-Ring", "executive_summary": "ok"},
        trace=[],
        usage={"total_latency_ms": 120.5, "total_tokens": 50, "prompt_tokens": 30, "completion_tokens": 20},
    )
    assert close_calls == 1
    assert sdb.get_analysis("YMS-SESS-1") is not None
    assert close_calls == 2
    assert len(sdb.list_recent_analyses(limit=5)) == 1
    assert close_calls == 3

    with pytest.raises(RuntimeError):
        with sdb._session() as conn:
            conn.execute("UPDATE analyses SET status = 'confirmed' WHERE analysis_id = 'YMS-SESS-1'")
            raise RuntimeError("force rollback")
    assert close_calls == 4
    # Rolled back and still readable
    assert sdb.get_analysis("YMS-SESS-1")["status"] == "pending_review"
    assert close_calls == 5

    # 3. Resilience against corrupt inner usage_json fields (bool, NaN, negative, string)
    with sdb._session() as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                analysis_id, wafer_id, lot_id, vision_route, final_pattern,
                yield_pct, status, report_json, trace_json, usage_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "YMS-SESS-BAD-USAGE",
                "W-2",
                "LOT-1",
                "onnx_only",
                "Center",
                90.0,
                "pending_review",
                "{}",
                "[]",
                '{"total_latency_ms": -5, "total_tokens": true, "prompt_tokens": "bad", "completion_tokens": -10, "llm_calls": true, "vlm_calls": null}',
                "2026-12-25T00:00:00+00:00",
                "2026-12-25T00:00:00+00:00",
            ),
        )
    obs = sdb.get_observability_summary(trend_limit=10)
    bad_item = next(t for t in obs["recent_trend"] if t["analysis_id"] == "YMS-SESS-BAD-USAGE")
    assert bad_item["total_tokens"] == 0
    assert bad_item["prompt_tokens"] == 0
    assert bad_item["completion_tokens"] == 0
    assert bad_item["llm_calls"] == 0
    assert bad_item["vlm_calls"] == 0


def test_registry_and_benchmarks_mtime_caches_hit_isolate_and_invalidate(tmp_path: Path, monkeypatch) -> None:
    from app.hub import registry as reg_mod

    # 1. Registry mtime-keyed cache: cold read -> hit -> mutation isolation -> file update invalidation
    reg_mod.clear_registry_cache()
    reg_file = tmp_path / "agent_registry.json"
    reg_file.write_text(
        json.dumps({"platform_name": "Fab Hub v1", "agents": [{"id": "yms-agent", "kind": "builtin"}]}),
        encoding="utf-8",
    )

    orig_read_text = Path.read_text
    reg_reads = 0

    def _counting_read_text(self: Path, *args, **kwargs):
        nonlocal reg_reads
        if self == reg_file:
            reg_reads += 1
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _counting_read_text)

    first = reg_mod.load_registry_config(reg_file)
    second = reg_mod.load_registry_config(reg_file)
    assert reg_reads == 1
    assert first["platform_name"] == "Fab Hub v1"
    assert second == first

    # Mutating returned copy must not pollute cached dict
    first["platform_name"] = "MUTATED"
    third = reg_mod.load_registry_config(reg_file)
    assert third["platform_name"] == "Fab Hub v1"
    assert reg_reads == 1

    # Updating file size/content invalidates cache immediately
    reg_file.write_text(
        json.dumps({"platform_name": "Fab Hub v2 Updated", "agents": []}),
        encoding="utf-8",
    )
    updated = reg_mod.load_registry_config(reg_file)
    assert reg_reads == 2
    assert updated["platform_name"] == "Fab Hub v2 Updated"

    # Negative: missing & corrupt files return {} safely without raising
    assert reg_mod.load_registry_config(tmp_path / "missing_registry.json") == {}
    bad_reg = tmp_path / "corrupt_registry.json"
    bad_reg.write_text("{not-json", encoding="utf-8")
    assert reg_mod.load_registry_config(bad_reg) == {}

    # Bounded LRU eviction check
    reg_mod.clear_registry_cache()
    for idx in range(reg_mod._MAX_REGISTRY_CACHE_ENTRIES + 4):
        p = tmp_path / f"reg_{idx}.json"
        p.write_text(json.dumps({"platform_name": f"Hub-{idx}"}), encoding="utf-8")
        assert reg_mod.load_registry_config(p)["platform_name"] == f"Hub-{idx}"
    assert len(reg_mod._REGISTRY_CACHE) <= reg_mod._MAX_REGISTRY_CACHE_ENTRIES

    # 2. Benchmarks report cache: cold read -> hit -> mutation isolation -> invalidation on update + corrupt fallback
    main_mod.clear_benchmarks_cache()
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir()
    vision_path = rep_dir / "eval_vision_ablation.json"
    vision_path.write_text(json.dumps({"accuracy": 0.975}), encoding="utf-8")
    (rep_dir / "eval_e2e.json").write_text("{broken-json", encoding="utf-8")

    bench_reads = 0

    def _counting_bench_read(self: Path, *args, **kwargs):
        nonlocal bench_reads
        if self.parent == rep_dir:
            bench_reads += 1
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _counting_bench_read)

    b1 = main_mod._read_benchmarks_sync(reports_dir=rep_dir)
    b2 = main_mod._read_benchmarks_sync(reports_dir=rep_dir)
    assert bench_reads == 2  # only existing 2 files read on cold pass
    assert b1["vision"] == {"accuracy": 0.975}
    assert b1["e2e"] is None
    assert b1["commonality"] is None
    assert b2 == b1

    # Mutation isolation
    b1["vision"]["accuracy"] = 0.0
    b3 = main_mod._read_benchmarks_sync(reports_dir=rep_dir)
    assert b3["vision"]["accuracy"] == 0.975
    assert bench_reads == 2

    # Adding new report invalidates cache automatically
    (rep_dir / "eval_commonality.json").write_text(json.dumps({"fpr": 0.0, "top1": 1.0}), encoding="utf-8")
    b4 = main_mod._read_benchmarks_sync(reports_dir=rep_dir)
    assert bench_reads == 5  # re-reads 3 existing files
    assert b4["commonality"] == {"fpr": 0.0, "top1": 1.0}

    # Live HTTP route contract check against real reports dir
    main_mod.clear_benchmarks_cache()
    client = TestClient(app)
    resp = client.get("/api/hub/benchmarks")
    assert resp.status_code == 200
    assert set(resp.json().keys()) == {"vision", "commonality", "sql", "e2e", "load_test"}
