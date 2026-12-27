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

    # Contract & invalid status fallback: status=all budgets active & revoked independently (<=50 each) so active>50 never masks revoked
    all_resp = client.get("/api/yms/cases?status=invalid_status")
    assert all_resp.status_code == 200
    body = all_resp.json()
    active_rows = [c for c in body["cases"] if (c.get("status") or "active") == "active"]
    revoked_rows = [c for c in body["cases"] if c.get("status") == "revoked"]
    assert len(active_rows) == 50
    assert len(revoked_rows) == 3
    assert len(body["cases"]) == 53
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
        "idx_analyses_created_asc",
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


def test_single_conn_wafer_detail_batch_replay_n_plus_1_and_sqlite_indexes(tmp_path: Path, monkeypatch) -> None:
    from app.agent.bad_case_replay import run_bad_case_replay
    from app.vision.onnx_infer import WaferOnnxClassifier

    # 1. Single-connection wafer detail + routing & batch wafer fetch
    YmsDuckDBStore.clear_caches()
    real_ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    orig_connect = real_ddb._connect
    YmsDuckDBStore.clear_caches()
    ddb_connects = 0

    def _counting_ddb_connect():
        nonlocal ddb_connects
        ddb_connects += 1
        return orig_connect()

    monkeypatch.setattr(real_ddb, "_connect", _counting_ddb_connect)

    detail = real_ddb.get_wafer_detail_with_routing("LOT-202612-01-W01")
    assert detail is not None
    assert detail["wafer_id"] == "LOT-202612-01-W01"
    assert isinstance(detail["routing"], list) and len(detail["routing"]) > 0
    assert ddb_connects == 1

    # Missing wafer returns None in 1 connection
    assert real_ddb.get_wafer_detail_with_routing("NO-SUCH-WAFER") is None
    assert ddb_connects == 2

    # Empty batch makes ZERO connections; multi-wafer batch with duplicates makes 1 connection
    assert real_ddb.get_wafer_records_batch([]) == {}
    assert ddb_connects == 2
    batch = real_ddb.get_wafer_records_batch(
        ["LOT-202612-01-W01", "LOT-202612-01-W01", "LOT-202612-01-W02", "NO-SUCH-WAFER"]
    )
    assert set(batch.keys()) == {"LOT-202612-01-W01", "LOT-202612-01-W02"}
    assert ddb_connects == 3

    # 2. SQLite new composite indexes & bounded memory cache PRAGMA
    sdb = YmsSqliteStore(tmp_path / "perf_replay.db")
    with sdb._session() as conn:
        idx_names = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        cache_sz = int(conn.execute("PRAGMA cache_size").fetchone()[0])
    assert {"idx_analyses_status_updated", "idx_fdc_archive_status_updated"} <= idx_names
    assert cache_sz == -4000

    # 3. Bad-case replay eliminates N+1 DuckDB, ONNX, and SQLite queries
    for idx, (wid, pat) in enumerate(
        [
            ("LOT-202612-01-W01", "Scratch"),
            ("LOT-202612-01-W01", "Center"),
            ("LOT-202612-01-W02", "Donut"),
            ("LOT-202612-01-W02", "Loc"),
            ("MISSING-WAFER-99", "Random"),
        ],
        start=1,
    ):
        aid = f"YMS-N1-{idx}"
        sdb.save_analysis(
            analysis_id=aid,
            wafer_id=wid,
            lot_id="LOT-202612-01",
            vision_route="onnx_only",
            final_pattern=pat,
            yield_pct=81.0,
            status="pending_review",
            report={
                "defect_pattern": pat,
                "executive_summary": f"误判 {pat}",
                "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}],
            },
            trace=[],
            usage={},
        )
        sdb.submit_review(aid, decision="rejected", rejection_reason="视觉误判")

    YmsDuckDBStore.clear_caches()
    ddb_connects = 0
    orig_list_verified = sdb.list_verified_cases
    orig_list_rejected = sdb.list_rejected_bad_cases
    verified_calls = 0
    rejected_calls = 0

    def _count_verified(*args, **kwargs):
        nonlocal verified_calls
        verified_calls += 1
        return orig_list_verified(*args, **kwargs)

    def _count_rejected(*args, **kwargs):
        nonlocal rejected_calls
        rejected_calls += 1
        return orig_list_rejected(*args, **kwargs)

    monkeypatch.setattr(sdb, "list_verified_cases", _count_verified)
    monkeypatch.setattr(sdb, "list_rejected_bad_cases", _count_rejected)

    clf = WaferOnnxClassifier.get_instance(get_settings())
    orig_predict = clf.predict
    predict_calls = 0

    def _count_predict(*args, **kwargs):
        nonlocal predict_calls
        predict_calls += 1
        return orig_predict(*args, **kwargs)

    monkeypatch.setattr(clf, "predict", _count_predict)

    replay = run_bad_case_replay(sdb, real_ddb, get_settings(), limit=20)
    assert replay["total_bad_cases"] == 5
    assert replay["replayed_with_duckdb"] == 4
    assert replay["skipped_missing_wafer"] == 1
    assert replay["pitfall_injected_count"] >= 4
    # 1 DuckDB batch wafer query + 1 lot commonality query = 2 (instead of 5+1=6)
    assert ddb_connects == 2
    # 2 unique wafers -> 2 ONNX predictions (instead of 4)
    assert predict_calls == 2
    # SQLite verified_cases queried once, rejected_bad_cases queried twice (initial list + single pitfall prefetch)
    assert verified_calls == 1
    assert rejected_calls == 2


def test_sse_safe_gzip_cache_headers_bounded_stream_body_and_concurrent_fdc(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    from app.hub import fdc_client

    client = TestClient(app)

    # 1. Large JSON response is GZip-compressed when client accepts gzip
    wafer_resp = client.get("/api/yms/wafers/LOT-202612-01-W01", headers={"Accept-Encoding": "gzip"})
    assert wafer_resp.status_code == 200
    assert wafer_resp.headers.get("content-encoding") == "gzip"
    assert "routing" in wafer_resp.json()

    # 2. Index HTML uses no-cache; hashed /assets/* gets immutable long-lived cache + gzip
    dist_dir = BASE_DIR / "frontend" / "dist"
    if (dist_dir / "index.html").exists():
        root_resp = client.get("/", headers={"Accept-Encoding": "gzip"})
        assert root_resp.status_code == 200
        assert "no-cache" in root_resp.headers.get("cache-control", "")
        js_files = list((dist_dir / "assets").glob("*.js")) if (dist_dir / "assets").exists() else []
        if js_files:
            asset_resp = client.get(f"/assets/{js_files[0].name}", headers={"Accept-Encoding": "gzip"})
            assert asset_resp.status_code == 200
            assert "immutable" in asset_resp.headers.get("cache-control", "")
            assert asset_resp.headers.get("content-encoding") == "gzip"

    # 3. SSE stream MUST bypass GZip even when client sends Accept-Encoding: gzip
    async def _tiny_stream(**_kwargs):
        yield {"event": "stage", "data": {"node": "test", "message": "x" * 700}}

    monkeypatch.setattr(main_mod, "stream_yms_analysis", _tiny_stream)
    with client.stream(
        "POST",
        "/api/yms/analyses/stream",
        json={"wafer_id": "LOT-202612-01-W01"},
        headers={"Accept-Encoding": "gzip"},
    ) as sse_resp:
        assert sse_resp.status_code == 200
        assert sse_resp.headers.get("content-encoding") is None
        sse_body = "".join(sse_resp.iter_text())
    assert "event: stage" in sse_body

    # 4. _read_bounded_body aborts early on oversized chunked stream (no Content-Length) without consuming tail
    chunks_yielded = 0

    class _FakeStreamRequest:
        headers: dict[str, str] = {}

        async def stream(self):
            nonlocal chunks_yielded
            for _ in range(10):
                chunks_yielded += 1
                yield b"A" * 400

    with pytest.raises(main_mod.HTTPException) as exc_info:
        asyncio.run(main_mod._read_bounded_body(_FakeStreamRequest(), max_bytes=1000))  # type: ignore[arg-type]
    assert exc_info.value.status_code == 413
    assert chunks_yielded == 3  # stopped immediately when 3rd chunk pushed total to 1200 > 1000

    # 5. query_fdc_equipment_async runs wafer detail & related cases concurrently and tolerates cases failure
    in_flight = 0
    max_in_flight = 0

    class _MockResp:
        def __init__(self, status_code: int, payload) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

    cases_should_fail = False

    class _ConcurrentAsyncFdcClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None):
            nonlocal in_flight, max_in_flight
            if url.endswith("/api/alarms"):
                return _MockResp(
                    200,
                    [{"wafer_id": "l3120", "experiment": "l31", "chamber_id": "CH-B", "health_index": 30.0}],
                )
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await asyncio.sleep(0.03)
                if url.endswith("/api/wafers/l3120"):
                    return _MockResp(
                        200,
                        {
                            "top_contributors": [{"variable": "Vat Valve", "subsystem": "vacuum_pressure", "z_score": 7.5}],
                            "causal_analysis": {"likely_upstream_roots": ["vacuum_pressure"]},
                            "multivariate": {"t2": 40.0, "spe": 9.0, "is_mv_anomaly": True},
                        },
                    )
                if url.endswith("/api/knowledge/cases"):
                    if cases_should_fail:
                        raise RuntimeError("cases endpoint timeout")
                    return _MockResp(200, [{"chunk_id": "case-l31", "title": "Vat Valve"}])
                raise AssertionError(f"Unexpected URL {url}")
            finally:
                in_flight -= 1

    monkeypatch.setattr(fdc_client.httpx, "AsyncClient", _ConcurrentAsyncFdcClient)
    res_ok = asyncio.run(fdc_client.query_fdc_equipment_async("ETCH_MAIN", "ETCH-02", "CH-B"))
    assert res_ok["status"] == "anomaly_detected"
    assert res_ok["related_cases"][0]["chunk_id"] == "case-l31"
    assert max_in_flight == 2  # confirms /api/wafers/{id} and /api/knowledge/cases overlapped concurrently

    cases_should_fail = True
    res_partial = asyncio.run(fdc_client.query_fdc_equipment_async("ETCH_MAIN", "ETCH-02", "CH-B"))
    assert res_partial["status"] == "anomaly_detected"
    assert res_partial["related_cases"] == []

    # 6. /api/hub/fdc/cases Write -> Read-Back with concurrent upstream + SQLite
    sdb = YmsSqliteStore(tmp_path / "fdc_cases_parallel.db")
    sdb.archive_fdc_case(chunk_id="case-rev-1", title="Revoked Case", subsystem="rf_match", body="body", reason="old")
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)

    class _HubCasesClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, **kwargs):
            return _MockResp(
                200,
                [
                    {"chunk_id": "case-act-1", "title": "Active Case", "subsystem": "vacuum_pressure", "text": "active body"},
                    "non-dict-noise",
                ],
            )

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _HubCasesClient)
    hub_resp = client.get("/api/hub/fdc/cases")
    assert hub_resp.status_code == 200
    hub_data = hub_resp.json()
    assert hub_data["active_count"] == 1 and hub_data["active"][0]["chunk_id"] == "case-act-1"
    assert hub_data["revoked_count"] == 1 and hub_data["revoked"][0]["chunk_id"] == "case-rev-1"


def test_round55_low_mem_onnx_duckdb_metadata_cache_single_conn_commonality_and_sqlite_sessions(
    tmp_path: Path, monkeypatch
) -> None:
    import asyncio
    from app.agent import graph as graph_mod
    from app.analytics.commonality import (
        run_lot_commonality_analysis,
        run_lot_commonality_with_wafer_routing,
    )
    from app.vision.onnx_infer import WaferOnnxClassifier

    # 1. ONNX Runtime low-memory SessionOptions + intact prediction output
    clf = WaferOnnxClassifier.get_instance(get_settings())
    assert clf.session_options.intra_op_num_threads == 1
    assert clf.session_options.inter_op_num_threads == 1
    assert clf.session_options.enable_cpu_mem_arena is False
    assert clf.session_options.enable_mem_pattern is False

    # 2. DuckDB threads=1 + mtime-keyed cache for is_ready / list_lots / list_wafers + invalidation + negative guards
    YmsDuckDBStore.clear_caches()
    db_path = tmp_path / "meta_cache.duckdb"
    _create_wafers_duckdb(
        db_path,
        [
            ("W-A1", "LOT-A", 81.5, "Edge-Ring", True, json.dumps([1.0, 0.0, 0.0, 0.0])),
            ("W-A2", "LOT-A", 97.2, "none", False, json.dumps([0.0, 1.0, 0.0, 0.0])),
        ],
    )
    store = YmsDuckDBStore(db_path)
    with store._connect() as conn:
        threads_setting = int(conn.execute("SELECT current_setting('threads')").fetchone()[0])
    assert threads_setting == 1

    orig_connect = store._connect
    connect_calls = 0

    def _counting_connect():
        nonlocal connect_calls
        connect_calls += 1
        return orig_connect()

    monkeypatch.setattr(store, "_connect", _counting_connect)

    # Cold reads hit DuckDB once each; repeated reads hit in-process caches with zero extra DuckDB connects
    assert store.is_ready() is True
    assert store.is_ready() is True
    assert connect_calls == 1

    lots_1 = store.list_lots()
    lots_2 = store.list_lots()
    assert connect_calls == 2
    assert len(lots_1) == 1 and lots_1[0]["lot_id"] == "LOT-A" and lots_1 == lots_2
    lots_1[0]["lot_id"] = "MUTATED"
    assert store.list_lots()[0]["lot_id"] == "LOT-A"
    assert connect_calls == 2

    wafers_1 = store.list_wafers("LOT-A")
    wafers_2 = store.list_wafers("LOT-A")
    assert connect_calls == 3
    assert [w["wafer_id"] for w in wafers_1] == ["W-A1", "W-A2"] and wafers_1 == wafers_2
    wafers_1[0]["wafer_id"] = "MUTATED"
    assert store.list_wafers("LOT-A")[0]["wafer_id"] == "W-A1"
    assert connect_calls == 3

    # Boundary: unknown lot_id returns [] without polluting or evicting _LOT_WAFERS_CACHE
    cache_keys_before = set(YmsDuckDBStore._LOT_WAFERS_CACHE.keys())
    assert store.list_wafers("NO-SUCH-LOT-999") == []
    assert set(YmsDuckDBStore._LOT_WAFERS_CACHE.keys()) == cache_keys_before

    # Disk update invalidates lots/wafers caches automatically
    conn = duckdb.connect(str(db_path))
    conn.execute(
        "INSERT INTO wafers VALUES ('W-B1', 'LOT-B', 1, 'PROD-B', 96.5, 700, 24, FALSE, 'none', FALSE, '2026-12-26', '[]', ?)",
        [json.dumps([0.0, 0.0, 1.0, 0.0])],
    )
    conn.close()
    lots_after = store.list_lots()
    assert [l["lot_id"] for l in lots_after] == ["LOT-A", "LOT-B"]

    # Negative: missing & corrupt DuckDB never cache ready=True; replacing with valid DB recovers cleanly
    corrupt_path = tmp_path / "corrupt_then_valid.duckdb"
    corrupt_store = YmsDuckDBStore(corrupt_path)
    assert corrupt_store.is_ready() is False
    corrupt_path.write_text("not-a-valid-duckdb-file", encoding="utf-8")
    assert corrupt_store.is_ready() is False
    corrupt_path.unlink()
    _create_wafers_duckdb(corrupt_path, [("W-OK", "LOT-OK", 98.0, "none", False, json.dumps([1.0, 0.0]))])
    assert corrupt_store.is_ready() is True

    # 3. Single-connection commonality + wafer routing parity & stream_yms_analysis integration
    real_ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    expected_comm = run_lot_commonality_analysis(real_ddb, lot_id="LOT-202612-01", top_k=6)
    expected_routing = real_ddb.get_wafer_routing("LOT-202612-01-W01")

    real_orig_connect = real_ddb._connect
    real_connects = 0

    def _counting_real_connect():
        nonlocal real_connects
        real_connects += 1
        return real_orig_connect()

    monkeypatch.setattr(real_ddb, "_connect", _counting_real_connect)
    YmsDuckDBStore.clear_caches()
    merged_comm, merged_routing = run_lot_commonality_with_wafer_routing(
        real_ddb, lot_id="LOT-202612-01", wafer_id="LOT-202612-01-W01", top_k=6
    )
    assert real_connects == 1
    assert merged_comm == expected_comm
    assert merged_routing == expected_routing

    # Verify stream_yms_analysis uses single DuckDB connection for cold commonality + routing
    sdb = YmsSqliteStore(tmp_path / "single_session.db")
    cfg = replace(get_settings(), sqlite_path=sdb.db_path, deepseek_api_key="", vision_vlm_enabled=False)
    rec = real_ddb.get_wafer_record("LOT-202612-01-W01")
    assert rec is not None
    YmsDuckDBStore.clear_caches()
    real_connects = 0

    async def _collect_events():
        evts = []
        async for ev in graph_mod.stream_yms_analysis(
            wafer_map=rec["wafer_map"],
            wafer_id="LOT-202612-01-W01",
            lot_id="LOT-202612-01",
            settings=cfg,
            duckdb_store=real_ddb,
            sqlite_store=sdb,
        ):
            evts.append(ev)
        return evts

    events = asyncio.run(_collect_events())
    done_ev = next(e["data"] for e in events if e["event"] == "done")
    assert done_ev["analysis_id"]
    assert real_connects == 1  # cold commonality + wafer_routing fetched together in 1 DuckDB connection

    # 4. SQLite _connect_autocommit PRAGMA parity + single-session /api/yms/analyses & /api/yms/cases + Write->Read-back
    auto_conn = sdb._connect_autocommit()
    try:
        assert int(auto_conn.execute("PRAGMA cache_size").fetchone()[0]) == -4000
        assert int(auto_conn.execute("PRAGMA synchronous").fetchone()[0]) == 1  # NORMAL
    finally:
        auto_conn.close()

    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _cfg=None: sdb)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)

    orig_sdb_connect = sdb._connect
    sdb_connects = 0

    def _counting_sdb_connect():
        nonlocal sdb_connects
        sdb_connects += 1
        return orig_sdb_connect()

    monkeypatch.setattr(sdb, "_connect", _counting_sdb_connect)
    client = TestClient(app)

    # Confirm the freshly analyzed wafer (Write -> Read-Back) via autocommit transaction
    rev_resp = client.post(f"/api/yms/analyses/{done_ev['analysis_id']}/review", json={"decision": "confirmed"})
    assert rev_resp.status_code == 200
    created_case_id = rev_resp.json()["case_id"]
    assert created_case_id

    sdb_connects = 0
    analyses_resp = client.get("/api/yms/analyses?limit=10")
    assert analyses_resp.status_code == 200
    assert sdb_connects == 1  # single SQLite session for list + summary
    analyses_body = analyses_resp.json()
    assert analyses_body["summary"]["confirmed_count"] == 1
    assert analyses_body["analyses"][0]["analysis_id"] == done_ev["analysis_id"]
    assert analyses_body["analyses"][0]["linked_case_id"] == created_case_id

    sdb_connects = 0
    cases_resp = client.get("/api/yms/cases?status=all")
    assert cases_resp.status_code == 200
    assert sdb_connects == 1  # single SQLite session for cases + counts
    cases_body = cases_resp.json()
    assert cases_body["active_count"] == 1
    assert cases_body["cases"][0]["case_id"] == created_case_id


def _create_wafers_and_routing_duckdb(
    db_path: Path,
    wafers: list[tuple[str, str, int, float, bool, str]],
    routing: list[tuple[str, str, int, str, str, str]],
) -> None:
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
        CREATE TABLE lot_routing (
            lot_id VARCHAR,
            wafer_id VARCHAR,
            step_seq INTEGER,
            step_id VARCHAR,
            tool_id VARCHAR,
            chamber_id VARCHAR,
            recipe_id VARCHAR,
            process_time VARCHAR
        );
        CREATE VIEW v_wafer_summary AS
        SELECT wafer_id, lot_id, slot_no, product_code, yield_pct, total_dies, fail_dies,
               is_abnormal, true_pattern, is_composite, created_date FROM wafers;
        CREATE VIEW v_lot_routing AS SELECT * FROM lot_routing;
        """
    )
    if wafers:
        conn.executemany(
            "INSERT INTO wafers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    wid,
                    lid,
                    slot,
                    "N7_LOGIC_A",
                    yld,
                    600,
                    int(600 * (1 - yld / 100.0)),
                    abn,
                    pat,
                    False,
                    "2026-12-26",
                    json.dumps([[1, 2], [2, 1]]),
                    json.dumps([0.5, 0.25, 0.1]),
                )
                for wid, lid, slot, yld, abn, pat in wafers
            ],
        )
    if routing:
        conn.executemany(
            "INSERT INTO lot_routing VALUES (?,?,?,?,?,?,?,?)",
            [
                (lid, wid, seq, step, tool, ch, "RCP_TEST", "2026-12-26 10:00:00")
                for lid, wid, seq, step, tool, ch in routing
            ],
        )
    conn.close()


def test_round65_p2_16_duckdb_wafer_commonality_caches_and_concurrency(
    tmp_path: Path, monkeypatch
) -> None:
    from app.analytics.commonality import (
        run_lot_commonality_analysis,
        run_lot_commonality_with_wafer_routing,
    )

    YmsDuckDBStore.clear_caches()
    db_path = tmp_path / "p2_16_wafer_comm_cache.duckdb"
    wafers = [
        (f"LOT-C-W{i:02d}", "LOT-C", i, 78.0 if i <= 4 else 98.0, i <= 4, "Edge-Ring" if i <= 4 else "none")
        for i in range(1, 11)
    ]
    routing = [
        ("LOT-C", f"LOT-C-W{i:02d}", 20, "ETCH_MAIN", "ETCH-03", "CH-B" if i <= 4 else "CH-A")
        for i in range(1, 11)
    ]
    _create_wafers_and_routing_duckdb(db_path, wafers, routing)

    store = YmsDuckDBStore(db_path)
    orig_connect = store._connect
    connect_calls = 0

    def _counting_connect():
        nonlocal connect_calls
        connect_calls += 1
        return orig_connect()

    monkeypatch.setattr(store, "_connect", _counting_connect)

    # 1. Happy path + cross-method cache reuse (detail -> record -> routing -> commonality)
    detail_1 = store.get_wafer_detail_with_routing("LOT-C-W01")
    assert detail_1 is not None and connect_calls == 1
    assert detail_1["wafer_id"] == "LOT-C-W01"
    assert len(detail_1["routing"]) == 1

    # Repeated detail, get_wafer_record, and get_wafer_routing all hit warm cache with 0 DuckDB connects
    detail_2 = store.get_wafer_detail_with_routing("LOT-C-W01")
    rec_warm = store.get_wafer_record("LOT-C-W01")
    routing_warm = store.get_wafer_routing("LOT-C-W01")
    assert connect_calls == 1
    assert detail_2 == detail_1
    assert rec_warm is not None and rec_warm["wafer_id"] == "LOT-C-W01" and "routing" not in rec_warm
    assert routing_warm == detail_1["routing"]

    # Mutation isolation: mutating nested wafer_map / feature_vec / routing never pollutes cache
    detail_1["wafer_map"][0][0] = 99
    detail_1["feature_vec"].append(9.9)
    detail_1["routing"][0]["tool_id"] = "MUTATED-TOOL"
    detail_clean = store.get_wafer_detail_with_routing("LOT-C-W01")
    assert detail_clean is not None
    assert detail_clean["wafer_map"][0][0] == 1
    assert detail_clean["feature_vec"] == [0.5, 0.25, 0.1]
    assert detail_clean["routing"][0]["tool_id"] == "ETCH-03"
    assert connect_calls == 1

    # Commonality cold read (1 connect) -> warm hit (0 connects) -> combined helper hits BOTH caches (0 connects)
    comm_1 = run_lot_commonality_analysis(store, lot_id="LOT-C", top_k=6)
    assert connect_calls == 2
    assert comm_1["total_wafers"] == 10 and comm_1["suspects"][0]["chamber_id"] == "CH-B"
    comm_2 = run_lot_commonality_analysis(store, lot_id="LOT-C", top_k=6)
    assert connect_calls == 2 and comm_2 == comm_1

    comm_combo, routing_combo = run_lot_commonality_with_wafer_routing(
        store, lot_id="LOT-C", wafer_id="LOT-C-W01", top_k=6
    )
    assert connect_calls == 2
    assert comm_combo == comm_1
    assert routing_combo == detail_clean["routing"]

    # Mutation isolation on commonality suspects
    comm_1["suspects"][0]["tool_id"] = "MUTATED-COMM"
    comm_3 = run_lot_commonality_analysis(store, lot_id="LOT-C", top_k=6)
    assert comm_3["suspects"][0]["tool_id"] == "ETCH-03"
    assert connect_calls == 2

    # Partial cache hit: second wafer in same lot reuses cached commonality and only fetches its routing in 1 connect
    comm_w2, routing_w2 = run_lot_commonality_with_wafer_routing(
        store, lot_id="LOT-C", wafer_id="LOT-C-W05", top_k=6
    )
    assert connect_calls == 3
    assert comm_w2 == comm_3
    assert routing_w2[0]["chamber_id"] == "CH-A"
    # Second call for W05 now hits both caches (0 extra connects)
    comm_w2_again, routing_w2_again = run_lot_commonality_with_wafer_routing(
        store, lot_id="LOT-C", wafer_id="LOT-C-W05", top_k=6
    )
    assert connect_calls == 3
    assert comm_w2_again == comm_3 and routing_w2_again == routing_w2

    # 2. Boundary: unknown wafer/lot must not pollute or evict caches
    rec_keys_before = set(YmsDuckDBStore._WAFER_RECORD_CACHE.keys())
    rt_keys_before = set(YmsDuckDBStore._WAFER_ROUTING_CACHE.keys())
    comm_keys_before = set(YmsDuckDBStore._LOT_COMMONALITY_CACHE.keys())
    assert store.get_wafer_record("NO-SUCH-WAFER") is None
    assert store.get_wafer_detail_with_routing("NO-SUCH-WAFER") is None
    assert store.get_wafer_routing("NO-SUCH-WAFER") == []
    empty_comm = run_lot_commonality_analysis(store, lot_id="NO-SUCH-LOT", top_k=0)
    assert empty_comm["total_wafers"] == 0 and empty_comm["suspects"] == []
    assert set(YmsDuckDBStore._WAFER_RECORD_CACHE.keys()) == rec_keys_before
    assert set(YmsDuckDBStore._WAFER_ROUTING_CACHE.keys()) == rt_keys_before
    assert set(YmsDuckDBStore._LOT_COMMONALITY_CACHE.keys()) == comm_keys_before

    # 3. Automatic mtime/size cache invalidation when DuckDB changes on disk
    conn = duckdb.connect(str(db_path))
    conn.execute("UPDATE wafers SET yield_pct = 71.25 WHERE wafer_id = 'LOT-C-W01'")
    conn.execute(
        "INSERT INTO wafers VALUES ('LOT-C-W11', 'LOT-C', 11, 'N7_LOGIC_A', 98.5, 600, 9, FALSE, 'none', FALSE, '2026-12-26', '[[1,1]]', '[0.5, 0.25, 0.1]')"
    )
    conn.execute(
        "INSERT INTO lot_routing VALUES ('LOT-C', 'LOT-C-W11', 20, 'ETCH_MAIN', 'ETCH-03', 'CH-A', 'RCP_TEST', '2026-12-26 10:11:00')"
    )
    conn.close()

    refreshed_rec = store.get_wafer_record("LOT-C-W01")
    assert refreshed_rec is not None and refreshed_rec["yield_pct"] == 71.25
    refreshed_comm = run_lot_commonality_analysis(store, lot_id="LOT-C", top_k=6)
    assert refreshed_comm["total_wafers"] == 11

    # 4. Negative: missing DuckDB raises FileNotFoundError and maps to HTTP 503 on API
    missing_store = YmsDuckDBStore(tmp_path / "missing_p2_16.duckdb")
    with pytest.raises(FileNotFoundError):
        missing_store.get_wafer_record("LOT-C-W01")
    with pytest.raises(FileNotFoundError):
        missing_store.get_wafer_detail_with_routing("LOT-C-W01")
    with pytest.raises(FileNotFoundError):
        run_lot_commonality_analysis(missing_store, lot_id="LOT-C", top_k=6)

    # 5. Bounded LRU eviction & thread-safe concurrent access
    YmsDuckDBStore.clear_caches()
    evict_db = tmp_path / "evict_wafer_comm.duckdb"
    many_wafers = [
        (f"LOT-E{i // 2:02d}-W{i:03d}", f"LOT-E{i // 2:02d}", i, 95.0, False, "none")
        for i in range(YmsDuckDBStore._MAX_WAFER_CACHE_ENTRIES + 8)
    ]
    many_routing = [
        (f"LOT-E{i // 2:02d}", f"LOT-E{i // 2:02d}-W{i:03d}", 20, "ETCH_MAIN", "ETCH-03", "CH-A")
        for i in range(YmsDuckDBStore._MAX_WAFER_CACHE_ENTRIES + 8)
    ]
    _create_wafers_and_routing_duckdb(evict_db, many_wafers, many_routing)
    evict_store = YmsDuckDBStore(evict_db)
    for wid, lid, *_ in many_wafers:
        assert evict_store.get_wafer_detail_with_routing(wid) is not None
        assert run_lot_commonality_analysis(evict_store, lot_id=lid, top_k=6)["total_wafers"] > 0
    assert len(YmsDuckDBStore._WAFER_RECORD_CACHE) <= YmsDuckDBStore._MAX_WAFER_CACHE_ENTRIES
    assert len(YmsDuckDBStore._WAFER_ROUTING_CACHE) <= YmsDuckDBStore._MAX_WAFER_CACHE_ENTRIES
    assert len(YmsDuckDBStore._LOT_COMMONALITY_CACHE) <= YmsDuckDBStore._MAX_METADATA_CACHE_ENTRIES

    YmsDuckDBStore.clear_caches()
    real_store = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    with ThreadPoolExecutor(max_workers=8) as pool:
        conc_results = list(
            pool.map(
                lambda _i: (
                    real_store.get_wafer_detail_with_routing("LOT-202612-01-W01"),
                    run_lot_commonality_with_wafer_routing(
                        real_store, lot_id="LOT-202612-01", wafer_id="LOT-202612-01-W01", top_k=6
                    ),
                ),
                range(12),
            )
        )
    assert all(item == conc_results[0] for item in conc_results)
    assert conc_results[0][0] is not None and conc_results[0][1][0]["total_wafers"] > 0

    # 6. End-to-end API contract & Write -> Read-Back closure reusing warm wafer/commonality caches
    sdb = YmsSqliteStore(tmp_path / "p2_16_e2e.db")
    cfg = replace(get_settings(), sqlite_path=sdb.db_path, deepseek_api_key="", vision_vlm_enabled=False)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    monkeypatch.setattr(main_mod.YmsDuckDBStore, "from_settings", lambda _c=None: real_store)

    real_orig_connect = real_store._connect
    api_ddb_connects = 0

    def _count_api_connect():
        nonlocal api_ddb_connects
        api_ddb_connects += 1
        return real_orig_connect()

    monkeypatch.setattr(real_store, "_connect", _count_api_connect)
    client = TestClient(app)

    w_resp = client.get("/api/yms/wafers/LOT-202612-01-W01")
    assert w_resp.status_code == 200
    w_body = w_resp.json()
    assert w_body["wafer_id"] == "LOT-202612-01-W01" and len(w_body["routing"]) > 0
    assert api_ddb_connects == 0  # served directly from warm cache populated above

    with client.stream("POST", "/api/yms/analyses/stream", json={"wafer_id": "LOT-202612-01-W01"}) as sse_resp:
        assert sse_resp.status_code == 200
        raw_sse = "".join(sse_resp.iter_text())
    done_line = [
        line[len("data: ") :]
        for line in raw_sse.splitlines()
        if line.startswith("data: ") and '"analysis_id"' in line and '"report"' in line
    ][-1]
    done_payload = json.loads(done_line)
    aid = done_payload["analysis_id"]
    assert aid and api_ddb_connects == 0  # stream analysis reused warm record + commonality + routing caches

    confirm = client.post(f"/api/yms/analyses/{aid}/review", json={"decision": "confirmed"})
    assert confirm.status_code == 200
    cid = confirm.json()["case_id"]
    assert cid
    readback = client.get("/api/yms/cases?status=all").json()
    assert any(c["case_id"] == cid for c in readback["cases"])


def test_round77_duckdb_batch_tool_history_caches_sqlite_observability_indexes_and_rag_token_cache(
    tmp_path: Path, monkeypatch
) -> None:
    from app.agent import knowledge as kb_mod

    # 1. DuckDB get_wafer_records_batch cache reuse, mutation isolation, invalidation & get_tool_history cache
    YmsDuckDBStore.clear_caches()
    db_path = tmp_path / "r77_batch_tool_hist.duckdb"
    _create_wafers_and_routing_duckdb(
        db_path,
        wafers=[
            ("LOT-R77-W01", "LOT-R77", 1, 79.5, True, "Edge-Ring"),
            ("LOT-R77-W02", "LOT-R77", 2, 98.1, False, "none"),
        ],
        routing=[
            ("LOT-R77", "LOT-R77-W01", 20, "ETCH_MAIN", "ETCH-03", "CH-B"),
            ("LOT-R77", "LOT-R77-W02", 20, "ETCH_MAIN", "ETCH-03", "CH-A"),
        ],
    )
    conn = duckdb.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE tool_history (
            stat_date VARCHAR,
            step_id VARCHAR,
            tool_id VARCHAR,
            chamber_id VARCHAR,
            processed_wafers INTEGER,
            avg_yield_pct DOUBLE,
            rf_hours_since_pm DOUBLE,
            pm_event VARCHAR
        );
        CREATE VIEW v_tool_history AS SELECT * FROM tool_history;
        INSERT INTO tool_history VALUES
            ('2026-12-26', 'ETCH_MAIN', 'ETCH-03', 'CH-B', 120, 81.2, 388.5, 'NONE'),
            ('2026-12-26', 'ETCH_MAIN', 'ETCH-03', 'CH-A', 125, 97.6, 110.0, 'PM_DONE');
        """
    )
    conn.close()

    store = YmsDuckDBStore(db_path)
    orig_connect = store._connect
    connect_calls = 0

    def _counting_connect():
        nonlocal connect_calls
        connect_calls += 1
        return orig_connect()

    monkeypatch.setattr(store, "_connect", _counting_connect)

    # Cold batch populates _WAFER_RECORD_CACHE -> warm batch & single lookups need 0 DuckDB connects
    batch_1 = store.get_wafer_records_batch(["LOT-R77-W01", "LOT-R77-W02", "LOT-R77-W01"])
    assert connect_calls == 1
    assert set(batch_1.keys()) == {"LOT-R77-W01", "LOT-R77-W02"}

    batch_1["LOT-R77-W01"]["wafer_map"][0][0] = 99
    batch_2 = store.get_wafer_records_batch(["LOT-R77-W01", "LOT-R77-W02"])
    rec_1 = store.get_wafer_record("LOT-R77-W01")
    assert connect_calls == 1
    assert batch_2["LOT-R77-W01"]["wafer_map"][0][0] == 1
    assert rec_1 is not None and rec_1["wafer_map"][0][0] == 1

    # Unknown wafer ID never pollutes cache; empty list makes 0 connects
    rec_keys_before = set(YmsDuckDBStore._WAFER_RECORD_CACHE.keys())
    assert store.get_wafer_records_batch([]) == {}
    assert connect_calls == 1
    assert store.get_wafer_records_batch(["NO-SUCH-WAFER"]) == {}
    assert connect_calls == 2
    assert set(YmsDuckDBStore._WAFER_RECORD_CACHE.keys()) == rec_keys_before

    # Tool history: cold 1 connect -> warm 0 connects + mutation isolation + empty/invalid no pollution
    hist_1 = store.get_tool_history("ETCH_MAIN", "ETCH-03")
    assert connect_calls == 3 and len(hist_1) == 2
    hist_1[0]["tool_id"] = "MUTATED"
    hist_2 = store.get_tool_history("ETCH_MAIN", "ETCH-03")
    assert connect_calls == 3 and hist_2[0]["tool_id"] == "ETCH-03"

    hist_keys_before = set(YmsDuckDBStore._TOOL_HISTORY_CACHE.keys())
    assert store.get_tool_history("", "ETCH-03") == []
    assert store.get_tool_history(None, 123) == []  # type: ignore[arg-type]
    assert connect_calls == 3
    assert store.get_tool_history("NO_STEP", "NO_TOOL") == []
    assert connect_calls == 4
    assert set(YmsDuckDBStore._TOOL_HISTORY_CACHE.keys()) == hist_keys_before

    # Disk update invalidates both wafer batch & tool history caches automatically
    conn = duckdb.connect(str(db_path))
    conn.execute("UPDATE wafers SET yield_pct = 74.0 WHERE wafer_id = 'LOT-R77-W01'")
    conn.execute(
        "INSERT INTO tool_history VALUES ('2026-12-27', 'ETCH_MAIN', 'ETCH-03', 'CH-B', 100, 79.0, 412.0, 'PM_REQ')"
    )
    conn.close()

    refreshed_batch = store.get_wafer_records_batch(["LOT-R77-W01"])
    assert refreshed_batch["LOT-R77-W01"]["yield_pct"] == 74.0
    refreshed_hist = store.get_tool_history("ETCH_MAIN", "ETCH-03")
    assert len(refreshed_hist) == 3

    # Negative: missing DuckDB raises FileNotFoundError
    missing_store = YmsDuckDBStore(tmp_path / "missing_r77.duckdb")
    with pytest.raises(FileNotFoundError):
        missing_store.get_wafer_records_batch(["LOT-R77-W01"])
    with pytest.raises(FileNotFoundError):
        missing_store.get_tool_history("ETCH_MAIN", "ETCH-03")

    # Bounded LRU eviction for _TOOL_HISTORY_CACHE
    YmsDuckDBStore.clear_caches()
    conn = duckdb.connect(str(db_path))
    conn.executemany(
        "INSERT INTO tool_history VALUES ('2026-12-27', 'ETCH_MAIN', ?, 'CH-A', 50, 95.0, 100.0, 'NONE')",
        [(f"ETCH-EVICT-{i:03d}",) for i in range(YmsDuckDBStore._MAX_METADATA_CACHE_ENTRIES + 6)],
    )
    conn.close()
    for i in range(YmsDuckDBStore._MAX_METADATA_CACHE_ENTRIES + 6):
        assert len(store.get_tool_history("ETCH_MAIN", f"ETCH-EVICT-{i:03d}")) == 1
    assert len(YmsDuckDBStore._TOOL_HISTORY_CACHE) <= YmsDuckDBStore._MAX_METADATA_CACHE_ENTRIES

    # 2. SQLite covering & reverse-order indexes eliminate TEMP B-TREE in get_observability_summary
    sdb = YmsSqliteStore(tmp_path / "r77_obs_idx.db")
    with sdb._session() as sconn:
        idx_names = {
            r["name"]
            for r in sconn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        assert {"idx_analyses_created_asc", "idx_analyses_vision_route"} <= idx_names

        trend_plan = " | ".join(
            str(r["detail"])
            for r in sconn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT analysis_id, wafer_id, lot_id, vision_route, status, usage_json, created_at
                FROM analyses
                ORDER BY created_at DESC, rowid DESC
                LIMIT 200
                """
            ).fetchall()
        )
        route_plan = " | ".join(
            str(r["detail"])
            for r in sconn.execute(
                "EXPLAIN QUERY PLAN SELECT vision_route, COUNT(*) AS cnt FROM analyses GROUP BY vision_route"
            ).fetchall()
        )
        status_plan = " | ".join(
            str(r["detail"])
            for r in sconn.execute(
                "EXPLAIN QUERY PLAN SELECT status, COUNT(*) AS cnt FROM analyses GROUP BY status"
            ).fetchall()
        )
    assert "TEMP B-TREE" not in trend_plan.upper()
    assert "idx_analyses_created_asc" in trend_plan
    assert "COVERING INDEX idx_analyses_vision_route" in route_plan and "TEMP B-TREE" not in route_plan.upper()
    assert "COVERING INDEX idx_analyses_status_" in status_plan and "TEMP B-TREE" not in status_plan.upper()

    # 3. Knowledge lexical tokenization & defect-parts bounded LRU cache + oversized bypass
    kb_mod.clear_knowledge_caches()
    t1 = kb_mod._tokenize("Edge-Ring ETCH-03 聚焦环磨损", drop_stopwords=True)
    t2 = kb_mod._tokenize("Edge-Ring ETCH-03 聚焦环磨损", drop_stopwords=True)
    assert t1 == t2 and isinstance(t1, frozenset)
    tok_info_1 = kb_mod._tokenize_cached.cache_info()
    assert tok_info_1.hits >= 1 and tok_info_1.misses >= 1

    # Oversized text bypasses LRU cache without increasing currsize
    size_before_big = kb_mod._tokenize_cached.cache_info().currsize
    big_toks = kb_mod._tokenize("聚焦环磨损 " * 500, drop_stopwords=True)
    assert "聚焦环" in big_toks
    assert kb_mod._tokenize_cached.cache_info().currsize == size_before_big

    p1 = kb_mod._parse_defect_parts("Edge-Ring+Scratch")
    p2 = kb_mod._parse_defect_parts("Edge-Ring+Scratch")
    assert p1 == p2 == frozenset({"edge-ring", "scratch"})
    assert kb_mod._parse_defect_parts_cached.cache_info().hits >= 1
    p_size_before = kb_mod._parse_defect_parts_cached.cache_info().currsize
    big_parts = kb_mod._parse_defect_parts("Edge-Ring+" + ("x" * 300))
    assert "edge-ring" in big_parts
    assert kb_mod._parse_defect_parts_cached.cache_info().currsize == p_size_before

    # 4. End-to-end API Write -> Read-Back closure (/api/hub/observability + warm /api/yms/analyses/bad-cases/replay)
    # Seed 2 identical-timestamp rows (including whitespace vision_route & status folding) + 1 valid rejected bad case
    with sdb._session() as sconn:
        sconn.executemany(
            """
            INSERT INTO analyses (
                analysis_id, wafer_id, lot_id, vision_route, final_pattern,
                yield_pct, status, report_json, trace_json, usage_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    "YMS-R77-TIE-1",
                    "LOT-202612-01-W01",
                    "LOT-202612-01",
                    "  ",
                    "Edge-Ring",
                    80.0,
                    "pending_review",
                    json.dumps(
                        {
                            "defect_pattern": "Edge-Ring",
                            "executive_summary": "首条同秒记录",
                            "root_cause_hypotheses": [
                                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    "[]",
                    json.dumps({"total_latency_ms": 110.0, "total_tokens": 50}),
                    "2026-12-27T03:00:00+00:00",
                    "2026-12-27T03:00:00+00:00",
                ),
                (
                    "YMS-R77-TIE-2",
                    "LOT-202612-01-W02",
                    "LOT-202612-01",
                    "",
                    "Scratch",
                    82.0,
                    "pending_review",
                    json.dumps(
                        {
                            "defect_pattern": "Scratch",
                            "executive_summary": "次条同秒记录",
                            "root_cause_hypotheses": [
                                {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    "[]",
                    json.dumps({"total_latency_ms": 120.0, "total_tokens": 60}),
                    "2026-12-27T03:00:00+00:00",
                    "2026-12-27T03:00:00+00:00",
                ),
            ],
        )

    real_ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    YmsDuckDBStore.clear_caches()
    real_orig_connect = real_ddb._connect
    real_ddb_connects = 0

    def _counting_real_connect():
        nonlocal real_ddb_connects
        real_ddb_connects += 1
        return real_orig_connect()

    monkeypatch.setattr(real_ddb, "_connect", _counting_real_connect)
    cfg = replace(get_settings(), sqlite_path=sdb.db_path)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    monkeypatch.setattr(main_mod.YmsDuckDBStore, "from_settings", lambda _c=None: real_ddb)

    client = TestClient(app)

    # Reject both analyses via API, then verify observability read-back (unknown route folding + rowid DESC tie-break)
    assert client.post(
        "/api/yms/analyses/YMS-R77-TIE-1/review",
        json={"decision": "rejected", "rejection_reason": "视觉误判"},
    ).status_code == 200
    assert client.post(
        "/api/yms/analyses/YMS-R77-TIE-2/review",
        json={"decision": "rejected", "rejection_reason": "共性归因偏差"},
    ).status_code == 200

    obs_resp = client.get("/api/hub/observability?trend_limit=10")
    assert obs_resp.status_code == 200
    obs = obs_resp.json()
    assert obs["routing_and_hitl"]["total_analyses"] == 2
    assert obs["routing_and_hitl"]["rejected_count"] == 2
    assert obs["routing_and_hitl"]["vision_route_breakdown"].get("unknown") == 2
    # recent_trend is chronological (oldest -> newest), so TIE-1 precedes TIE-2 on identical created_at
    assert [t["analysis_id"] for t in obs["recent_trend"]] == ["YMS-R77-TIE-1", "YMS-R77-TIE-2"]

    # Replay twice: cold pass uses 2 DuckDB connects (batch + lot commonality); warm second pass uses 0 DuckDB connects
    kb_mod.clear_knowledge_caches()
    r1 = client.get("/api/yms/analyses/bad-cases/replay?limit=20")
    assert r1.status_code == 200
    r1_body = r1.json()
    assert r1_body["total_bad_cases"] == 2 and r1_body["replayed_with_duckdb"] == 2
    assert real_ddb_connects == 2
    hits_after_r1 = kb_mod._tokenize_cached.cache_info().hits

    r2 = client.get("/api/yms/analyses/bad-cases/replay?limit=20")
    assert r2.status_code == 200
    assert r2.json() == r1_body
    assert real_ddb_connects == 2  # zero extra DuckDB connections on warm replay
    assert kb_mod._tokenize_cached.cache_info().hits > hits_after_r1


def test_round84_p2_20_sqlite_union_all_signature_index_and_duckdb_fetchmany(
    tmp_path: Path, monkeypatch
) -> None:
    from app.analytics.sql_guard import SqlGuardError

    # 1. SQLite schema indexes + EXPLAIN QUERY PLAN verification (zero full SCAN on verified_cases / vca)
    sdb = YmsSqliteStore(tmp_path / "r84_perf.db")
    with sdb._session() as conn:
        idx_names = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        assert {"idx_verified_cases_signature", "idx_vca_analysis_case"} <= idx_names

        get_plan = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                f"""
                EXPLAIN QUERY PLAN
                SELECT a.*,
                       {YmsSqliteStore._LINKED_CASE_SUBQUERY} AS linked_case_id
                FROM analyses a
                WHERE a.analysis_id = 'YMS-PLAN-1'
                """
            ).fetchall()
        )
        list_plan = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                f"""
                EXPLAIN QUERY PLAN
                SELECT a.analysis_id,
                       {YmsSqliteStore._LINKED_CASE_SUBQUERY} AS linked_case_id
                FROM analyses a
                ORDER BY a.created_at DESC
                LIMIT 20
                """
            ).fetchall()
        )
        dedup_plan = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT case_id, hit_count, analysis_id FROM verified_cases
                WHERE status = 'active'
                  AND defect_pattern = 'Edge-Ring'
                  AND COALESCE(root_step, '') = 'ETCH_MAIN'
                  AND COALESCE(root_tool, '') = 'ETCH-03'
                  AND COALESCE(root_chamber, '') = 'CH-B'
                ORDER BY created_at DESC LIMIT 1
                """
            ).fetchall()
        )
        restore_dup_plan = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT case_id FROM verified_cases
                WHERE COALESCE(NULLIF(TRIM(status), ''), 'active') = 'active'
                  AND case_id != 'CASE-X'
                  AND defect_pattern = 'Edge-Ring'
                  AND COALESCE(root_step, '') = 'ETCH_MAIN'
                  AND COALESCE(root_tool, '') = 'ETCH-03'
                  AND COALESCE(root_chamber, '') = 'CH-B'
                ORDER BY created_at DESC LIMIT 1
                """
            ).fetchall()
        )
        revoked_targets_plan = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT case_id, analysis_id
                FROM verified_cases
                WHERE status = 'revoked'
                  AND case_id IN (
                      SELECT vc1.case_id FROM verified_cases vc1 WHERE vc1.analysis_id = 'YMS-PLAN-1'
                      UNION ALL
                      SELECT vca.case_id FROM verified_case_analyses vca WHERE vca.analysis_id = 'YMS-PLAN-1'
                  )
                """
            ).fetchall()
        )

    for plan in (get_plan, list_plan, revoked_targets_plan):
        upper = plan.upper()
        assert "SCAN VC" not in upper
        assert "SCAN VERIFIED_CASES" not in upper
        assert "SCAN VCA" not in upper
        assert "IDX_VERIFIED_CASES_ANALYSIS_STATUS" in upper
        assert "IDX_VCA_ANALYSIS_CASE" in upper
    assert "IDX_VERIFIED_CASES_SIGNATURE" in dedup_plan.upper()
    assert "TEMP B-TREE" not in dedup_plan.upper()
    assert "SCAN VERIFIED_CASES" not in dedup_plan.upper()
    assert "IDX_VERIFIED_CASES_SIGNATURE" in restore_dup_plan.upper()
    assert "SCAN VERIFIED_CASES" not in restore_dup_plan.upper()

    # 2. Functional parity + edge cases for linked_case_id (direct owner, vca-only merged, active>revoked, blank status, dangling vca, non-confirmed)
    def _save_ana(aid: str, status: str = "pending_review", pat: str = "Edge-Ring") -> None:
        sdb.save_analysis(
            analysis_id=aid,
            wafer_id="LOT-202612-01-W01",
            lot_id="LOT-202612-01",
            vision_route="onnx_only",
            final_pattern=pat,
            yield_pct=81.0,
            status=status,
            report={
                "defect_pattern": pat,
                "executive_summary": f"summary {aid}",
                "root_cause_hypotheses": [
                    {"step_id": "ETCH_MAIN", "tool_id": "ETCH-03", "chamber_id": "CH-B"}
                ],
                "eight_d_draft": {"d5_corrective_actions": ["更换聚焦环"]},
            },
            trace=[],
            usage={},
        )

    _save_ana("YMS-R84-A1")
    _save_ana("YMS-R84-A2")
    _save_ana("YMS-R84-PEND")
    _save_ana("YMS-R84-FAST", status="fast_pass", pat="none")

    r1 = sdb.submit_review("YMS-R84-A1", decision="confirmed")
    r2 = sdb.submit_review("YMS-R84-A2", decision="confirmed")
    merged_cid = r1["case_id"]
    assert merged_cid and r2["case_id"] == merged_cid and r2["merged"] is True

    # Both merged analyses resolve linked_case_id identically (A1 via vca, A2 via direct owner + vca)
    assert sdb.get_analysis("YMS-R84-A1")["linked_case_id"] == merged_cid
    assert sdb.get_analysis("YMS-R84-A2")["linked_case_id"] == merged_cid
    assert sdb.get_analysis("YMS-R84-PEND")["linked_case_id"] is None
    assert sdb.get_analysis("YMS-R84-FAST")["linked_case_id"] is None

    # Active case takes priority over newer revoked case; dangling vca rows never cause spurious links
    _save_ana("YMS-R84-LEGACY", status="confirmed", pat="Center")
    with sdb._session() as conn:
        conn.execute(
            """
            INSERT INTO verified_cases (
                case_id, analysis_id, defect_pattern, root_step, root_tool, root_chamber,
                summary, corrective_action, status, revoked_reason, revoked_at, hit_count, created_at
            ) VALUES (?, ?, 'Edge-Ring', 'ETCH_MAIN', 'ETCH-03', 'CH-B', 'rev', 'act', 'revoked', 'old', '2026-12-27T11:00:00+00:00', 1, '2099-01-01T00:00:00+00:00')
            """,
            ("CASE-REV-NEWER", "YMS-R84-A1"),
        )
        conn.execute(
            "INSERT INTO verified_case_analyses (case_id, analysis_id, linked_at) VALUES (?, ?, ?)",
            ("CASE-GHOST-MISSING", "YMS-R84-A1", "2026-12-27T11:00:00+00:00"),
        )
        # Blank legacy status case for a separate confirmed analysis counts as active
        conn.execute(
            """
            INSERT INTO verified_cases (
                case_id, analysis_id, defect_pattern, root_step, root_tool, root_chamber,
                summary, corrective_action, status, hit_count, created_at
            ) VALUES ('CASE-LEGACY-BLANK', 'YMS-R84-LEGACY', 'Center', 'LITHO_DUV', 'SCAN-01', 'CH-1', 's', 'a', '  ', 1, '2026-12-27T09:00:00+00:00')
            """
        )

    assert sdb.get_analysis("YMS-R84-A1")["linked_case_id"] == merged_cid
    assert sdb.get_analysis("YMS-R84-LEGACY")["linked_case_id"] == "CASE-LEGACY-BLANK"

    # Write -> Read-Back via FastAPI contract (/api/yms/analyses & /api/yms/analyses/{id})
    cfg = replace(get_settings(), sqlite_path=sdb.db_path)
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)
    client = TestClient(app)

    list_resp = client.get("/api/yms/analyses?limit=20")
    assert list_resp.status_code == 200
    by_id = {row["analysis_id"]: row for row in list_resp.json()["analyses"]}
    assert by_id["YMS-R84-A1"]["linked_case_id"] == merged_cid
    assert by_id["YMS-R84-A2"]["linked_case_id"] == merged_cid
    assert by_id["YMS-R84-LEGACY"]["linked_case_id"] == "CASE-LEGACY-BLANK"
    assert by_id["YMS-R84-PEND"]["linked_case_id"] is None
    assert by_id["YMS-R84-FAST"]["linked_case_id"] is None

    # Rejecting A2 decrements merged case and clears A2 linked_case_id on immediate read-back
    rej_resp = client.post(
        "/api/yms/analyses/YMS-R84-A2/review",
        json={"decision": "rejected", "rejection_reason": "误判"},
    )
    assert rej_resp.status_code == 200
    assert client.get("/api/yms/analyses/YMS-R84-A2").json()["linked_case_id"] is None
    assert client.get("/api/yms/analyses/YMS-R84-A1").json()["linked_case_id"] == merged_cid

    # 3. DuckDB execute_readonly_sql uses fetchmany(safe_max_limit) instead of fetchall()
    real_ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")

    # 3a. Happy path + empty boundary + exact limit on real DuckDB
    res_5 = real_ddb.execute_readonly_sql("SELECT wafer_id, yield_pct FROM v_wafer_summary ORDER BY wafer_id", max_limit=5)
    assert res_5["row_count"] == 5 and len(res_5["rows"]) == 5

    res_2 = real_ddb.execute_readonly_sql("SELECT wafer_id FROM v_wafer_summary LIMIT 2", max_limit=20)
    assert res_2["row_count"] == 2 and len(res_2["rows"]) == 2

    res_empty = real_ddb.execute_readonly_sql(
        "SELECT wafer_id FROM v_wafer_summary WHERE lot_id = 'NO-SUCH-LOT-R84'", max_limit=10
    )
    assert res_empty["row_count"] == 0 and res_empty["rows"] == []

    # 3b. Cursor contract: assert fetchmany(enforced_limit) is called and fetchall() is NEVER called,
    #     even if an underlying cursor holds far more rows than safe_max_limit.
    fetchmany_args: list[int] = []

    class _BoundedCursor:
        description = [("wafer_id",), ("yield_pct",), ("is_abnormal",)]

        def fetchall(self):
            raise AssertionError("execute_readonly_sql must use fetchmany(safe_max_limit), not fetchall()")

        def fetchmany(self, size: int = 1):
            fetchmany_args.append(size)
            all_rows = [(f"W-{i:04d}", 80.0 + i * 0.1, bool(i % 2)) for i in range(500)]
            return all_rows[:size]

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def execute(self, _sql: str):
            return _BoundedCursor()

        def interrupt(self) -> None:
            pass

    mock_ddb = YmsDuckDBStore(BASE_DIR / "data" / "yms_analytics.duckdb")
    monkeypatch.setattr(mock_ddb, "_connect", lambda: _FakeConn())

    bounded_res = mock_ddb.execute_readonly_sql("SELECT wafer_id, yield_pct, is_abnormal FROM v_wafer_summary", max_limit=7)
    assert fetchmany_args == [7]
    assert bounded_res["row_count"] == 7
    assert bounded_res["rows"][0] == {"wafer_id": "W-0000", "yield_pct": 80.0, "is_abnormal": False}
    assert bounded_res["rows"][-1]["wafer_id"] == "W-0006"

    # Explicit smaller SQL LIMIT passes enforced_limit=3 to fetchmany(3)
    bounded_res_3 = mock_ddb.execute_readonly_sql(
        "SELECT wafer_id, yield_pct, is_abnormal FROM v_wafer_summary LIMIT 3", max_limit=25
    )
    assert fetchmany_args == [7, 3]
    assert bounded_res_3["row_count"] == 3

    # Negative: invalid timeout_sec still rejected by SqlGuardError before opening connection
    with pytest.raises(SqlGuardError):
        mock_ddb.execute_readonly_sql("SELECT wafer_id FROM v_wafer_summary", timeout_sec=0)


def test_round90_p0_10_stateless_http_pool_sse_isolation_bounded_proxy_and_thread_offload(
    tmp_path: Path, monkeypatch
) -> None:
    """Round 90 P0-10: stateless CookieJar, dedicated SSE pool, trailing-slash GZip bypass, bounded proxy & thread offload."""
    import asyncio
    import inspect
    import threading
    from types import SimpleNamespace
    import httpx
    from app import http_pool

    # 1. Stateless _NoOpCookieJar + separate standard vs SSE async pools + clean close
    async def _verify_pools() -> None:
        await http_pool.close_shared_async_clients()
        async with http_pool.borrow_async_client(timeout=5.0) as std_view:
            async with http_pool.borrow_async_sse_client(timeout=10.0) as sse_view:
                assert std_view._client is not sse_view._client
                assert isinstance(std_view._client.cookies.jar, http_pool._NoOpCookieJar)
                assert isinstance(sse_view._client.cookies.jar, http_pool._NoOpCookieJar)

                # Attach MockTransport to verify Set-Cookie is NEVER stored or replayed across requests
                seen_cookie_headers: list[str | None] = []

                def _cookie_handler(req: httpx.Request) -> httpx.Response:
                    seen_cookie_headers.append(req.headers.get("cookie"))
                    return httpx.Response(
                        200,
                        headers={"Set-Cookie": f"sid=secret-{len(seen_cookie_headers)}; Path=/; HttpOnly"},
                        json={"ok": True},
                    )

                std_client = httpx.AsyncClient(
                    transport=httpx.MockTransport(_cookie_handler),
                    cookies=http_pool._NoOpCookieJar(),
                )
                try:
                    r1 = await std_client.get("https://upstream.local/a")
                    r2 = await std_client.get("https://upstream.local/b")
                    assert r1.status_code == 200 and r2.status_code == 200
                    assert seen_cookie_headers == [None, None]
                    assert len(std_client.cookies) == 0
                    std_client.cookies.set("manual", "val")
                    assert len(std_client.cookies) == 0
                finally:
                    await std_client.aclose()

        # close_shared_async_clients closes both standard and SSE loop clients
        std_ref = http_pool._LOOP_CLIENTS.get(asyncio.get_running_loop())
        sse_ref = http_pool._LOOP_SSE_CLIENTS.get(asyncio.get_running_loop())
        assert std_ref is not None and sse_ref is not None
        await http_pool.close_shared_async_clients()
        assert std_ref.is_closed and sse_ref.is_closed

    asyncio.run(_verify_pools())

    # Sync pool also uses _NoOpCookieJar and never leaks Set-Cookie across requests
    http_pool.close_shared_sync_client()
    with http_pool.borrow_sync_client(timeout=5.0) as sync_view:
        assert isinstance(sync_view._client.cookies.jar, http_pool._NoOpCookieJar)
    sync_cookies_seen: list[str | None] = []
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: (
                sync_cookies_seen.append(req.headers.get("cookie"))
                or httpx.Response(200, headers={"Set-Cookie": "sync_sid=abc; Path=/"}, text="ok")
            )
        ),
        cookies=http_pool._NoOpCookieJar(),
    ) as sc:
        sc.get("https://upstream.local/1")
        sc.get("https://upstream.local/2")
        assert sync_cookies_seen == [None, None]
        assert len(sc.cookies) == 0
    http_pool.close_shared_sync_client()

    # 2. _iter_body_and_release streams chunks and clears buffer; empty holder yields nothing
    async def _verify_body_release() -> None:
        holder = [b"A" * 100 + b"B" * 50]
        chunks = [c async for c in main_mod._iter_body_and_release(holder, chunk_size=64)]
        assert b"".join(chunks) == b"A" * 100 + b"B" * 50
        assert len(chunks) == 3
        assert holder == []
        empty_chunks = [c async for c in main_mod._iter_body_and_release([])]
        assert empty_chunks == []

    asyncio.run(_verify_body_release())

    # 3. _read_bounded_upstream_bytes stops early on streaming error & rejects oversized non-streaming payloads
    async def _verify_bounded_upstream() -> None:
        chunks_pulled = 0

        class _BigStream:
            headers = {"content-type": "text/plain"}

            async def aiter_bytes(self):
                nonlocal chunks_pulled
                for _ in range(50):
                    chunks_pulled += 1
                    yield b"E" * 1024

        truncated = await main_mod._read_bounded_upstream_bytes(_BigStream(), 2048, truncate=True)
        assert len(truncated) == 2048
        assert chunks_pulled <= 3  # stopped reading early instead of consuming all 50 KB

        # Non-truncated stream exceeding cap raises HTTP 502
        with pytest.raises(main_mod.HTTPException) as exc_info:
            await main_mod._read_bounded_upstream_bytes(_BigStream(), 2048, truncate=False)
        assert exc_info.value.status_code == 502

        # Content-Length header over cap rejects immediately without pulling any chunks
        class _HeaderTooBig:
            headers = {"content-length": "99999999"}

            async def aiter_bytes(self):
                raise AssertionError("should fail on Content-Length before streaming")
                yield b""  # pragma: no cover

        with pytest.raises(main_mod.HTTPException) as cl_exc:
            await main_mod._read_bounded_upstream_bytes(_HeaderTooBig(), 2048, truncate=False)
        assert cl_exc.value.status_code == 502

    asyncio.run(_verify_bounded_upstream())

    # 4. Module-level generator does not close over AnalyzeRequest/csv_text/raw_body
    gen_freevars = set(inspect.getclosurevars(main_mod._make_yms_stream_generator).nonlocals.keys())
    assert gen_freevars == set()

    # 5. Trailing-slash /fdc-proxy/.../stream/ bypasses GZip, error body bounded, JSON hygiene offloaded to thread,
    #    oversized non-streaming response -> 502, and SSE semaphore saturation -> 503 then recovery.
    sdb = YmsSqliteStore(tmp_path / "r90_p0_10.db")
    cfg = replace(
        get_settings(),
        sqlite_path=sdb.db_path,
        deepseek_api_key="",
        vision_vlm_enabled=False,
        fdc_base_url="http://fdc.invalid:8001",
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", lambda _c=None: sdb)

    proxy_mode = "ok"
    err_chunks_iterated = 0

    class _FakeResp:
        def __init__(self, status_code: int, content: bytes, headers: dict[str, str] | None = None) -> None:
            self.status_code = status_code
            self.content = content
            self.headers = headers or {"content-type": "application/json"}

    class _FakeStreamResp:
        def __init__(self, status_code: int = 200) -> None:
            self.status_code = status_code
            self.headers = {"content-type": "text/event-stream"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_bytes(self):
            nonlocal err_chunks_iterated
            if self.status_code >= 400:
                for _ in range(30):
                    err_chunks_iterated += 1
                    yield b"X" * 1024
                return
            yield ('data: {"stage":"done","pad":"' + "Z" * 800 + '"}\n\n').encode("utf-8")

    class _MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def stream(self, method: str, url: str, headers=None, content=None):
            if proxy_mode == "stream_500_huge":
                return _FakeStreamResp(status_code=500)
            return _FakeStreamResp(status_code=200)

        async def request(self, method: str, url: str, headers=None, content=None):
            if proxy_mode == "oversized_resp":
                return _FakeResp(200, b"[" + b"1," * 1000 + b"1]")
            if proxy_mode == "bad_json":
                return _FakeResp(200, b"{not-json", headers={"content-type": "application/json"})
            if "api/wafers/" in url:
                payload = (
                    '{"wafer_id":"l3120","series":[{"time":3.0,"val":NaN},{"time":1.0,"val":2.5}],'
                    '"plot_series":{"RF":[{"time":2.0,"val":1.0},{"time":0.5,"val":0.5}]}}'
                ).encode("utf-8")
                return _FakeResp(
                    200,
                    payload,
                    headers={
                        "content-type": "application/json",
                        "Set-Cookie": "fdc_sess=leakme; Path=/",
                        "Access-Control-Allow-Origin": "https://evil.example",
                    },
                )
            return _FakeResp(200, b'[{"wafer_id":"w1"},{"wafer_id":"w1"},{"wafer_id":"w2"}]')

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _MockAsyncClient)

    # Track thread ID of _sanitize_fdc_proxy_json_bytes to verify it runs off the event loop thread
    orig_sanitize = main_mod._sanitize_fdc_proxy_json_bytes
    sanitize_thread_ids: list[int] = []

    def _spy_sanitize(subpath: str, content: bytes) -> bytes:
        sanitize_thread_ids.append(threading.get_ident())
        return orig_sanitize(subpath, content)

    monkeypatch.setattr(main_mod, "_sanitize_fdc_proxy_json_bytes", _spy_sanitize)

    client = TestClient(app)

    # 5a. Trailing slash /fdc-proxy/api/analyses/stream/ with Accept-Encoding: gzip MUST bypass GZip
    with client.stream(
        "POST",
        "/fdc-proxy/api/analyses/stream/",
        json={"wafer_id": "l3120"},
        headers={"Accept": "*/*", "Accept-Encoding": "gzip"},
    ) as resp_slash:
        assert resp_slash.status_code == 200
        assert resp_slash.headers.get("content-encoding") is None
        body_text = "".join(resp_slash.iter_text())
        assert '"stage":"done"' in body_text

    # 5b. Huge 500 error stream stops reading at 4KB cap and yields clean SSE error event
    proxy_mode = "stream_500_huge"
    err_chunks_iterated = 0
    sse_err = client.post("/fdc-proxy/api/analyses/stream", json={"wafer_id": "l3120"})
    assert sse_err.status_code == 200
    assert '"stage": "error"' in sse_err.text
    assert err_chunks_iterated <= 5  # bounded to 4KB instead of reading all 30KB

    # 5c. Non-streaming FDC hygiene runs off event loop, sorts time, sanitizes NaN, strips Set-Cookie/CORS
    proxy_mode = "ok"
    wafer_resp = client.get("/fdc-proxy/api/wafers/l3120")
    assert wafer_resp.status_code == 200
    assert "set-cookie" not in {k.lower() for k in wafer_resp.headers}
    assert not any(k.lower().startswith("access-control-") for k in wafer_resp.headers)
    wafer_body = wafer_resp.json()
    assert [p["time"] for p in wafer_body["series"]] == [1.0, 3.0]
    assert wafer_body["series"][1]["val"] is None  # NaN sanitized
    assert [p["time"] for p in wafer_body["plot_series"]["RF"]] == [0.5, 2.0]
    assert len(sanitize_thread_ids) == 1

    # Negative: malformed JSON passes through without 500
    proxy_mode = "bad_json"
    bad_json_resp = client.get("/fdc-proxy/api/alarms")
    assert bad_json_resp.status_code == 200
    assert bad_json_resp.text == "{not-json"

    # Negative: oversized non-streaming response returns HTTP 502
    proxy_mode = "oversized_resp"
    monkeypatch.setattr(main_mod, "_MAX_FDC_PROXY_RESPONSE_BYTES", 256)
    too_big = client.get("/fdc-proxy/api/alarms")
    assert too_big.status_code == 502

    # 5d. SSE semaphore saturation returns 503 fast-fail and recovers after release
    monkeypatch.setattr(main_mod, "_get_fdc_sse_semaphore", lambda: asyncio.Semaphore(0))
    assert client.post("/fdc-proxy/api/analyses/stream", json={"wafer_id": "l3120"}).status_code == 503
    monkeypatch.setattr(main_mod, "_get_yms_sse_semaphore", lambda: asyncio.Semaphore(0))
    assert client.post("/api/yms/analyses/stream", json={"wafer_id": "LOT-202612-01-W01"}).status_code == 503

    # 6. Write -> Read-Back closed loop for CSV upload via _make_yms_stream_generator (verifies zero semaphore leak)
    created_sems: list[asyncio.Semaphore] = []

    def _fresh_yms_sem() -> asyncio.Semaphore:
        if not created_sems:
            created_sems.append(asyncio.Semaphore(2))
        return created_sems[0]

    monkeypatch.setattr(main_mod, "_get_yms_sse_semaphore", _fresh_yms_sem)
    csv_rows = []
    for r in range(15):
        row = []
        for c in range(15):
            dist = ((r - 7) ** 2 + (c - 7) ** 2) ** 0.5
            if dist > 7.2:
                row.append("0")
            elif dist >= 5.5:
                row.append("2")
            else:
                row.append("1")
        csv_rows.append(",".join(row))
    csv_text = "\n".join(csv_rows)

    stream_resp = client.post(
        "/api/yms/analyses/stream",
        json={"wafer_id": "R90-CSV-W01", "csv_text": csv_text, "force_deep": True},
        headers={"Accept-Encoding": "gzip"},
    )
    assert stream_resp.status_code == 200
    assert stream_resp.headers.get("content-encoding") is None
    done_aid = ""
    for block in stream_resp.text.split("\n\n"):
        if "event: done" in block:
            for line in block.splitlines():
                if line.startswith("data: "):
                    done_aid = json.loads(line[6:]).get("analysis_id", "")
    assert done_aid
    assert len(created_sems) == 1 and created_sems[0]._value == 2  # semaphore cleanly released after stream completion

    # Read-back persisted analysis via detail + list APIs
    detail_rb = client.get(f"/api/yms/analyses/{done_aid}")
    assert detail_rb.status_code == 200
    assert detail_rb.json()["wafer_id"] == "R90-CSV-W01"
    list_rb = client.get("/api/yms/analyses?limit=10")
    assert list_rb.status_code == 200
    assert any(a["analysis_id"] == done_aid for a in list_rb.json()["analyses"])


def test_round96_p2_24_async_sqlite_offload_backfill_indexes_utc_date_and_duckdb_perf(
    tmp_path: Path, monkeypatch
) -> None:
    """Round 96 P2-24: async SQLite offload, non-N+1 backfill, redundant index cleanup, UTC date, DuckDB negative cache/no-double-clone/argpartition."""
    import ast
    from datetime import datetime as real_datetime, timezone
    import threading
    import numpy as np

    from app.analytics.commonality import run_lot_commonality_with_wafer_routing
    from app.db import sqlite_store as sdb_mod

    # 1. Static AST guard: zero direct YmsSqliteStore.from_settings(...) calls inside async def route bodies in app/main.py
    main_source = (BASE_DIR / "app" / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_source)
    direct_async_sqlite_inits: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        # Only inspect top-level async handlers (skipping nested def helpers intended for asyncio.to_thread)
        stack: list[ast.AST] = list(node.body)
        while stack:
            cur = stack.pop()
            if isinstance(cur, ast.FunctionDef):
                continue  # sync helper passed to asyncio.to_thread
            if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
                if (
                    cur.func.attr == "from_settings"
                    and isinstance(cur.func.value, ast.Name)
                    and cur.func.value.id == "YmsSqliteStore"
                ):
                    direct_async_sqlite_inits.append(node.name)
            stack.extend(ast.iter_child_nodes(cur))
    assert direct_async_sqlite_inits == []

    # 2. SQLite redundant index migration cleanup & EXPLAIN QUERY PLAN verification
    legacy_db = tmp_path / "r96_legacy_indexes.db"
    sdb = YmsSqliteStore(legacy_db)
    # Manually recreate legacy redundant indexes on disk, clear init cache, and re-open to verify migration DROP
    with sqlite3.connect(str(legacy_db)) as raw_conn:
        raw_conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at DESC)")
        raw_conn.execute("CREATE INDEX IF NOT EXISTS idx_vca_analysis_id ON verified_case_analyses(analysis_id)")
        raw_conn.commit()
    with YmsSqliteStore._INIT_LOCK:
        YmsSqliteStore._INITIALIZED_PATHS.discard(legacy_db.resolve())
    sdb = YmsSqliteStore(legacy_db)

    with sdb._session() as conn:
        idx_names = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        assert "idx_analyses_created" not in idx_names
        assert "idx_vca_analysis_id" not in idx_names
        assert {"idx_analyses_created_asc", "idx_vca_analysis_case"} <= idx_names

        recent_plan = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT analysis_id FROM analyses ORDER BY created_at DESC LIMIT 20"
            ).fetchall()
        )
        obs_plan = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT analysis_id FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT 200"
            ).fetchall()
        )
        vca_plan = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT case_id FROM verified_case_analyses WHERE analysis_id = 'YMS-X'"
            ).fetchall()
        )
    assert "idx_analyses_created_asc" in recent_plan and "TEMP B-TREE" not in recent_plan.upper()
    assert "idx_analyses_created_asc" in obs_plan and "TEMP B-TREE" not in obs_plan.upper()
    assert "COVERING INDEX idx_vca_analysis_case" in vca_plan and "SCAN VERIFIED_CASE_ANALYSES" not in vca_plan.upper()

    # 3. _backfill_verified_case_links eliminates N+1 SELECTs & steady-state redundant scans while preserving exact semantics
    backfill_db = tmp_path / "r96_backfill.db"
    bsdb = YmsSqliteStore(backfill_db)
    with bsdb._session() as conn:
        # Seed 25 confirmed analyses + 25 legacy verified_cases without verified_case_analyses rows,
        # plus 1 rejected owner (must NOT link), 1 orphan owner (must link), and 1 extra confirmed analysis matching sig.
        ana_rows = []
        vc_rows = []
        for i in range(25):
            aid = f"YMS-BF-{i:02d}"
            cid = f"CASE-BF-{i:02d}"
            pat = "Edge-Ring"
            tool = f"ETCH-{i:02d}"
            rep_json = json.dumps(
                {
                    "defect_pattern": pat,
                    "executive_summary": f"sum-{i}",
                    "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": tool, "chamber_id": "CH-B"}],
                }
            )
            ana_rows.append(
                (aid, f"W-{i}", "LOT-BF", "onnx_only", pat, 80.0, "confirmed", rep_json, "[]", "{}", "2026-12-26T10:00:00+00:00", "2026-12-26T10:00:00+00:00")
            )
            vc_rows.append(
                (cid, aid, pat, "ETCH_MAIN", tool, "CH-B", f"sum-{i}", "act", "active", 1, "2026-12-26T10:00:00+00:00")
            )
        # Rejected owner case (must NOT backfill into vca)
        ana_rows.append(
            ("YMS-BF-REJ", "W-REJ", "LOT-BF", "onnx_only", "Scratch", 82.0, "rejected", "{}", "[]", "{}", "2026-12-26T10:00:00+00:00", "2026-12-26T10:00:00+00:00")
        )
        vc_rows.append(
            ("CASE-BF-REJ", "YMS-BF-REJ", "Scratch", "CMP", "CMP-01", "P1", "rej", "act", "revoked", 1, "2026-12-26T10:00:00+00:00")
        )
        # Orphan owner (no row in analyses -> must backfill into vca)
        vc_rows.append(
            ("CASE-BF-ORPHAN", "YMS-BF-ORPHAN", "Center", "LITHO", "SCAN-01", "ST-1", "orp", "act", "active", 1, "2026-12-26T10:00:00+00:00")
        )
        # Extra merged confirmed analysis matching CASE-BF-00 signature
        ana_rows.append(
            (
                "YMS-BF-MERGED",
                "W-M",
                "LOT-BF",
                "onnx_only",
                "Edge-Ring",
                79.0,
                "confirmed",
                json.dumps(
                    {
                        "defect_pattern": "Edge-Ring",
                        "executive_summary": "merged",
                        "root_cause_hypotheses": [{"step_id": "ETCH_MAIN", "tool_id": "ETCH-00", "chamber_id": "CH-B"}],
                    }
                ),
                "[]",
                "{}",
                "2026-12-26T11:00:00+00:00",
                "2026-12-26T11:00:00+00:00",
            )
        )
        conn.executemany(
            """
            INSERT INTO analyses (
                analysis_id, wafer_id, lot_id, vision_route, final_pattern,
                yield_pct, status, report_json, trace_json, usage_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ana_rows,
        )
        conn.executemany(
            """
            INSERT INTO verified_cases (
                case_id, analysis_id, defect_pattern, root_step, root_tool, root_chamber,
                summary, corrective_action, status, hit_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            vc_rows,
        )

    cold_sqls: list[str] = []
    with bsdb._session() as conn:
        conn.set_trace_callback(cold_sqls.append)
        bsdb._backfill_verified_case_links(conn)
        conn.set_trace_callback(None)
        links = {
            (str(r["case_id"]), str(r["analysis_id"]))
            for r in conn.execute("SELECT case_id, analysis_id FROM verified_case_analyses").fetchall()
        }

    # All 25 confirmed owners + 1 orphan + 1 signature-merged linked; rejected owner NOT linked
    assert len(links) == 27
    assert ("CASE-BF-00", "YMS-BF-00") in links
    assert ("CASE-BF-00", "YMS-BF-MERGED") in links
    assert ("CASE-BF-ORPHAN", "YMS-BF-ORPHAN") in links
    assert ("CASE-BF-REJ", "YMS-BF-REJ") not in links
    # Cold backfill used single LEFT JOIN on verified_cases + single NOT EXISTS on analyses (zero N+1)
    ana_selects_cold = [s for s in cold_sqls if "FROM analyses" in s]
    assert len(ana_selects_cold) == 1
    assert not any("WHERE analysis_id =" in s for s in cold_sqls)

    # Steady-state re-run does zero owner lookups and zero INSERTs (only 3 fixed index queries)
    warm_sqls: list[str] = []
    with bsdb._session() as conn:
        conn.set_trace_callback(warm_sqls.append)
        bsdb._backfill_verified_case_links(conn)
        conn.set_trace_callback(None)
    assert not any("INSERT" in s.upper() for s in warm_sqls)
    assert len(warm_sqls) == 3

    # 4. UTC date consistency across daily_usage and observability (no local-timezone drift)
    class _FixedUtcDatetime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime(2026, 12, 26, 23, 55, 0, tzinfo=timezone.utc)

    monkeypatch.setattr(sdb_mod, "datetime", _FixedUtcDatetime)
    utc_sdb = YmsSqliteStore(tmp_path / "r96_utc.db")
    assert utc_sdb.check_and_increment_usage("llm", max_limit=10, tokens=120) is True
    utc_sdb.add_tokens(80)
    obs_utc = utc_sdb.get_observability_summary(max_daily_llm_calls=10, max_daily_vlm_calls=5)
    assert obs_utc["daily_quota"]["usage_date"] == "2026-12-26"
    assert obs_utc["daily_quota"]["llm_used"] == 1
    assert obs_utc["daily_quota"]["today_tokens"] == 200
    assert obs_utc["daily_history"][0]["usage_date"] == "2026-12-26"
    monkeypatch.undo()

    # 5. DuckDB empty-routing negative cache, zero cold-miss double cloning, and argpartition Top-K parity
    YmsDuckDBStore.clear_caches()
    ddb_path = tmp_path / "r96_duckdb_perf.duckdb"
    _create_wafers_and_routing_duckdb(
        ddb_path,
        wafers=[
            ("LOT-NR-W01", "LOT-NR", 1, 82.0, True, "Edge-Ring"),
            ("LOT-NR-W02", "LOT-NR", 2, 97.5, False, "none"),
        ],
        routing=[
            # W02 has routing; W01 exists in wafers but has ZERO routing rows
            ("LOT-NR", "LOT-NR-W02", 20, "ETCH_MAIN", "ETCH-03", "CH-A"),
        ],
    )
    store = YmsDuckDBStore(ddb_path)
    orig_connect = store._connect
    ddb_connects = 0

    def _count_ddb_connect():
        nonlocal ddb_connects
        ddb_connects += 1
        return orig_connect()

    monkeypatch.setattr(store, "_connect", _count_ddb_connect)

    orig_clone = YmsDuckDBStore._clone_wafer_record
    clone_calls = 0

    def _count_clone(rec: dict) -> dict:
        nonlocal clone_calls
        clone_calls += 1
        return orig_clone(rec)

    monkeypatch.setattr(YmsDuckDBStore, "_clone_wafer_record", staticmethod(_count_clone))

    # 5a. Cold get_wafer_record clones ONCE (into cache) and isolates caller mutations
    rec_w2 = store.get_wafer_record("LOT-NR-W02")
    assert rec_w2 is not None and ddb_connects == 1 and clone_calls == 1
    rec_w2["wafer_map"][0][0] = 77
    rec_w2_warm = store.get_wafer_record("LOT-NR-W02")
    assert rec_w2_warm is not None and rec_w2_warm["wafer_map"][0][0] == 1
    assert ddb_connects == 1 and clone_calls == 2  # +1 clone on warm read

    # 5b. Existing wafer with empty routing: cold detail uses 1 connect & 1 clone, negatively caches []
    clone_calls = 0
    det_empty_1 = store.get_wafer_detail_with_routing("LOT-NR-W01")
    assert det_empty_1 is not None and det_empty_1["routing"] == []
    assert ddb_connects == 2 and clone_calls == 1
    det_empty_1["wafer_map"][0][0] = 88
    det_empty_1["routing"].append({"step_id": "MUTATED"})

    # Warm detail + get_wafer_routing + run_lot_commonality_with_wafer_routing reuse empty routing negative cache
    det_empty_2 = store.get_wafer_detail_with_routing("LOT-NR-W01")
    assert det_empty_2 is not None and det_empty_2["routing"] == [] and det_empty_2["wafer_map"][0][0] == 1
    assert store.get_wafer_routing("LOT-NR-W01") == []
    assert ddb_connects == 2  # 0 extra DuckDB connections!

    # First commonality call fetches lot commonality (1 connect) while reusing cached empty routing for W01
    comm_1, rt_1 = run_lot_commonality_with_wafer_routing(store, lot_id="LOT-NR", wafer_id="LOT-NR-W01", top_k=6)
    assert comm_1["total_wafers"] == 2 and rt_1 == [] and ddb_connects == 3
    # Second call hits both caches (0 extra connects)
    comm_2, rt_2 = run_lot_commonality_with_wafer_routing(store, lot_id="LOT-NR", wafer_id="LOT-NR-W01", top_k=6)
    assert comm_2 == comm_1 and rt_2 == [] and ddb_connects == 3

    # Also verify cold get_wafer_routing directly caches empty routing for existing wafer (without prior detail call)
    YmsDuckDBStore.clear_caches()
    ddb_connects = 0
    assert store.get_wafer_routing("LOT-NR-W01") == []
    assert ddb_connects == 1
    assert store.get_wafer_routing("LOT-NR-W01") == []
    assert ddb_connects == 1  # hit negative cache!

    # Unknown wafer must NOT pollute _WAFER_ROUTING_CACHE
    rt_keys_before = set(YmsDuckDBStore._WAFER_ROUTING_CACHE.keys())
    assert store.get_wafer_routing("NO-SUCH-WAFER-R96") == []
    assert set(YmsDuckDBStore._WAFER_ROUTING_CACHE.keys()) == rt_keys_before

    # Disk update adding a routing row automatically invalidates the negative cache
    conn_upd = duckdb.connect(str(ddb_path))
    conn_upd.execute(
        "INSERT INTO lot_routing VALUES ('LOT-NR', 'LOT-NR-W01', 20, 'ETCH_MAIN', 'ETCH-03', 'CH-B', 'RCP_NEW', '2026-12-27 12:00:00')"
    )
    conn_upd.close()
    refreshed_rt = store.get_wafer_routing("LOT-NR-W01")
    assert len(refreshed_rt) == 1 and refreshed_rt[0]["chamber_id"] == "CH-B"

    # 5c. find_similar_wafers argpartition Top-K: exact parity with reference stable sort across ties, exclusions, and large N
    sim_db = tmp_path / "r96_sim_argpart.duckdb"
    sim_rows = []
    # 10 exact-tie wafers + 110 varied-angle wafers
    for i in range(10):
        sim_rows.append((f"W-TIE-{i:02d}", "LOT-SIM", 85.0, "Edge-Ring", True, json.dumps([1.0, 0.0, 0.0, 0.0])))
    for i in range(110):
        ang = (i + 1) * 0.025
        sim_rows.append(
            (f"W-ANG-{i:03d}", "LOT-SIM", 90.0, "Scratch", True, json.dumps([float(np.cos(ang)), float(np.sin(ang)), 0.0, 0.0]))
        )
    _create_wafers_duckdb(sim_db, sim_rows)
    sim_store = YmsDuckDBStore(sim_db)

    # Exact tie-breaking preserves original index order & honors exclude_wafer_id
    tie_res = sim_store.find_similar_wafers([1.0, 0.0, 0.0, 0.0], exclude_wafer_id="W-TIE-00", top_k=5)
    assert [r["wafer_id"] for r in tie_res] == [f"W-TIE-{i:02d}" for i in range(1, 6)]
    assert all(r["similarity"] == 1.0 for r in tie_res)

    # Non-tie query matches reference full-sort exactly for top_k=7 and caps top_k at 50
    q_vec = [0.6, 0.8, 0.0, 0.0]
    got_7 = sim_store.find_similar_wafers(q_vec, exclude_wafer_id="W-ANG-036", top_k=7)
    mat, metas = sim_store._get_feature_matrix_by_dim()[4]
    q_arr = np.asarray(q_vec, dtype=np.float32)
    q_unit = q_arr / np.float32(np.linalg.norm(q_arr))
    ref_scored = [
        (float(s), idx, meta)
        for idx, (s, meta) in enumerate(zip((mat @ q_unit).tolist(), metas))
        if meta["wafer_id"] != "W-ANG-036"
    ]
    ref_scored.sort(key=lambda t: (-t[0], t[1]))
    expected_7 = [{**m, "similarity": round(s, 4)} for s, _, m in ref_scored[:7]]
    assert got_7 == expected_7

    got_capped = sim_store.find_similar_wafers(q_vec, top_k=99)
    assert len(got_capped) == 50
    assert sim_store.find_similar_wafers(q_vec, top_k=True) == []  # type: ignore[arg-type]

    # 6. Runtime async offload check + Write -> Read-Back closed loop across FastAPI routes
    import asyncio

    api_sdb = YmsSqliteStore(tmp_path / "r96_api_offload.db")
    api_cfg = replace(get_settings(), sqlite_path=api_sdb.db_path, deepseek_api_key="", vision_vlm_enabled=False)
    from_settings_on_worker: list[bool] = []

    def _tracking_from_settings(_cfg=None):
        try:
            asyncio.get_running_loop()
            on_worker = False  # running directly on event-loop thread!
        except RuntimeError:
            on_worker = True  # properly offloaded via asyncio.to_thread
        from_settings_on_worker.append(on_worker)
        return api_sdb

    monkeypatch.setattr(main_mod, "get_settings", lambda: api_cfg)
    monkeypatch.setattr(main_mod.YmsSqliteStore, "from_settings", _tracking_from_settings)
    client = TestClient(app)

    # Empty knowledge search short-circuits WITHOUT touching SQLite at all
    kb_empty = client.get("/api/yms/knowledge/search")
    assert kb_empty.status_code == 200 and len(kb_empty.json()["results"]) > 0
    assert from_settings_on_worker == []

    # Non-empty knowledge search, analyses list, cases list, observability, bad-cases.jsonl all run offloaded
    assert client.get("/api/yms/knowledge/search?q=Edge-Ring").status_code == 200
    assert client.get("/api/yms/analyses?limit=10").status_code == 200
    assert client.get("/api/yms/cases?status=all").status_code == 200
    obs_api = client.get("/api/hub/observability")
    assert obs_api.status_code == 200
    assert obs_api.json()["daily_quota"]["usage_date"] == real_datetime.now(timezone.utc).date().isoformat()
    assert client.get("/api/yms/analyses/bad-cases.jsonl").status_code == 200
    assert len(from_settings_on_worker) == 5 and all(from_settings_on_worker)

    # Write -> Read-Back via stream -> confirm -> report.md & analyses read-back
    with client.stream("POST", "/api/yms/analyses/stream", json={"wafer_id": "LOT-202612-01-W01"}) as sse_resp:
        assert sse_resp.status_code == 200
        raw_sse = "".join(sse_resp.iter_text())
    done_line = [
        line[len("data: ") :]
        for line in raw_sse.splitlines()
        if line.startswith("data: ") and '"analysis_id"' in line and '"report"' in line
    ][-1]
    aid = json.loads(done_line)["analysis_id"]
    assert aid
    assert client.post(f"/api/yms/analyses/{aid}/review", json={"decision": "confirmed"}).status_code == 200
    md_resp = client.get(f"/api/yms/analyses/{aid}/report.md")
    assert md_resp.status_code == 200 and aid in md_resp.text
    list_after = client.get("/api/yms/analyses?limit=10").json()
    assert any(a["analysis_id"] == aid and a["status"] == "confirmed" for a in list_after["analyses"])

