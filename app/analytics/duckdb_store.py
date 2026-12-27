from __future__ import annotations

from collections import OrderedDict
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from app.analytics.sql_guard import SqlGuardError, validate_and_rewrite_sql
from app.config import Settings, get_settings


class YmsDuckDBStore:
    """Read-only analytical interface over the YMS DuckDB database."""

    _FEATURE_CACHE_LOCK = threading.Lock()
    _FEATURE_MATRIX_CACHE: OrderedDict[
        tuple[str, int, int, int, int, int],
        dict[int, tuple[np.ndarray, list[dict[str, Any]]]],
    ] = OrderedDict()
    _LOTS_CACHE: OrderedDict[tuple[str, int, int, int, int, int], list[dict[str, Any]]] = OrderedDict()
    _LOT_WAFERS_CACHE: OrderedDict[
        tuple[tuple[str, int, int, int, int, int], str], list[dict[str, Any]]
    ] = OrderedDict()
    _READY_CACHE: OrderedDict[tuple[str, int, int, int, int, int], bool] = OrderedDict()
    _WAFER_RECORD_CACHE: OrderedDict[
        tuple[tuple[str, int, int, int, int, int], str], dict[str, Any]
    ] = OrderedDict()
    _WAFER_ROUTING_CACHE: OrderedDict[
        tuple[tuple[str, int, int, int, int, int], str], list[dict[str, Any]]
    ] = OrderedDict()
    _LOT_COMMONALITY_CACHE: OrderedDict[
        tuple[tuple[str, int, int, int, int, int], str, int], dict[str, Any]
    ] = OrderedDict()
    _TOOL_HISTORY_CACHE: OrderedDict[
        tuple[tuple[str, int, int, int, int, int], str, str], list[dict[str, Any]]
    ] = OrderedDict()
    _MAX_FEATURE_CACHE_ENTRIES = 8
    _MAX_METADATA_CACHE_ENTRIES = 32
    _MAX_WAFER_CACHE_ENTRIES = 64
    _DEFAULT_READONLY_SQL_TIMEOUT_SEC = 5.0
    _MAX_READONLY_SQL_TIMEOUT_SEC = 30.0

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @classmethod
    def clear_feature_cache(cls) -> None:
        """Clear the in-process wafer feature matrix cache."""
        with cls._FEATURE_CACHE_LOCK:
            cls._FEATURE_MATRIX_CACHE.clear()

    @classmethod
    def clear_caches(cls) -> None:
        """Clear all in-process DuckDB read-only metadata, readiness, wafer, commonality, and feature caches."""
        with cls._FEATURE_CACHE_LOCK:
            cls._FEATURE_MATRIX_CACHE.clear()
            cls._LOTS_CACHE.clear()
            cls._LOT_WAFERS_CACHE.clear()
            cls._READY_CACHE.clear()
            cls._WAFER_RECORD_CACHE.clear()
            cls._WAFER_ROUTING_CACHE.clear()
            cls._LOT_COMMONALITY_CACHE.clear()
            cls._TOOL_HISTORY_CACHE.clear()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> YmsDuckDBStore:
        cfg = settings or get_settings()
        return cls(cfg.duckdb_path)

    def _connect(self) -> duckdb.DuckDBPyConnection:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"DuckDB database not found at {self.db_path}. Run `python -m scripts.seed_yms_db` first."
            )
        conn = duckdb.connect(str(self.db_path), read_only=True)
        conn.execute("SET memory_limit='256MB'")
        conn.execute("SET threads=1")
        return conn

    def is_ready(self) -> bool:
        try:
            sig = self._db_file_signature()
        except (FileNotFoundError, OSError):
            return False
        if sig[2] <= 0:
            return False

        with self._FEATURE_CACHE_LOCK:
            if self._READY_CACHE.get(sig) is True:
                self._READY_CACHE.move_to_end(sig)
                return True

        try:
            with self._connect() as conn:
                conn.execute("SELECT 1 FROM v_wafer_summary LIMIT 1").fetchone()
        except Exception:
            return False

        with self._FEATURE_CACHE_LOCK:
            self._READY_CACHE[sig] = True
            self._READY_CACHE.move_to_end(sig)
            while len(self._READY_CACHE) > self._MAX_FEATURE_CACHE_ENTRIES:
                self._READY_CACHE.popitem(last=False)
        return True

    def execute_readonly_sql(
        self,
        raw_sql: str,
        max_limit: int = 50,
        timeout_sec: float = _DEFAULT_READONLY_SQL_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        if isinstance(timeout_sec, bool):
            raise SqlGuardError("Invalid timeout_sec value.")
        try:
            parsed_timeout = float(timeout_sec)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SqlGuardError("Invalid timeout_sec value.") from exc
        if not math.isfinite(parsed_timeout) or parsed_timeout <= 0:
            raise SqlGuardError("Invalid timeout_sec value.")
        safe_timeout = min(parsed_timeout, self._MAX_READONLY_SQL_TIMEOUT_SEC)

        validated = validate_and_rewrite_sql(raw_sql, max_limit=max_limit)
        safe_max_limit = validated.enforced_limit
        t0 = time.perf_counter()

        timed_out = threading.Event()
        conn_lock = threading.Lock()
        conn_active = True

        with self._connect() as conn:
            def _interrupt() -> None:
                with conn_lock:
                    if not conn_active:
                        return
                    timed_out.set()
                    try:
                        conn.interrupt()
                    except Exception:
                        pass

            timer = threading.Timer(safe_timeout, _interrupt)
            timer.daemon = True
            timer.start()
            try:
                cur = conn.execute(validated.sql)
                cols = [desc[0] for desc in cur.description] if cur.description else []
                raw_rows = cur.fetchmany(safe_max_limit)
            except Exception as exc:
                if timed_out.is_set():
                    raise TimeoutError(
                        f"DuckDB read-only SQL timed out after {safe_timeout:.2f}s."
                    ) from exc
                raise
            finally:
                timer.cancel()
                with conn_lock:
                    conn_active = False

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rows: list[dict[str, Any]] = []
        for r in raw_rows[:safe_max_limit]:
            row_dict: dict[str, Any] = {}
            for col, val in zip(cols, r):
                if isinstance(val, (bool, np.bool_)):
                    row_dict[col] = bool(val)
                elif isinstance(val, (float, np.floating)):
                    fval = float(val)
                    row_dict[col] = round(fval, 4) if math.isfinite(fval) else None
                elif isinstance(val, (int, np.integer)):
                    row_dict[col] = int(val)
                else:
                    row_dict[col] = str(val) if val is not None else None
            rows.append(row_dict)

        return {
            "sql": validated.sql,
            "referenced_views": validated.referenced_views,
            "columns": cols,
            "rows": rows,
            "row_count": len(rows),
            "elapsed_ms": elapsed_ms,
        }

    def list_lots(self) -> list[dict[str, Any]]:
        sig = self._db_file_signature()
        with self._FEATURE_CACHE_LOCK:
            cached = self._LOTS_CACHE.get(sig)
            if cached is not None:
                self._LOTS_CACHE.move_to_end(sig)
                return [dict(r) for r in cached]

        sql = """
        SELECT
            lot_id,
            product_code,
            COUNT(*) AS wafer_count,
            ROUND(AVG(yield_pct), 2) AS avg_yield_pct,
            ROUND(MIN(yield_pct), 2) AS min_yield_pct,
            SUM(CASE WHEN is_abnormal THEN 1 ELSE 0 END) AS abnormal_wafers,
            MAX(created_date) AS lot_date
        FROM v_wafer_summary
        GROUP BY lot_id, product_code
        ORDER BY lot_id
        """
        with self._connect() as conn:
            cur = conn.execute(sql)
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]

        with self._FEATURE_CACHE_LOCK:
            self._LOTS_CACHE[sig] = rows
            self._LOTS_CACHE.move_to_end(sig)
            while len(self._LOTS_CACHE) > self._MAX_FEATURE_CACHE_ENTRIES:
                self._LOTS_CACHE.popitem(last=False)
        return [dict(r) for r in rows]

    def list_wafers(self, lot_id: str) -> list[dict[str, Any]]:
        sig = self._db_file_signature()
        cache_key = (sig, str(lot_id))
        with self._FEATURE_CACHE_LOCK:
            cached = self._LOT_WAFERS_CACHE.get(cache_key)
            if cached is not None:
                self._LOT_WAFERS_CACHE.move_to_end(cache_key)
                return [dict(r) for r in cached]

        sql = """
        SELECT
            wafer_id, lot_id, slot_no, product_code, yield_pct,
            total_dies, fail_dies, is_abnormal, true_pattern,
            is_composite, created_date
        FROM v_wafer_summary
        WHERE lot_id = ?
        ORDER BY slot_no
        """
        with self._connect() as conn:
            cur = conn.execute(sql, [lot_id])
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]

        if rows:
            with self._FEATURE_CACHE_LOCK:
                self._LOT_WAFERS_CACHE[cache_key] = rows
                self._LOT_WAFERS_CACHE.move_to_end(cache_key)
                while len(self._LOT_WAFERS_CACHE) > self._MAX_METADATA_CACHE_ENTRIES:
                    self._LOT_WAFERS_CACHE.popitem(last=False)
        return [dict(r) for r in rows]

    _WAFER_RECORD_COLS = (
        "wafer_id", "lot_id", "slot_no", "product_code", "yield_pct",
        "total_dies", "fail_dies", "is_abnormal", "true_pattern",
        "is_composite", "created_date", "wafer_map_json", "feature_vec_json",
    )

    @classmethod
    def _parse_wafer_row(cls, row: tuple[Any, ...]) -> dict[str, Any]:
        rec = dict(zip(cls._WAFER_RECORD_COLS, row))
        raw_map = rec.pop("wafer_map_json", None)
        raw_vec = rec.pop("feature_vec_json", None)
        try:
            parsed_map = json.loads(raw_map) if raw_map else []
            rec["wafer_map"] = parsed_map if isinstance(parsed_map, list) else []
        except (json.JSONDecodeError, TypeError, ValueError):
            rec["wafer_map"] = []
        try:
            parsed_vec = json.loads(raw_vec) if raw_vec else []
            rec["feature_vec"] = parsed_vec if isinstance(parsed_vec, list) else []
        except (json.JSONDecodeError, TypeError, ValueError):
            rec["feature_vec"] = []
        return rec

    @staticmethod
    def _clone_wafer_record(rec: dict[str, Any]) -> dict[str, Any]:
        cloned = dict(rec)
        raw_map = rec.get("wafer_map")
        if isinstance(raw_map, list):
            cloned["wafer_map"] = [list(row) if isinstance(row, list) else row for row in raw_map]
        raw_vec = rec.get("feature_vec")
        if isinstance(raw_vec, list):
            cloned["feature_vec"] = list(raw_vec)
        return cloned

    @staticmethod
    def _clone_commonality_result(res: dict[str, Any]) -> dict[str, Any]:
        cloned = dict(res)
        suspects = res.get("suspects")
        if isinstance(suspects, list):
            cloned["suspects"] = [dict(item) if isinstance(item, dict) else item for item in suspects]
        return cloned

    def _get_cached_wafer_record(
        self, sig: tuple[str, int, int, int, int, int], wafer_id: str
    ) -> dict[str, Any] | None:
        cache_key = (sig, str(wafer_id))
        with self._FEATURE_CACHE_LOCK:
            cached = self._WAFER_RECORD_CACHE.get(cache_key)
            if cached is None:
                return None
            self._WAFER_RECORD_CACHE.move_to_end(cache_key)
            return self._clone_wafer_record(cached)

    def _put_cached_wafer_record(
        self, sig: tuple[str, int, int, int, int, int], wafer_id: str, rec: dict[str, Any]
    ) -> None:
        cache_key = (sig, str(wafer_id))
        stored = self._clone_wafer_record(rec)
        stored.pop("routing", None)
        with self._FEATURE_CACHE_LOCK:
            self._WAFER_RECORD_CACHE[cache_key] = stored
            self._WAFER_RECORD_CACHE.move_to_end(cache_key)
            while len(self._WAFER_RECORD_CACHE) > self._MAX_WAFER_CACHE_ENTRIES:
                self._WAFER_RECORD_CACHE.popitem(last=False)

    def _get_cached_wafer_routing(
        self, sig: tuple[str, int, int, int, int, int], wafer_id: str
    ) -> list[dict[str, Any]] | None:
        cache_key = (sig, str(wafer_id))
        with self._FEATURE_CACHE_LOCK:
            cached = self._WAFER_ROUTING_CACHE.get(cache_key)
            if cached is None:
                return None
            self._WAFER_ROUTING_CACHE.move_to_end(cache_key)
            return [dict(r) for r in cached]

    def _put_cached_wafer_routing(
        self,
        sig: tuple[str, int, int, int, int, int],
        wafer_id: str,
        routing: list[dict[str, Any]],
        *,
        allow_empty: bool = False,
    ) -> None:
        if not routing and not allow_empty:
            return
        cache_key = (sig, str(wafer_id))
        stored = [dict(r) for r in routing]
        with self._FEATURE_CACHE_LOCK:
            self._WAFER_ROUTING_CACHE[cache_key] = stored
            self._WAFER_ROUTING_CACHE.move_to_end(cache_key)
            while len(self._WAFER_ROUTING_CACHE) > self._MAX_WAFER_CACHE_ENTRIES:
                self._WAFER_ROUTING_CACHE.popitem(last=False)

    def _get_cached_lot_commonality(
        self, sig: tuple[str, int, int, int, int, int], lot_id: str, top_k: int
    ) -> dict[str, Any] | None:
        cache_key = (sig, str(lot_id), int(top_k))
        with self._FEATURE_CACHE_LOCK:
            cached = self._LOT_COMMONALITY_CACHE.get(cache_key)
            if cached is None:
                return None
            self._LOT_COMMONALITY_CACHE.move_to_end(cache_key)
            return self._clone_commonality_result(cached)

    def _put_cached_lot_commonality(
        self, sig: tuple[str, int, int, int, int, int], lot_id: str, top_k: int, result: dict[str, Any]
    ) -> None:
        if int(result.get("total_wafers") or 0) <= 0:
            return
        cache_key = (sig, str(lot_id), int(top_k))
        stored = self._clone_commonality_result(result)
        with self._FEATURE_CACHE_LOCK:
            self._LOT_COMMONALITY_CACHE[cache_key] = stored
            self._LOT_COMMONALITY_CACHE.move_to_end(cache_key)
            while len(self._LOT_COMMONALITY_CACHE) > self._MAX_METADATA_CACHE_ENTRIES:
                self._LOT_COMMONALITY_CACHE.popitem(last=False)

    def get_wafer_record(self, wafer_id: str) -> dict[str, Any] | None:
        sig = self._db_file_signature()
        cached = self._get_cached_wafer_record(sig, wafer_id)
        if cached is not None:
            return cached

        sql = """
        SELECT
            wafer_id, lot_id, slot_no, product_code, yield_pct,
            total_dies, fail_dies, is_abnormal, true_pattern,
            is_composite, created_date, wafer_map_json, feature_vec_json
        FROM wafers
        WHERE wafer_id = ?
        """
        with self._connect() as conn:
            row = conn.execute(sql, [wafer_id]).fetchone()
            if row is None:
                return None
            rec = self._parse_wafer_row(row)
        self._put_cached_wafer_record(sig, wafer_id, rec)
        return rec

    def get_wafer_detail_with_routing(self, wafer_id: str) -> dict[str, Any] | None:
        """Fetch wafer record and MES routing with mtime-keyed bounded caching (single cold connection)."""
        sig = self._db_file_signature()
        cached_rec = self._get_cached_wafer_record(sig, wafer_id)
        cached_routing = self._get_cached_wafer_routing(sig, wafer_id)
        if cached_rec is not None and cached_routing is not None:
            cached_rec["routing"] = cached_routing
            return cached_rec

        wafer_sql = """
        SELECT
            wafer_id, lot_id, slot_no, product_code, yield_pct,
            total_dies, fail_dies, is_abnormal, true_pattern,
            is_composite, created_date, wafer_map_json, feature_vec_json
        FROM wafers
        WHERE wafer_id = ?
        """
        routing_sql = """
        SELECT step_seq, step_id, tool_id, chamber_id, recipe_id, process_time
        FROM v_lot_routing
        WHERE wafer_id = ?
        ORDER BY step_seq
        """
        with self._connect() as conn:
            if cached_rec is None:
                row = conn.execute(wafer_sql, [wafer_id]).fetchone()
                if row is None:
                    return None
                rec = self._parse_wafer_row(row)
            else:
                rec = cached_rec
            if cached_routing is None:
                cur = conn.execute(routing_sql, [wafer_id])
                cols = [d[0] for d in cur.description]
                routing = [dict(zip(cols, r)) for r in cur.fetchall()]
            else:
                routing = cached_routing

        if cached_rec is None:
            self._put_cached_wafer_record(sig, wafer_id, rec)
        if cached_routing is None:
            # Wafer is confirmed to exist in `wafers`; negatively cache empty routing [] to prevent repeated misses.
            self._put_cached_wafer_routing(sig, wafer_id, routing, allow_empty=True)

        rec["routing"] = routing
        return rec

    def get_wafer_records_batch(self, wafer_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Batch-fetch multiple wafer records reusing mtime-keyed cache and a single DuckDB connection for misses."""
        unique_ids = list(dict.fromkeys(str(w).strip() for w in wafer_ids if str(w or "").strip()))
        if not unique_ids:
            return {}
        sig = self._db_file_signature()
        out: dict[str, dict[str, Any]] = {}
        missing_ids: list[str] = []
        for wid in unique_ids:
            cached = self._get_cached_wafer_record(sig, wid)
            if cached is not None:
                out[wid] = cached
            else:
                missing_ids.append(wid)
        if not missing_ids:
            return out

        fetched: list[tuple[str, dict[str, Any]]] = []
        with self._connect() as conn:
            chunk_size = 200
            for start in range(0, len(missing_ids), chunk_size):
                chunk = missing_ids[start : start + chunk_size]
                placeholders = ", ".join(["?"] * len(chunk))
                sql = f"""
                SELECT
                    wafer_id, lot_id, slot_no, product_code, yield_pct,
                    total_dies, fail_dies, is_abnormal, true_pattern,
                    is_composite, created_date, wafer_map_json, feature_vec_json
                FROM wafers
                WHERE wafer_id IN ({placeholders})
                """
                for row in conn.execute(sql, chunk).fetchall():
                    parsed = self._parse_wafer_row(row)
                    wid_str = str(parsed["wafer_id"])
                    fetched.append((wid_str, parsed))
        for wid_str, parsed in fetched:
            self._put_cached_wafer_record(sig, wid_str, parsed)
            out[wid_str] = parsed
        return out

    def get_wafer_routing(self, wafer_id: str) -> list[dict[str, Any]]:
        sig = self._db_file_signature()
        cached = self._get_cached_wafer_routing(sig, wafer_id)
        if cached is not None:
            return cached

        sql = """
        SELECT step_seq, step_id, tool_id, chamber_id, recipe_id, process_time
        FROM v_lot_routing
        WHERE wafer_id = ?
        ORDER BY step_seq
        """
        wafer_exists = False
        with self._connect() as conn:
            cur = conn.execute(sql, [wafer_id])
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
            if not rows:
                with self._FEATURE_CACHE_LOCK:
                    wafer_exists = (sig, str(wafer_id)) in self._WAFER_RECORD_CACHE
                if not wafer_exists:
                    wafer_exists = (
                        conn.execute(
                            "SELECT 1 FROM wafers WHERE wafer_id = ? LIMIT 1",
                            [wafer_id],
                        ).fetchone()
                        is not None
                    )
        if rows:
            self._put_cached_wafer_routing(sig, wafer_id, rows)
        elif wafer_exists:
            # Existing wafer with zero routing steps: cache [] negatively while refusing to cache unknown IDs.
            self._put_cached_wafer_routing(sig, wafer_id, rows, allow_empty=True)
        return rows

    def _db_file_signature(self) -> tuple[str, int, int, int, int, int]:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"DuckDB database not found at {self.db_path}. Run `python -m scripts.seed_yms_db` first."
            )
        st = self.db_path.stat()
        wal_path = self.db_path.with_name(self.db_path.name + ".wal")
        if wal_path.exists():
            wst = wal_path.stat()
            wal_sig = (int(wst.st_mtime_ns), int(wst.st_size))
        else:
            wal_sig = (0, 0)
        return (
            str(self.db_path.resolve()),
            int(st.st_mtime_ns),
            int(st.st_size),
            int(st.st_ctime_ns),
            wal_sig[0],
            wal_sig[1],
        )

    def _get_feature_matrix_by_dim(self) -> dict[int, tuple[np.ndarray, list[dict[str, Any]]]]:
        sig = self._db_file_signature()
        with self._FEATURE_CACHE_LOCK:
            cached = self._FEATURE_MATRIX_CACHE.get(sig)
            if cached is not None:
                self._FEATURE_MATRIX_CACHE.move_to_end(sig)
                return cached

        sql = """
        SELECT wafer_id, lot_id, yield_pct, true_pattern, is_abnormal, feature_vec_json
        FROM wafers
        """
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()

        buckets: dict[int, tuple[list[np.ndarray], list[dict[str, Any]]]] = {}
        for wid, lid, yld, pat, abn, vec_json in rows:
            try:
                v = np.asarray(json.loads(vec_json), dtype=np.float32)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if v.ndim != 1 or v.size == 0 or not np.all(np.isfinite(v)):
                continue
            v_norm = float(np.linalg.norm(v))
            if not math.isfinite(v_norm) or v_norm < 1e-8:
                continue
            v_unit = (v / np.float32(v_norm)).astype(np.float32, copy=False)
            dim = int(v_unit.shape[0])
            vecs_list, metas_list = buckets.setdefault(dim, ([], []))
            try:
                yld_f = float(yld) if yld is not None and not isinstance(yld, bool) else 0.0
                safe_yld = round(yld_f, 2) if math.isfinite(yld_f) else 0.0
            except (TypeError, ValueError, OverflowError):
                safe_yld = 0.0
            vecs_list.append(v_unit)
            metas_list.append(
                {
                    "wafer_id": wid,
                    "lot_id": lid,
                    "yield_pct": safe_yld,
                    "pattern": pat,
                    "is_abnormal": bool(abn),
                }
            )

        compiled: dict[int, tuple[np.ndarray, list[dict[str, Any]]]] = {
            dim: (np.vstack(vecs).astype(np.float32, copy=False), metas)
            for dim, (vecs, metas) in buckets.items()
        }

        with self._FEATURE_CACHE_LOCK:
            existing = self._FEATURE_MATRIX_CACHE.get(sig)
            if existing is not None:
                self._FEATURE_MATRIX_CACHE.move_to_end(sig)
                return existing
            self._FEATURE_MATRIX_CACHE[sig] = compiled
            while len(self._FEATURE_MATRIX_CACHE) > self._MAX_FEATURE_CACHE_ENTRIES:
                self._FEATURE_MATRIX_CACHE.popitem(last=False)
        return compiled

    def find_similar_wafers(
        self,
        feature_vec: list[float],
        exclude_wafer_id: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if feature_vec is None or isinstance(top_k, bool):
            return []
        try:
            safe_top_k = int(top_k)
        except (TypeError, ValueError, OverflowError):
            return []
        if safe_top_k <= 0:
            return []
        try:
            query = np.asarray(feature_vec, dtype=np.float32)
        except (TypeError, ValueError):
            return []
        if query.ndim != 1 or query.size == 0 or not np.all(np.isfinite(query)):
            return []
        q_norm = float(np.linalg.norm(query))
        if not math.isfinite(q_norm) or q_norm < 1e-8:
            return []
        q_unit = (query / np.float32(q_norm)).astype(np.float32, copy=False)

        by_dim = self._get_feature_matrix_by_dim()
        bucket = by_dim.get(int(query.shape[0]))
        if not bucket:
            return []
        mat, metas = bucket
        sims = mat @ q_unit
        n = int(sims.shape[0])
        if n == 0:
            return []

        k = max(1, min(safe_top_k, 50))
        finite_mask = np.isfinite(sims)
        if bool(np.all(finite_mask)):
            valid_indices: np.ndarray | None = None
            valid_sims = sims
        else:
            valid_indices = np.flatnonzero(finite_mask)
            if valid_indices.size == 0:
                return []
            valid_sims = sims[valid_indices]

        m = int(valid_sims.shape[0])
        extra = 1 if exclude_wafer_id else 0
        need = min(m, k + extra)
        if need < m:
            part_pos = np.argpartition(valid_sims, -need)[-need:]
            kth_val = float(np.min(valid_sims[part_pos]))
            # Preserve exact deterministic tie-breaking with stable sort when multiple items share kth_val.
            if int(np.count_nonzero(valid_sims == kth_val)) > 1:
                cand_pos = np.flatnonzero(valid_sims >= kth_val)
            else:
                cand_pos = part_pos
        else:
            cand_pos = np.arange(m)

        cand_pairs: list[tuple[float, int]] = []
        for pos_raw in cand_pos.tolist():
            orig_idx = int(valid_indices[pos_raw]) if valid_indices is not None else int(pos_raw)
            if exclude_wafer_id and metas[orig_idx]["wafer_id"] == exclude_wafer_id:
                continue
            cand_pairs.append((float(valid_sims[pos_raw]), orig_idx))

        # Edge fallback: if duplicate excluded wafer_ids caused fewer than k candidates when more exist
        if exclude_wafer_id and len(cand_pairs) < k and need < m:
            cand_pairs = []
            for pos_raw in range(m):
                orig_idx = int(valid_indices[pos_raw]) if valid_indices is not None else pos_raw
                if metas[orig_idx]["wafer_id"] == exclude_wafer_id:
                    continue
                cand_pairs.append((float(valid_sims[pos_raw]), orig_idx))

        cand_pairs.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            {**metas[orig_idx], "similarity": round(sim_val, 4)}
            for sim_val, orig_idx in cand_pairs[:k]
        ]

    def get_tool_history(self, step_id: str, tool_id: str) -> list[dict[str, Any]]:
        if not isinstance(step_id, str) or not isinstance(tool_id, str):
            return []
        if not step_id.strip() or not tool_id.strip():
            return []
        sig = self._db_file_signature()
        cache_key = (sig, step_id, tool_id)
        with self._FEATURE_CACHE_LOCK:
            cached = self._TOOL_HISTORY_CACHE.get(cache_key)
            if cached is not None:
                self._TOOL_HISTORY_CACHE.move_to_end(cache_key)
                return [dict(r) for r in cached]

        sql = """
        SELECT stat_date, step_id, tool_id, chamber_id, processed_wafers,
               avg_yield_pct, rf_hours_since_pm, pm_event
        FROM v_tool_history
        WHERE step_id = ? AND tool_id = ?
        ORDER BY stat_date DESC, chamber_id
        LIMIT 30
        """
        with self._connect() as conn:
            cur = conn.execute(sql, [step_id, tool_id])
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        if rows:
            stored = [dict(r) for r in rows]
            with self._FEATURE_CACHE_LOCK:
                self._TOOL_HISTORY_CACHE[cache_key] = stored
                self._TOOL_HISTORY_CACHE.move_to_end(cache_key)
                while len(self._TOOL_HISTORY_CACHE) > self._MAX_METADATA_CACHE_ENTRIES:
                    self._TOOL_HISTORY_CACHE.popitem(last=False)
        return rows


__all__ = ["YmsDuckDBStore", "SqlGuardError"]
