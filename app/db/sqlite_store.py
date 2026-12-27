from __future__ import annotations

import contextlib
from contextlib import contextmanager
import json
import math
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from app.config import Settings, get_settings
from app.utils import safe_nonneg_int as _safe_nonneg_int, sanitize_json_value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _safe_json_loads(
    raw: Any,
    expected_type: type[Any],
    default_factory: Callable[[], Any],
) -> Any:
    """Parse JSON safely and enforce expected container type, falling back on corruption."""
    if not raw:
        return default_factory()
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return default_factory()
    if not isinstance(parsed, expected_type):
        return default_factory()
    return parsed


class ReviewStateError(ValueError):
    """Raised when an analysis record is in a state that does not permit manual review transitions."""


def _extract_case_signature(report: dict[str, Any], final_pattern: str) -> tuple[str, str, str, str]:
    hyps = report.get("root_cause_hypotheses")
    hyps_list = hyps if isinstance(hyps, list) else []
    top_h = hyps_list[0] if hyps_list and isinstance(hyps_list[0], dict) else {}
    defect_pat = str(report.get("defect_pattern") or final_pattern)
    r_step = str(top_h.get("step_id") or "")
    r_tool = str(top_h.get("tool_id") or "")
    r_chamber = str(top_h.get("chamber_id") or "")
    return defect_pat, r_step, r_tool, r_chamber


class YmsSqliteStore:
    """SQLite WAL store for analysis persistence, HITL review, verified cases, and daily API circuit breakers."""

    _INITIALIZED_PATHS: set[Path] = set()
    _INIT_LOCK = threading.Lock()

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        resolved = self.db_path.resolve()
        with self._INIT_LOCK:
            needs_init = resolved not in self._INITIALIZED_PATHS
            if not needs_init:
                try:
                    needs_init = self.db_path.stat().st_size == 0
                except OSError:
                    needs_init = True
            if needs_init:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                self._init_schema()
                self._INITIALIZED_PATHS.add(resolved)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> YmsSqliteStore:
        cfg = settings or get_settings()
        return cls(cfg.sqlite_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-4000;")
        return conn

    def _connect_autocommit(self) -> sqlite3.Connection:
        """Open an explicit-transaction SQLite connection with the same bounded memory/sync PRAGMAs."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-4000;")
        return conn

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        """Context manager that commits/rolls back and deterministically closes the SQLite connection."""
        with contextlib.closing(self._connect()) as conn:
            with conn:
                yield conn

    def _init_schema(self) -> None:
        with self._session() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    wafer_id TEXT,
                    lot_id TEXT,
                    vision_route TEXT,
                    final_pattern TEXT,
                    yield_pct REAL,
                    status TEXT NOT NULL DEFAULT 'pending_review',
                    rejection_reason TEXT,
                    reviewer_note TEXT,
                    report_json TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    usage_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS verified_cases (
                    case_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    defect_pattern TEXT NOT NULL,
                    root_step TEXT,
                    root_tool TEXT,
                    root_chamber TEXT,
                    summary TEXT NOT NULL,
                    corrective_action TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    revoked_reason TEXT,
                    revoked_at TEXT,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS verified_case_analyses (
                    case_id TEXT NOT NULL,
                    analysis_id TEXT NOT NULL,
                    linked_at TEXT NOT NULL,
                    PRIMARY KEY (case_id, analysis_id)
                );

                CREATE TABLE IF NOT EXISTS fdc_case_archive (
                    chunk_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    subsystem TEXT NOT NULL DEFAULT 'vacuum_pressure',
                    body TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'revoked',
                    revoked_reason TEXT,
                    revoked_at TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_usage (
                    usage_date TEXT PRIMARY KEY,
                    llm_calls INTEGER NOT NULL DEFAULT 0,
                    vlm_calls INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_analyses_status_created
                    ON analyses(status, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_analyses_status_updated
                    ON analyses(status, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_analyses_created_asc
                    ON analyses(created_at ASC);
                CREATE INDEX IF NOT EXISTS idx_analyses_vision_route
                    ON analyses(vision_route);
                CREATE INDEX IF NOT EXISTS idx_verified_cases_analysis_status
                    ON verified_cases(analysis_id, status, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_verified_cases_status_hits
                    ON verified_cases(status, hit_count DESC, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_verified_cases_signature
                    ON verified_cases(
                        defect_pattern,
                        COALESCE(root_step, ''),
                        COALESCE(root_tool, ''),
                        COALESCE(root_chamber, ''),
                        status,
                        created_at DESC
                    );
                CREATE INDEX IF NOT EXISTS idx_vca_analysis_case
                    ON verified_case_analyses(analysis_id, case_id);
                CREATE INDEX IF NOT EXISTS idx_fdc_archive_status_updated
                    ON fdc_case_archive(status, updated_at DESC);
                DROP INDEX IF EXISTS idx_analyses_created;
                DROP INDEX IF EXISTS idx_vca_analysis_id;
                """
            )
            # Idempotent schema migration for existing SQLite databases
            for col_sql in (
                "ALTER TABLE verified_cases ADD COLUMN status TEXT NOT NULL DEFAULT 'active'",
                "ALTER TABLE verified_cases ADD COLUMN revoked_reason TEXT",
                "ALTER TABLE verified_cases ADD COLUMN revoked_at TEXT",
                "ALTER TABLE verified_cases ADD COLUMN hit_count INTEGER NOT NULL DEFAULT 1",
            ):
                try:
                    conn.execute(col_sql)
                except sqlite3.OperationalError:
                    pass
            self._backfill_verified_case_links(conn)

    def _backfill_verified_case_links(self, conn: sqlite3.Connection) -> None:
        """Idempotently backfill verified_case_analyses for legacy DBs with merged cases (zero N+1 queries)."""
        vc_rows = conn.execute(
            """
            SELECT vc.case_id, vc.analysis_id, vc.defect_pattern,
                   COALESCE(vc.root_step, '') AS root_step,
                   COALESCE(vc.root_tool, '') AS root_tool,
                   COALESCE(vc.root_chamber, '') AS root_chamber,
                   COALESCE(NULLIF(TRIM(vc.status), ''), 'active') AS status,
                   vc.created_at,
                   a.status AS owner_analysis_status
            FROM verified_cases vc
            LEFT JOIN analyses a ON a.analysis_id = vc.analysis_id
            ORDER BY CASE WHEN COALESCE(NULLIF(TRIM(vc.status), ''), 'active') = 'active' THEN 0 ELSE 1 END,
                     vc.created_at DESC
            """
        ).fetchall()
        if not vc_rows:
            return

        now = _utc_now()
        existing_vca_by_aid: dict[str, set[str]] = {}
        for er in conn.execute("SELECT case_id, analysis_id FROM verified_case_analyses").fetchall():
            e_aid = str(er["analysis_id"] or "").strip()
            e_cid = str(er["case_id"] or "").strip()
            if e_aid and e_cid:
                existing_vca_by_aid.setdefault(e_aid, set()).add(e_cid)

        sig_to_case: dict[tuple[str, str, str, str], str] = {}
        aid_to_case: dict[str, str] = {}
        owner_inserts: list[tuple[str, str, str]] = []
        for vc in vc_rows:
            cid = str(vc["case_id"])
            aid = str(vc["analysis_id"] or "").strip()
            sig = (
                str(vc["defect_pattern"] or ""),
                str(vc["root_step"] or ""),
                str(vc["root_tool"] or ""),
                str(vc["root_chamber"] or ""),
            )
            if sig not in sig_to_case:
                sig_to_case[sig] = cid
            if aid:
                aid_to_case.setdefault(aid, cid)
                if existing_vca_by_aid.get(aid):
                    # Already linked to this case (or owned by another case): skip redundant insert.
                    continue
                owner_status = vc["owner_analysis_status"]
                if owner_status is None or str(owner_status) == "confirmed":
                    owner_inserts.append((cid, aid, str(vc["created_at"] or now)))
                    existing_vca_by_aid.setdefault(aid, set()).add(cid)

        if owner_inserts:
            conn.executemany(
                """
                INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at)
                VALUES (?, ?, ?)
                """,
                owner_inserts,
            )

        # Only fetch confirmed analyses that still lack any verified_case_analyses link row.
        unlinked_confirmed = conn.execute(
            """
            SELECT a.analysis_id, a.final_pattern, a.report_json, a.updated_at, a.created_at
            FROM analyses a
            WHERE a.status = 'confirmed'
              AND NOT EXISTS (
                  SELECT 1 FROM verified_case_analyses vca
                  WHERE vca.analysis_id = a.analysis_id
              )
            """
        ).fetchall()
        if not unlinked_confirmed:
            return

        sig_inserts: list[tuple[str, str, str]] = []
        for cr in unlinked_confirmed:
            aid = str(cr["analysis_id"])
            c_rep = _safe_json_loads(cr["report_json"], dict, dict)
            c_sig = _extract_case_signature(c_rep, str(cr["final_pattern"] or ""))
            target_cid = aid_to_case.get(aid) or sig_to_case.get(c_sig)
            if target_cid:
                sig_inserts.append((target_cid, aid, str(cr["updated_at"] or cr["created_at"] or now)))

        if sig_inserts:
            conn.executemany(
                """
                INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at)
                VALUES (?, ?, ?)
                """,
                sig_inserts,
            )

    def _seed_missing_case_links_conn(
        self,
        conn: sqlite3.Connection,
        case_id: str,
        sig: tuple[str, str, str, str],
        owner_analysis_id: str,
        now: str,
        *,
        exclude_analysis_id: str | None = None,
    ) -> None:
        """Lazily populate verified_case_analyses if a case row was inserted without link rows."""
        has_links = (
            conn.execute(
                "SELECT 1 FROM verified_case_analyses WHERE case_id = ? LIMIT 1",
                (case_id,),
            ).fetchone()
            is not None
        )
        if has_links:
            return
        owner_clean = owner_analysis_id.strip()
        if owner_clean and owner_clean != exclude_analysis_id:
            owner_row = conn.execute(
                "SELECT status FROM analyses WHERE analysis_id = ?",
                (owner_clean,),
            ).fetchone()
            if owner_row is None or str(owner_row["status"] or "") == "confirmed":
                conn.execute(
                    """
                    INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at)
                    VALUES (?, ?, ?)
                    """,
                    (case_id, owner_clean, now),
                )
        confirmed_rows = conn.execute(
            """
            SELECT a.analysis_id, a.final_pattern, a.report_json
            FROM analyses a
            WHERE a.status = 'confirmed'
              AND NOT EXISTS (
                  SELECT 1 FROM verified_case_analyses vca
                  WHERE vca.analysis_id = a.analysis_id
                    AND vca.case_id != ?
              )
              AND NOT EXISTS (
                  SELECT 1 FROM verified_cases vc
                  WHERE vc.analysis_id = a.analysis_id
                    AND vc.case_id != ?
              )
            """,
            (case_id, case_id),
        ).fetchall()
        for cr in confirmed_rows:
            aid = str(cr["analysis_id"])
            if exclude_analysis_id and aid == exclude_analysis_id:
                continue
            c_rep = _safe_json_loads(cr["report_json"], dict, dict)
            if _extract_case_signature(c_rep, str(cr["final_pattern"] or "")) == sig:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at)
                    VALUES (?, ?, ?)
                    """,
                    (case_id, aid, now),
                )

    def is_ready(self) -> bool:
        try:
            with self._session() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def check_and_increment_usage(
        self,
        kind: str,
        max_limit: int,
        tokens: int = 0,
    ) -> bool:
        """Atomically check and increment daily counter via BEGIN IMMEDIATE; return False if circuit breaker tripped."""
        if kind not in {"llm", "vlm"}:
            raise ValueError(f"Unsupported usage kind: {kind}")
        if isinstance(max_limit, bool) or max_limit <= 0:
            return False
        safe_tokens = _safe_nonneg_int(tokens)
        today = _utc_today()
        col = "llm_calls" if kind == "llm" else "vlm_calls"
        conn = self._connect_autocommit()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT OR IGNORE INTO daily_usage (usage_date, llm_calls, vlm_calls, total_tokens) VALUES (?, 0, 0, 0)",
                (today,),
            )
            cur = conn.execute(
                f"UPDATE daily_usage SET {col} = {col} + 1, total_tokens = total_tokens + ? WHERE usage_date = ? AND {col} < ?",
                (safe_tokens, today, int(max_limit)),
            )
            allowed = cur.rowcount == 1
            conn.execute("COMMIT")
            return allowed
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def add_tokens(self, tokens: int) -> None:
        safe_tokens = _safe_nonneg_int(tokens)
        if safe_tokens <= 0:
            return
        today = _utc_today()
        with self._session() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO daily_usage (usage_date, llm_calls, vlm_calls, total_tokens) VALUES (?, 0, 0, 0)",
                (today,),
            )
            conn.execute(
                "UPDATE daily_usage SET total_tokens = total_tokens + ? WHERE usage_date = ?",
                (safe_tokens, today),
            )

    def save_analysis(
        self,
        analysis_id: str,
        wafer_id: str,
        lot_id: str,
        vision_route: str,
        final_pattern: str,
        yield_pct: float,
        status: str,
        report: dict[str, Any],
        trace: list[dict[str, Any]],
        usage: dict[str, Any],
    ) -> None:
        now = _utc_now()
        try:
            safe_yield = float(yield_pct)
            if not math.isfinite(safe_yield):
                safe_yield = 0.0
        except (TypeError, ValueError):
            safe_yield = 0.0
        safe_yield = max(0.0, min(100.0, safe_yield))
        with self._session() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses (
                    analysis_id, wafer_id, lot_id, vision_route, final_pattern,
                    yield_pct, status, report_json, trace_json, usage_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    wafer_id,
                    lot_id,
                    vision_route,
                    final_pattern,
                    safe_yield,
                    status,
                    json.dumps(sanitize_json_value(report), ensure_ascii=False, allow_nan=False),
                    json.dumps(sanitize_json_value(trace), ensure_ascii=False, allow_nan=False),
                    json.dumps(sanitize_json_value(usage), ensure_ascii=False, allow_nan=False),
                    now,
                    now,
                ),
            )
            if status != "confirmed":
                conn.execute(
                    "DELETE FROM verified_case_analyses WHERE analysis_id = ?",
                    (analysis_id,),
                )

    _LINKED_CASE_SUBQUERY = """
        CASE WHEN a.status = 'confirmed' THEN (
            SELECT vc.case_id
            FROM verified_cases vc
            WHERE vc.case_id IN (
                SELECT vc1.case_id
                FROM verified_cases vc1
                WHERE vc1.analysis_id = a.analysis_id
                UNION ALL
                SELECT vca.case_id
                FROM verified_case_analyses vca
                WHERE vca.analysis_id = a.analysis_id
            )
            ORDER BY CASE WHEN COALESCE(NULLIF(TRIM(vc.status), ''), 'active') = 'active' THEN 0 ELSE 1 END,
                     vc.created_at DESC
            LIMIT 1
        ) END
    """

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute(
                f"""
                SELECT a.*,
                       {self._LINKED_CASE_SUBQUERY} AS linked_case_id
                FROM analyses a
                WHERE a.analysis_id = ?
                """,
                (analysis_id,),
            ).fetchone()
            if row is None:
                return None
            rec = dict(row)
            rec["report"] = _safe_json_loads(rec.pop("report_json", None), dict, dict)
            rec["trace"] = _safe_json_loads(rec.pop("trace_json", None), list, list)
            rec["usage"] = _safe_json_loads(rec.pop("usage_json", None), dict, dict)
            return rec

    def _list_recent_analyses_conn(
        self,
        conn: sqlite3.Connection,
        limit: int = 20,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        allowed_statuses = {"pending_review", "confirmed", "rejected", "fast_pass"}
        base_sql = f"""
            SELECT a.analysis_id, a.wafer_id, a.lot_id, a.vision_route, a.final_pattern,
                   a.yield_pct, a.status, a.rejection_reason, a.reviewer_note,
                   a.report_json, a.created_at,
                   {self._LINKED_CASE_SUBQUERY} AS linked_case_id
            FROM analyses a
        """
        if status in allowed_statuses:
            rows = conn.execute(
                base_sql + " WHERE a.status = ? ORDER BY a.created_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                base_sql + " ORDER BY a.created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            rep = _safe_json_loads(item.pop("report_json", None), dict, dict)
            hyps = rep.get("root_cause_hypotheses")
            hyps_list = hyps if isinstance(hyps, list) else []
            top_h = hyps_list[0] if hyps_list and isinstance(hyps_list[0], dict) else {}
            raw_eight_d = rep.get("eight_d_draft")
            eight_d = raw_eight_d if isinstance(raw_eight_d, dict) else {}
            d5 = eight_d.get("d5_corrective_actions") or []
            cited = rep.get("cited_evidence_ids")
            item["executive_summary"] = str(rep.get("executive_summary") or "")
            item["root_step"] = str(top_h.get("step_id") or "")
            item["root_tool"] = str(top_h.get("tool_id") or "")
            item["root_chamber"] = str(top_h.get("chamber_id") or "")
            item["d5_actions"] = d5 if isinstance(d5, list) else [str(d5)]
            item["cited_evidence_ids"] = cited if isinstance(cited, list) else []
            results.append(item)
        return results

    def list_recent_analyses(self, limit: int = 20, status: str | None = None) -> list[dict[str, Any]]:
        with self._session() as conn:
            return self._list_recent_analyses_conn(conn, limit=limit, status=status)

    def _get_audit_summary_conn(self, conn: sqlite3.Connection) -> dict[str, Any]:
        status_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM analyses GROUP BY status"
        ).fetchall()
        counts = {str(r["status"]): int(r["cnt"]) for r in status_rows}
        total = sum(counts.values())
        pending = counts.get("pending_review", 0)
        confirmed = counts.get("confirmed", 0)
        rejected = counts.get("rejected", 0)
        fast_pass = counts.get("fast_pass", 0)
        reviewed = confirmed + rejected
        acceptance_rate = round((confirmed / reviewed) * 100.0, 1) if reviewed > 0 else None
        fast_pass_rate = round((fast_pass / total) * 100.0, 1) if total > 0 else 0.0

        reason_rows = conn.execute(
            """
            SELECT COALESCE(NULLIF(TRIM(rejection_reason), ''), '未填写原因') AS reason,
                   COUNT(*) AS cnt
            FROM analyses
            WHERE status = 'rejected'
            GROUP BY reason
            ORDER BY cnt DESC, reason ASC
            """
        ).fetchall()
        breakdown = [{"reason": str(r["reason"]), "count": int(r["cnt"])} for r in reason_rows]

        return {
            "total_analyses": total,
            "pending_count": pending,
            "confirmed_count": confirmed,
            "rejected_count": rejected,
            "fast_pass_count": fast_pass,
            "reviewed_count": reviewed,
            "acceptance_rate_pct": acceptance_rate,
            "fast_pass_rate_pct": fast_pass_rate,
            "rejection_breakdown": breakdown,
        }

    def get_audit_summary(self) -> dict[str, Any]:
        with self._session() as conn:
            return self._get_audit_summary_conn(conn)

    def list_analyses_with_summary(self, limit: int = 20, status: str | None = None) -> dict[str, Any]:
        """Fetch recent analyses and audit summary in a single SQLite session."""
        with self._session() as conn:
            return {
                "analyses": self._list_recent_analyses_conn(conn, limit=limit, status=status),
                "summary": self._get_audit_summary_conn(conn),
            }

    def list_rejected_bad_cases(self, limit: int = 200) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        with self._session() as conn:
            rows = conn.execute(
                """
                SELECT analysis_id, wafer_id, lot_id, vision_route, final_pattern,
                       yield_pct, rejection_reason, reviewer_note, report_json, created_at, updated_at
                FROM analyses
                WHERE status = 'rejected'
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()

        bad_cases: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            rep = _safe_json_loads(item.pop("report_json", None), dict, dict)
            hyps = rep.get("root_cause_hypotheses")
            hyps_list = hyps if isinstance(hyps, list) else []
            top_h = hyps_list[0] if hyps_list and isinstance(hyps_list[0], dict) else {}
            bad_cases.append(
                {
                    "analysis_id": item["analysis_id"],
                    "wafer_id": item["wafer_id"],
                    "lot_id": item["lot_id"],
                    "vision_route": item["vision_route"],
                    "predicted_pattern": item["final_pattern"],
                    "yield_pct": item["yield_pct"],
                    "severity": str(rep.get("severity") or ""),
                    "generation_mode": str(rep.get("generation_mode") or ""),
                    "rejection_reason": item["rejection_reason"] or "未填写原因",
                    "reviewer_note": item["reviewer_note"] or "",
                    "root_step": str(top_h.get("step_id") or ""),
                    "root_tool": str(top_h.get("tool_id") or ""),
                    "root_chamber": str(top_h.get("chamber_id") or ""),
                    "executive_summary": rep.get("executive_summary", ""),
                    "root_cause_hypotheses": hyps_list,
                    "cited_evidence_ids": rep.get("cited_evidence_ids", []),
                    "created_at": item["created_at"],
                    "reviewed_at": item["updated_at"],
                }
            )
        return bad_cases

    def submit_review(
        self,
        analysis_id: str,
        decision: str,
        rejection_reason: str | None = None,
        reviewer_note: str | None = None,
    ) -> dict[str, Any]:
        if decision not in {"confirmed", "rejected"}:
            raise ValueError("decision must be 'confirmed' or 'rejected'.")

        now = _utc_now()
        effective_rejection = (
            None
            if decision == "confirmed"
            else (rejection_reason.strip() if isinstance(rejection_reason, str) and rejection_reason.strip() else None)
        )
        effective_note = reviewer_note.strip() if isinstance(reviewer_note, str) and reviewer_note.strip() else None
        case_id: str | None = None
        merged = False
        revoked_case_ids: list[str] = []

        # Execute read-check-write inside a single BEGIN IMMEDIATE transaction so concurrent
        # review submissions cannot double-increment hit_count, insert duplicate CASE-* rows,
        # or leave active verified_cases behind when a confirmed analysis is later rejected.
        conn = self._connect_autocommit()
        try:
            conn.execute("BEGIN IMMEDIATE")

            row = conn.execute(
                "SELECT status, final_pattern, report_json FROM analyses WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise KeyError(f"Analysis {analysis_id} not found.")

            prev_status = str(row["status"] or "")
            if prev_status == "fast_pass":
                conn.execute("ROLLBACK")
                raise ReviewStateError(
                    f"0-Token 自动放行（fast_pass）记录 {analysis_id} 不支持人工确认或驳回。"
                )

            was_confirmed = prev_status == "confirmed"
            report = _safe_json_loads(row["report_json"], dict, dict)
            final_pattern = str(row["final_pattern"] or "")
            defect_pat, r_step, r_tool, r_chamber = _extract_case_signature(report, final_pattern)

            conn.execute(
                """
                UPDATE analyses
                SET status = ?, rejection_reason = ?, reviewer_note = ?, updated_at = ?
                WHERE analysis_id = ?
                """,
                (decision, effective_rejection, effective_note, now, analysis_id),
            )
            if decision == "confirmed":
                raw_eight_d = report.get("eight_d_draft")
                eight_d = raw_eight_d if isinstance(raw_eight_d, dict) else {}
                actions = eight_d.get("d5_corrective_actions") or []
                action_text = (
                    "; ".join(str(a).strip() for a in actions if a is not None and str(a).strip())
                    if isinstance(actions, list)
                    else str(actions).strip()
                )
                summary_txt = str(report.get("executive_summary") or "")
                corr_txt = action_text or "按工艺 SOP 执行腔室点检与验证。"

                existing = conn.execute(
                    """
                    SELECT case_id, hit_count, analysis_id FROM verified_cases
                    WHERE status = 'active'
                      AND defect_pattern = ?
                      AND COALESCE(root_step, '') = ?
                      AND COALESCE(root_tool, '') = ?
                      AND COALESCE(root_chamber, '') = ?
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (defect_pat, r_step, r_tool, r_chamber),
                ).fetchone()

                if existing is not None:
                    case_id = str(existing["case_id"])
                    merged = True
                    sig_tuple = (defect_pat, r_step, r_tool, r_chamber)
                    self._seed_missing_case_links_conn(
                        conn,
                        case_id,
                        sig_tuple,
                        str(existing["analysis_id"] or ""),
                        now,
                        exclude_analysis_id=None if was_confirmed else analysis_id,
                    )
                    already_linked = (
                        conn.execute(
                            "SELECT 1 FROM verified_case_analyses WHERE case_id = ? AND analysis_id = ?",
                            (case_id, analysis_id),
                        ).fetchone()
                        is not None
                    )
                    already_counted = already_linked or (
                        was_confirmed and str(existing["analysis_id"] or "") == analysis_id
                    )
                    if already_counted:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at)
                            VALUES (?, ?, ?)
                            """,
                            (case_id, analysis_id, now),
                        )
                        conn.execute(
                            """
                            UPDATE verified_cases
                            SET summary = ?,
                                corrective_action = ?
                            WHERE case_id = ?
                            """,
                            (summary_txt, corr_txt, case_id),
                        )
                    else:
                        conn.execute(
                            "DELETE FROM verified_case_analyses WHERE analysis_id = ? AND case_id != ?",
                            (analysis_id, case_id),
                        )
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at)
                            VALUES (?, ?, ?)
                            """,
                            (case_id, analysis_id, now),
                        )
                        # Purge non-confirmed or orphan ghost links before computing exact hit_count
                        conn.execute(
                            """
                            DELETE FROM verified_case_analyses
                            WHERE case_id = ?
                              AND NOT EXISTS (
                                  SELECT 1 FROM analyses a
                                  WHERE a.analysis_id = verified_case_analyses.analysis_id
                                    AND a.status = 'confirmed'
                              )
                            """,
                            (case_id,),
                        )
                        linked_cnt = int(
                            conn.execute(
                                "SELECT COUNT(*) AS cnt FROM verified_case_analyses WHERE case_id = ?",
                                (case_id,),
                            ).fetchone()["cnt"]
                        )
                        new_hits = max(1, linked_cnt)
                        conn.execute(
                            """
                            UPDATE verified_cases
                            SET hit_count = ?,
                                summary = ?,
                                corrective_action = ?,
                                analysis_id = ?
                            WHERE case_id = ?
                            """,
                            (new_hits, summary_txt, corr_txt, analysis_id, case_id),
                        )
                else:
                    revoked_own = conn.execute(
                        """
                        SELECT case_id FROM verified_cases
                        WHERE status = 'revoked'
                          AND case_id IN (
                              SELECT vc1.case_id FROM verified_cases vc1 WHERE vc1.analysis_id = ?
                              UNION ALL
                              SELECT vca.case_id FROM verified_case_analyses vca WHERE vca.analysis_id = ?
                          )
                          AND defect_pattern = ?
                          AND COALESCE(root_step, '') = ?
                          AND COALESCE(root_tool, '') = ?
                          AND COALESCE(root_chamber, '') = ?
                        ORDER BY created_at DESC LIMIT 1
                        """,
                        (analysis_id, analysis_id, defect_pat, r_step, r_tool, r_chamber),
                    ).fetchone()
                    if revoked_own is not None:
                        case_id = str(revoked_own["case_id"])
                        conn.execute(
                            "DELETE FROM verified_case_analyses WHERE analysis_id = ? AND case_id != ?",
                            (analysis_id, case_id),
                        )
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at)
                            VALUES (?, ?, ?)
                            """,
                            (case_id, analysis_id, now),
                        )
                        # Remove any non-confirmed or orphan ghost links on this restored case and compute exact hit_count
                        conn.execute(
                            """
                            DELETE FROM verified_case_analyses
                            WHERE case_id = ?
                              AND NOT EXISTS (
                                  SELECT 1 FROM analyses a
                                  WHERE a.analysis_id = verified_case_analyses.analysis_id
                                    AND a.status = 'confirmed'
                              )
                            """,
                            (case_id,),
                        )
                        restored_hits = max(
                            1,
                            int(
                                conn.execute(
                                    "SELECT COUNT(*) AS cnt FROM verified_case_analyses WHERE case_id = ?",
                                    (case_id,),
                                ).fetchone()["cnt"]
                            ),
                        )
                        conn.execute(
                            """
                            UPDATE verified_cases
                            SET status = 'active',
                                revoked_reason = NULL,
                                revoked_at = NULL,
                                hit_count = ?,
                                summary = ?,
                                corrective_action = ?,
                                analysis_id = ?
                            WHERE case_id = ?
                            """,
                            (restored_hits, summary_txt, corr_txt, analysis_id, case_id),
                        )
                    else:
                        for attempt in range(8):
                            hex_len = 6 if attempt < 6 else 8
                            candidate_cid = f"CASE-{uuid.uuid4().hex[:hex_len].upper()}"
                            try:
                                conn.execute(
                                    """
                                    INSERT INTO verified_cases (
                                        case_id, analysis_id, defect_pattern, root_step, root_tool,
                                        root_chamber, summary, corrective_action, status, hit_count, created_at
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', 1, ?)
                                    """,
                                    (
                                        candidate_cid,
                                        analysis_id,
                                        defect_pat,
                                        r_step,
                                        r_tool,
                                        r_chamber,
                                        summary_txt,
                                        corr_txt,
                                        now,
                                    ),
                                )
                                case_id = candidate_cid
                                break
                            except sqlite3.IntegrityError:
                                if attempt == 7:
                                    raise
                        conn.execute(
                            "DELETE FROM verified_case_analyses WHERE analysis_id = ?",
                            (analysis_id,),
                        )
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at)
                            VALUES (?, ?, ?)
                            """,
                            (case_id, analysis_id, now),
                        )
            else:
                # Rejecting an analysis must remove its case links and clean up any active verified_cases
                # it backed so RAG never retrieves conflicting CASE-* and PITFALL-* records simultaneously.
                has_explicit_case_link = (
                    conn.execute(
                        """
                        SELECT 1 FROM verified_case_analyses WHERE analysis_id = ?
                        UNION ALL
                        SELECT 1 FROM verified_cases WHERE analysis_id = ?
                        LIMIT 1
                        """,
                        (analysis_id, analysis_id),
                    ).fetchone()
                    is not None
                )
                if was_confirmed and not has_explicit_case_link:
                    # Legacy fallback: only match unlinked active cases by signature when neither this
                    # analysis nor the target case has explicit verified_case_analyses ownership.
                    active_targets = conn.execute(
                        """
                        SELECT case_id, analysis_id, hit_count, defect_pattern,
                               COALESCE(root_step, '') AS root_step,
                               COALESCE(root_tool, '') AS root_tool,
                               COALESCE(root_chamber, '') AS root_chamber,
                               0 AS has_vca_links
                        FROM verified_cases
                        WHERE COALESCE(NULLIF(TRIM(status), ''), 'active') = 'active'
                          AND defect_pattern = ?
                          AND COALESCE(root_step, '') = ?
                          AND COALESCE(root_tool, '') = ?
                          AND COALESCE(root_chamber, '') = ?
                          AND NOT EXISTS (
                              SELECT 1 FROM verified_case_analyses vca_any
                              WHERE vca_any.case_id = verified_cases.case_id
                          )
                        ORDER BY created_at DESC
                        """,
                        (defect_pat, r_step, r_tool, r_chamber),
                    ).fetchall()
                else:
                    active_targets = conn.execute(
                        """
                        SELECT case_id, analysis_id, hit_count, defect_pattern,
                               COALESCE(root_step, '') AS root_step,
                               COALESCE(root_tool, '') AS root_tool,
                               COALESCE(root_chamber, '') AS root_chamber,
                               EXISTS (
                                   SELECT 1 FROM verified_case_analyses vca_any
                                   WHERE vca_any.case_id = verified_cases.case_id
                               ) AS has_vca_links
                        FROM verified_cases
                        WHERE COALESCE(NULLIF(TRIM(status), ''), 'active') = 'active'
                          AND case_id IN (
                              SELECT vc1.case_id FROM verified_cases vc1 WHERE vc1.analysis_id = ?
                              UNION ALL
                              SELECT vca.case_id FROM verified_case_analyses vca WHERE vca.analysis_id = ?
                          )
                        ORDER BY created_at DESC
                        """,
                        (analysis_id, analysis_id),
                    ).fetchall()

                revoked_targets = conn.execute(
                    """
                    SELECT case_id, analysis_id
                    FROM verified_cases
                    WHERE status = 'revoked'
                      AND case_id IN (
                          SELECT vc1.case_id FROM verified_cases vc1 WHERE vc1.analysis_id = ?
                          UNION ALL
                          SELECT vca.case_id FROM verified_case_analyses vca WHERE vca.analysis_id = ?
                      )
                    """,
                    (analysis_id, analysis_id),
                ).fetchall()

                conn.execute(
                    "DELETE FROM verified_case_analyses WHERE analysis_id = ?",
                    (analysis_id,),
                )

                if active_targets:
                    needs_legacy_sig_scan = any(not bool(t["has_vca_links"]) for t in active_targets)
                    legacy_confirmed_candidates: list[tuple[str, tuple[str, str, str, str], set[str]]] = []
                    if needs_legacy_sig_scan:
                        # Legacy fallback only for cases without verified_case_analyses rows.
                        # Exclude analyses linked to revoked cases (or owned by another case) so
                        # manually revoked case analyses can never resurrect onto an active case.
                        remaining_confirmed_rows = conn.execute(
                            """
                            SELECT a.analysis_id, a.final_pattern, a.report_json
                            FROM analyses a
                            WHERE a.status = 'confirmed'
                              AND a.analysis_id != ?
                              AND NOT EXISTS (
                                  SELECT 1 FROM verified_case_analyses vca
                                  JOIN verified_cases vc ON vc.case_id = vca.case_id
                                  WHERE vca.analysis_id = a.analysis_id
                                    AND vc.status = 'revoked'
                              )
                              AND NOT EXISTS (
                                  SELECT 1 FROM verified_cases vc
                                  WHERE vc.analysis_id = a.analysis_id
                                    AND vc.status = 'revoked'
                              )
                            ORDER BY a.updated_at DESC, a.created_at DESC
                            """,
                            (analysis_id,),
                        ).fetchall()
                        bound_cases_by_aid: dict[str, set[str]] = {}
                        for br in conn.execute(
                            """
                            SELECT analysis_id, case_id FROM verified_case_analyses
                            UNION
                            SELECT analysis_id, case_id FROM verified_cases
                            WHERE analysis_id IS NOT NULL AND TRIM(analysis_id) != ''
                            """
                        ).fetchall():
                            b_aid = str(br["analysis_id"] or "").strip()
                            b_cid = str(br["case_id"] or "").strip()
                            if b_aid and b_cid:
                                bound_cases_by_aid.setdefault(b_aid, set()).add(b_cid)
                        for cr in remaining_confirmed_rows:
                            cr_aid = str(cr["analysis_id"])
                            c_rep = _safe_json_loads(cr["report_json"], dict, dict)
                            c_sig = _extract_case_signature(c_rep, str(cr["final_pattern"] or ""))
                            legacy_confirmed_candidates.append(
                                (cr_aid, c_sig, bound_cases_by_aid.get(cr_aid, set()))
                            )

                    revoke_note = (
                        f"关联分析 {analysis_id} 已被人工驳回"
                        + (f"（{effective_rejection}）" if effective_rejection else "")
                    )
                    for target in active_targets:
                        t_cid = str(target["case_id"])
                        t_has_vca_links = bool(target["has_vca_links"])
                        t_sig = (
                            str(target["defect_pattern"] or ""),
                            str(target["root_step"] or ""),
                            str(target["root_tool"] or ""),
                            str(target["root_chamber"] or ""),
                        )
                        linked_remaining = [
                            str(r["analysis_id"])
                            for r in conn.execute(
                                """
                                SELECT vca.analysis_id
                                FROM verified_case_analyses vca
                                JOIN analyses a ON a.analysis_id = vca.analysis_id
                                WHERE vca.case_id = ? AND a.status = 'confirmed' AND a.analysis_id != ?
                                ORDER BY a.updated_at DESC, a.created_at DESC
                                """,
                                (t_cid, analysis_id),
                            ).fetchall()
                        ]
                        if t_has_vca_links:
                            remaining_ids = list(dict.fromkeys(linked_remaining))
                        else:
                            legacy_matches = [
                                cr_aid
                                for cr_aid, c_sig, bound_cids in legacy_confirmed_candidates
                                if c_sig == t_sig and (not bound_cids or bound_cids == {t_cid})
                            ]
                            remaining_ids = list(dict.fromkeys(linked_remaining + legacy_matches))
                        for rem_aid in remaining_ids:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at)
                                VALUES (?, ?, ?)
                                """,
                                (t_cid, rem_aid, now),
                            )
                        if remaining_ids:
                            new_hits = len(remaining_ids)
                            cur_owner = str(target["analysis_id"] or "")
                            next_aid = cur_owner if (cur_owner and cur_owner in remaining_ids) else remaining_ids[0]
                            conn.execute(
                                """
                                UPDATE verified_cases
                                SET hit_count = ?, analysis_id = ?
                                WHERE case_id = ?
                                """,
                                (max(1, new_hits), next_aid, t_cid),
                            )
                        else:
                            conn.execute(
                                """
                                UPDATE verified_cases
                                SET status = 'revoked', revoked_reason = ?, revoked_at = ?
                                WHERE case_id = ?
                                """,
                                (revoke_note, now, t_cid),
                            )
                            revoked_case_ids.append(t_cid)

                for rev_t in revoked_targets:
                    r_cid = str(rev_t["case_id"])
                    rem_rows = conn.execute(
                        """
                        SELECT vca.analysis_id
                        FROM verified_case_analyses vca
                        JOIN analyses a ON a.analysis_id = vca.analysis_id
                        WHERE vca.case_id = ? AND a.status = 'confirmed' AND a.analysis_id != ?
                        ORDER BY a.updated_at DESC, a.created_at DESC
                        """,
                        (r_cid, analysis_id),
                    ).fetchall()
                    if rem_rows:
                        rem_ids = [str(r["analysis_id"]) for r in rem_rows]
                        cur_owner = str(rev_t["analysis_id"] or "")
                        next_aid = cur_owner if (cur_owner and cur_owner in rem_ids) else rem_ids[0]
                        conn.execute(
                            "UPDATE verified_cases SET hit_count = ?, analysis_id = ? WHERE case_id = ?",
                            (max(1, len(rem_ids)), next_aid, r_cid),
                        )
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

        return {
            "analysis_id": analysis_id,
            "status": decision,
            "case_id": case_id,
            "merged": merged,
            "revoked_case_ids": revoked_case_ids,
            "updated_at": now,
        }

    def _list_verified_cases_conn(
        self,
        conn: sqlite3.Connection,
        limit: int = 30,
        status: str = "active",
    ) -> list[dict[str, Any]]:
        safe_limit = 30 if isinstance(limit, bool) else max(1, min(int(limit), 200))
        if status == "all":
            # Query active and revoked buckets independently so >limit active cases never mask the revoked tab.
            active_rows = conn.execute(
                """
                SELECT * FROM verified_cases
                WHERE COALESCE(NULLIF(TRIM(status), ''), 'active') = 'active'
                ORDER BY hit_count DESC, created_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
            revoked_rows = conn.execute(
                """
                SELECT * FROM verified_cases
                WHERE status = 'revoked'
                ORDER BY COALESCE(revoked_at, created_at) DESC, created_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
            return [dict(r) for r in active_rows] + [dict(r) for r in revoked_rows]
        if status == "active":
            rows = conn.execute(
                """
                SELECT * FROM verified_cases
                WHERE COALESCE(NULLIF(TRIM(status), ''), 'active') = 'active'
                ORDER BY hit_count DESC, created_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        elif status == "revoked":
            rows = conn.execute(
                """
                SELECT * FROM verified_cases
                WHERE status = 'revoked'
                ORDER BY COALESCE(revoked_at, created_at) DESC, created_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM verified_cases WHERE status = ? ORDER BY hit_count DESC, created_at DESC LIMIT ?",
                (status, safe_limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_verified_cases(self, limit: int = 30, status: str = "active") -> list[dict[str, Any]]:
        with self._session() as conn:
            return self._list_verified_cases_conn(conn, limit=limit, status=status)

    def _get_verified_case_counts_conn(self, conn: sqlite3.Connection) -> dict[str, int]:
        rows = conn.execute(
            """
            SELECT COALESCE(NULLIF(TRIM(status), ''), 'active') AS status_key,
                   COUNT(*) AS cnt
            FROM verified_cases
            GROUP BY COALESCE(NULLIF(TRIM(status), ''), 'active')
            """
        ).fetchall()
        counts = {str(r["status_key"]): int(r["cnt"]) for r in rows}
        return {
            "active_count": counts.get("active", 0),
            "revoked_count": counts.get("revoked", 0),
        }

    def get_verified_case_counts(self) -> dict[str, int]:
        """Return active and revoked verified_cases counts via SQL COUNT aggregation."""
        with self._session() as conn:
            return self._get_verified_case_counts_conn(conn)

    def list_cases_with_counts(self, limit: int = 50, status: str = "all") -> dict[str, Any]:
        """Fetch verified cases and active/revoked totals in a single SQLite session."""
        with self._session() as conn:
            cases = self._list_verified_cases_conn(conn, limit=limit, status=status)
            counts = self._get_verified_case_counts_conn(conn)
            return {
                "cases": cases,
                "active_count": counts["active_count"],
                "revoked_count": counts["revoked_count"],
            }

    def revoke_verified_case(self, case_id: str, reason: str | None = "误操作或结论已过时") -> dict[str, Any]:
        now = _utc_now()
        safe_reason = reason.strip() if isinstance(reason, str) and reason.strip() else "误操作或结论已过时"
        conn = self._connect_autocommit()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT case_id FROM verified_cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise KeyError(f"Case '{case_id}' not found.")
            conn.execute(
                """
                UPDATE verified_cases
                SET status = 'revoked', revoked_reason = ?, revoked_at = ?
                WHERE case_id = ?
                """,
                (safe_reason, now, case_id),
            )
            updated = conn.execute("SELECT * FROM verified_cases WHERE case_id = ?", (case_id,)).fetchone()
            conn.execute("COMMIT")
            return dict(updated)
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def restore_verified_case(self, case_id: str) -> dict[str, Any]:
        conn = self._connect_autocommit()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT case_id, analysis_id, defect_pattern,
                       COALESCE(root_step, '') AS root_step,
                       COALESCE(root_tool, '') AS root_tool,
                       COALESCE(root_chamber, '') AS root_chamber,
                       COALESCE(NULLIF(TRIM(status), ''), 'active') AS status
                FROM verified_cases
                WHERE case_id = ?
                """,
                (case_id,),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise KeyError(f"Case '{case_id}' not found.")

            backing_aid = str(row["analysis_id"] or "").strip()
            linked_aids = [
                str(r["analysis_id"]).strip()
                for r in conn.execute(
                    "SELECT analysis_id FROM verified_case_analyses WHERE case_id = ?",
                    (case_id,),
                ).fetchall()
                if str(r["analysis_id"] or "").strip()
            ]
            candidate_aids = list(dict.fromkeys(([backing_aid] if backing_aid else []) + linked_aids))
            confirmed_ids: list[str] = []
            rejected_ids: list[str] = []
            non_confirmed_ids: list[tuple[str, str]] = []
            if candidate_aids:
                placeholders = ",".join("?" for _ in candidate_aids)
                ana_rows = conn.execute(
                    f"""
                    SELECT analysis_id, status
                    FROM analyses
                    WHERE analysis_id IN ({placeholders})
                    ORDER BY updated_at DESC, created_at DESC
                    """,
                    candidate_aids,
                ).fetchall()
                for ar in ana_rows:
                    st = str(ar["status"] or "").strip()
                    aid_str = str(ar["analysis_id"])
                    if st == "confirmed":
                        confirmed_ids.append(aid_str)
                    elif st == "rejected":
                        rejected_ids.append(aid_str)
                    else:
                        non_confirmed_ids.append((aid_str, st))

            if not confirmed_ids:
                conn.execute("ROLLBACK")
                if rejected_ids:
                    raise ReviewStateError(
                        f"案例 {case_id} 关联的分析 {rejected_ids[0]} 已被人工驳回（已写入避坑记忆 PITFALL-*），"
                        "不允许直接恢复以防记忆污染；请先在审阅队列重新确认该分析。"
                    )
                if non_confirmed_ids:
                    bad_aid, bad_st = non_confirmed_ids[0]
                    raise ReviewStateError(
                        f"案例 {case_id} 关联的分析 {bad_aid} 当前状态为 {bad_st or 'unknown'}（非 confirmed），"
                        "不允许直接恢复未经人工确认的案例；请先在审阅队列确认该分析。"
                    )
                raise ReviewStateError(
                    f"案例 {case_id} 缺少已人工确认（confirmed）的底层分析记录，不允许直接恢复以防注入无来源记忆。"
                )

            dup = conn.execute(
                """
                SELECT case_id FROM verified_cases
                WHERE COALESCE(NULLIF(TRIM(status), ''), 'active') = 'active'
                  AND case_id != ?
                  AND defect_pattern = ?
                  AND COALESCE(root_step, '') = ?
                  AND COALESCE(root_tool, '') = ?
                  AND COALESCE(root_chamber, '') = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (
                    case_id,
                    str(row["defect_pattern"] or ""),
                    str(row["root_step"] or ""),
                    str(row["root_tool"] or ""),
                    str(row["root_chamber"] or ""),
                ),
            ).fetchone()
            if dup is not None:
                conn.execute("ROLLBACK")
                raise ReviewStateError(
                    f"同缺陷模式与根因机台签名已存在生效案例 {dup['case_id']}，"
                    f"不允许重复恢复 {case_id} 以防案例库冲突。"
                )

            confirmed_set = set(confirmed_ids)
            stale_linked_ids = [aid for aid in linked_aids if aid not in confirmed_set]
            if stale_linked_ids:
                placeholders = ",".join("?" for _ in stale_linked_ids)
                conn.execute(
                    f"DELETE FROM verified_case_analyses WHERE case_id = ? AND analysis_id IN ({placeholders})",
                    [case_id, *stale_linked_ids],
                )
            now_restore = _utc_now()
            for c_aid in confirmed_ids:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO verified_case_analyses (case_id, analysis_id, linked_at)
                    VALUES (?, ?, ?)
                    """,
                    (case_id, c_aid, now_restore),
                )
            next_owner = backing_aid if backing_aid in confirmed_set else confirmed_ids[0]
            conn.execute(
                """
                UPDATE verified_cases
                SET status = 'active',
                    revoked_reason = NULL,
                    revoked_at = NULL,
                    hit_count = ?,
                    analysis_id = ?
                WHERE case_id = ?
                """,
                (max(1, len(confirmed_ids)), next_owner, case_id),
            )
            updated = conn.execute("SELECT * FROM verified_cases WHERE case_id = ?", (case_id,)).fetchone()
            conn.execute("COMMIT")
            return dict(updated)
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def archive_fdc_case(
        self,
        chunk_id: str,
        title: str,
        subsystem: str,
        body: str,
        reason: str = "误操作或结论已过时",
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._session() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO fdc_case_archive (
                    chunk_id, title, subsystem, body, status, revoked_reason, revoked_at, updated_at
                ) VALUES (?, ?, ?, ?, 'revoked', ?, ?, ?)
                """,
                (chunk_id, title, subsystem or "vacuum_pressure", body, reason.strip() or "误操作或结论已过时", now, now),
            )
            row = conn.execute("SELECT * FROM fdc_case_archive WHERE chunk_id = ?", (chunk_id,)).fetchone()
            return dict(row)

    def list_revoked_fdc_cases(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM fdc_case_archive WHERE status = 'revoked' ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_archived_fdc_case(self, chunk_id: str) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM fdc_case_archive WHERE chunk_id = ?", (chunk_id,)).fetchone()
            return dict(row) if row is not None else None

    def mark_fdc_case_restored(self, chunk_id: str) -> None:
        now = _utc_now()
        with self._session() as conn:
            conn.execute(
                "UPDATE fdc_case_archive SET status = 'active', revoked_reason = NULL, revoked_at = NULL, updated_at = ? WHERE chunk_id = ?",
                (now, chunk_id),
            )

    def rollback_fdc_case_archive(self, chunk_id: str, previous_row: dict[str, Any] | None) -> None:
        """Restore prior fdc_case_archive state (or delete newly written row) when upstream FDC delete fails."""
        with self._session() as conn:
            if previous_row is None:
                conn.execute("DELETE FROM fdc_case_archive WHERE chunk_id = ?", (chunk_id,))
            else:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO fdc_case_archive (
                        chunk_id, title, subsystem, body, status, revoked_reason, revoked_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(previous_row.get("chunk_id") or chunk_id),
                        str(previous_row.get("title") or chunk_id),
                        str(previous_row.get("subsystem") or "vacuum_pressure"),
                        str(previous_row.get("body") or ""),
                        str(previous_row.get("status") or "active"),
                        previous_row.get("revoked_reason"),
                        previous_row.get("revoked_at"),
                        str(previous_row.get("updated_at") or _utc_now()),
                    ),
                )

    def get_observability_summary(
        self,
        max_daily_llm_calls: int = 500,
        max_daily_vlm_calls: int = 200,
        trend_limit: int = 14,
        days_limit: int = 7,
    ) -> dict[str, Any]:
        """Aggregate daily LLM/VLM quota headroom, routing/HITL ratios, and recent latency/token trends."""
        safe_trend_limit = max(1, min(int(trend_limit), 50))
        safe_days_limit = max(1, min(int(days_limit), 30))
        llm_limit = max(0, int(max_daily_llm_calls))
        vlm_limit = max(0, int(max_daily_vlm_calls))
        today = _utc_today()

        with self._session() as conn:
            today_row = conn.execute(
                "SELECT llm_calls, vlm_calls, total_tokens FROM daily_usage WHERE usage_date = ?",
                (today,),
            ).fetchone()
            llm_used = int(today_row["llm_calls"]) if today_row else 0
            vlm_used = int(today_row["vlm_calls"]) if today_row else 0
            today_tokens = int(today_row["total_tokens"]) if today_row else 0

            status_rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM analyses GROUP BY status"
            ).fetchall()
            status_counts: dict[str, int] = {}
            for r in status_rows:
                key = str(r["status"] or "").strip() or "unknown"
                status_counts[key] = status_counts.get(key, 0) + int(r["cnt"])

            route_rows = conn.execute(
                "SELECT vision_route, COUNT(*) AS cnt FROM analyses GROUP BY vision_route"
            ).fetchall()
            route_counts: dict[str, int] = {}
            for r in route_rows:
                key = str(r["vision_route"] or "").strip() or "unknown"
                route_counts[key] = route_counts.get(key, 0) + int(r["cnt"])

            recent_rows = conn.execute(
                """
                SELECT analysis_id, wafer_id, lot_id, vision_route, status, usage_json, created_at
                FROM analyses
                ORDER BY created_at DESC, rowid DESC
                LIMIT 200
                """
            ).fetchall()

            daily_rows = conn.execute(
                """
                SELECT usage_date, llm_calls, vlm_calls, total_tokens
                FROM daily_usage
                ORDER BY usage_date DESC
                LIMIT ?
                """,
                (safe_days_limit,),
            ).fetchall()

        total_analyses = sum(status_counts.values())
        fast_pass_count = status_counts.get("fast_pass", 0)
        confirmed_count = status_counts.get("confirmed", 0)
        rejected_count = status_counts.get("rejected", 0)
        pending_count = status_counts.get("pending_review", 0)
        reviewed_count = confirmed_count + rejected_count

        vlm_reviewed_count = route_counts.get("vlm_reviewed", 0)
        vlm_triggered_count = vlm_reviewed_count + route_counts.get("text_fallback", 0)

        latencies: list[float] = []
        fast_latencies: list[float] = []
        deep_latencies: list[float] = []
        tokens_list: list[int] = []
        total_cost_cny = 0.0
        trend_desc: list[dict[str, Any]] = []

        for idx, r in enumerate(recent_rows):
            usage_obj = _safe_json_loads(r["usage_json"], dict, dict)

            raw_lat = usage_obj.get("total_latency_ms")
            lat_val: float | None = None
            if isinstance(raw_lat, (int, float)) and not isinstance(raw_lat, bool) and math.isfinite(raw_lat) and raw_lat >= 0:
                lat_val = round(float(raw_lat), 1)
                latencies.append(lat_val)
                if r["vision_route"] == "onnx_fast_pass" or r["status"] == "fast_pass":
                    fast_latencies.append(lat_val)
                else:
                    deep_latencies.append(lat_val)

            raw_tok = usage_obj.get("total_tokens", 0)
            tok_val = _safe_nonneg_int(raw_tok)
            tokens_list.append(tok_val)

            raw_cost = usage_obj.get("estimated_cost_cny", 0.0)
            cost_val = float(raw_cost) if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) and math.isfinite(raw_cost) and raw_cost >= 0 else 0.0
            total_cost_cny += cost_val

            if idx < safe_trend_limit:
                trend_desc.append(
                    {
                        "analysis_id": str(r["analysis_id"]),
                        "wafer_id": str(r["wafer_id"] or ""),
                        "lot_id": str(r["lot_id"] or ""),
                        "vision_route": str(r["vision_route"] or "unknown"),
                        "status": str(r["status"] or "unknown"),
                        "latency_ms": lat_val if lat_val is not None else 0.0,
                        "total_tokens": tok_val,
                        "prompt_tokens": _safe_nonneg_int(usage_obj.get("prompt_tokens")),
                        "completion_tokens": _safe_nonneg_int(usage_obj.get("completion_tokens")),
                        "llm_calls": _safe_nonneg_int(usage_obj.get("llm_calls")),
                        "vlm_calls": _safe_nonneg_int(usage_obj.get("vlm_calls")),
                        "estimated_cost_cny": round(cost_val, 4),
                        "created_at": str(r["created_at"]),
                    }
                )

        p95_latency_ms: float | None = None
        if latencies:
            sorted_lat = sorted(latencies)
            p95_idx = min(len(sorted_lat) - 1, max(0, int(math.ceil(0.95 * len(sorted_lat))) - 1))
            p95_latency_ms = round(sorted_lat[p95_idx], 1)

        return {
            "daily_quota": {
                "usage_date": today,
                "llm_used": llm_used,
                "llm_limit": llm_limit,
                "llm_remaining": max(0, llm_limit - llm_used),
                "llm_utilization_pct": round((llm_used / llm_limit) * 100.0, 1) if llm_limit > 0 else 0.0,
                "vlm_used": vlm_used,
                "vlm_limit": vlm_limit,
                "vlm_remaining": max(0, vlm_limit - vlm_used),
                "vlm_utilization_pct": round((vlm_used / vlm_limit) * 100.0, 1) if vlm_limit > 0 else 0.0,
                "today_tokens": today_tokens,
            },
            "routing_and_hitl": {
                "total_analyses": total_analyses,
                "fast_pass_count": fast_pass_count,
                "fast_pass_rate_pct": round((fast_pass_count / total_analyses) * 100.0, 1) if total_analyses > 0 else 0.0,
                "vlm_reviewed_count": vlm_reviewed_count,
                "vlm_routed_rate_pct": round((vlm_reviewed_count / total_analyses) * 100.0, 1) if total_analyses > 0 else 0.0,
                "vlm_triggered_count": vlm_triggered_count,
                "vlm_triggered_rate_pct": round((vlm_triggered_count / total_analyses) * 100.0, 1) if total_analyses > 0 else 0.0,
                "pending_count": pending_count,
                "confirmed_count": confirmed_count,
                "rejected_count": rejected_count,
                "reviewed_count": reviewed_count,
                "confirmation_rate_pct": round((confirmed_count / reviewed_count) * 100.0, 1) if reviewed_count > 0 else None,
                "vision_route_breakdown": route_counts,
            },
            "performance": {
                "sample_size": len(recent_rows),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
                "p95_latency_ms": p95_latency_ms,
                "fast_pass_avg_latency_ms": round(sum(fast_latencies) / len(fast_latencies), 1) if fast_latencies else None,
                "deep_avg_latency_ms": round(sum(deep_latencies) / len(deep_latencies), 1) if deep_latencies else None,
                "avg_tokens": round(sum(tokens_list) / len(tokens_list), 1) if tokens_list else None,
                "total_cost_cny": round(total_cost_cny, 4),
            },
            "recent_trend": list(reversed(trend_desc)),
            "daily_history": [
                {
                    "usage_date": str(r["usage_date"]),
                    "llm_calls": int(r["llm_calls"]),
                    "vlm_calls": int(r["vlm_calls"]),
                    "total_tokens": int(r["total_tokens"]),
                }
                for r in reversed(daily_rows)
            ],
        }
