from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.agent.bad_case_replay import load_bad_cases_jsonl, run_bad_case_replay
from app.analytics.duckdb_store import YmsDuckDBStore
from app.config import get_settings
from app.db.sqlite_store import YmsSqliteStore


def export_bad_cases_jsonl(sqlite_store: YmsSqliteStore, out_path: Path, limit: int = 200) -> int:
    """Export rejected analyses as structured JSONL for offline regression and prompt iteration."""
    cases = sqlite_store.list_rejected_bad_cases(limit=limit)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item, ensure_ascii=False) for item in cases]
    content = "\n".join(lines) + ("\n" if lines else "")
    out_path.write_text(content, encoding="utf-8")
    return len(cases)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Structured bad-case JSONL export and deterministic offline replay evaluation."
    )
    parser.add_argument("--jsonl", type=Path, default=None, help="Optional exported bad-cases JSONL file to replay.")
    parser.add_argument(
        "--export-jsonl",
        type=Path,
        default=None,
        help="Optional output path to export structured bad-cases JSONL from SQLite.",
    )
    parser.add_argument("--limit", type=int, default=50, help="Maximum bad cases to replay (default: 50).")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON replay report.")
    args = parser.parse_args(argv)

    cfg = get_settings()
    sdb = YmsSqliteStore.from_settings(cfg)
    ddb = YmsDuckDBStore.from_settings(cfg)

    exported_count: int | None = None
    if args.export_jsonl is not None:
        exported_count = export_bad_cases_jsonl(sdb, args.export_jsonl, limit=args.limit)

    bad_cases = load_bad_cases_jsonl(args.jsonl, limit=args.limit) if args.jsonl is not None else None
    report = run_bad_case_replay(sdb, ddb, cfg, bad_cases=bad_cases, limit=args.limit)
    if exported_count is not None:
        report["exported_jsonl"] = str(args.export_jsonl)
        report["exported_count"] = exported_count

    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return report


if __name__ == "__main__":
    main()
