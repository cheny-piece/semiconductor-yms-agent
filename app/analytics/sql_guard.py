from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.dialects.duckdb import DuckDB as DuckDBDialect
from sqlglot.tokens import TokenType

_DUCKDB_DIALECT = DuckDBDialect()

ALLOWED_VIEW_COLUMNS: dict[str, frozenset[str]] = {
    "v_wafer_summary": frozenset(
        {
            "wafer_id",
            "lot_id",
            "slot_no",
            "product_code",
            "yield_pct",
            "total_dies",
            "fail_dies",
            "is_abnormal",
            "true_pattern",
            "is_composite",
            "created_date",
        }
    ),
    "v_lot_routing": frozenset(
        {
            "lot_id",
            "wafer_id",
            "step_seq",
            "step_id",
            "tool_id",
            "chamber_id",
            "recipe_id",
            "process_time",
        }
    ),
    "v_tool_history": frozenset(
        {
            "stat_date",
            "step_id",
            "tool_id",
            "chamber_id",
            "processed_wafers",
            "avg_yield_pct",
            "rf_hours_since_pm",
            "pm_event",
        }
    ),
    "v_wat_metrics": frozenset(
        {
            "wafer_id",
            "lot_id",
            "vt_nmos_mv",
            "contact_res_ohm",
            "gate_ox_bdv_v",
            "edge_cd_nm",
        }
    ),
}

ALLOWED_VIEWS: frozenset[str] = frozenset(ALLOWED_VIEW_COLUMNS.keys())

_EXTRA_FORBIDDEN_NODES = tuple(
    cls
    for name in ("Unnest", "Explode", "ExplodeOuter", "Posexplode", "Lateral")
    if (cls := getattr(exp, name, None)) is not None
)

FORBIDDEN_NODES = (
    exp.Drop,
    exp.Delete,
    exp.Update,
    exp.Insert,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Copy,
    exp.Pragma,
    exp.Grant,
    exp.Revoke,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.LoadData,
    *_EXTRA_FORBIDDEN_NODES,
)

FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_text",
        "read_blob",
        "read_xlsx",
        "glob",
        "duckdb_settings",
        "duckdb_databases",
        "duckdb_extensions",
        "duckdb_tables",
        "duckdb_views",
        "duckdb_columns",
        "duckdb_schemas",
        "duckdb_memory",
        "duckdb_types",
        "duckdb_functions",
        "pragma_database_list",
        "pragma_table_info",
        "current_setting",
        "set_config",
        "getenv",
        "http_get",
        "load_extension",
        "install_extension",
        "query",
        "query_table",
        "sqlite_scan",
        "sqlite_attach",
        "postgres_scan",
        "generate_series",
        "generate_subscripts",
        "range",
        "list_range",
        "array_range",
        "list_resize",
        "array_resize",
        "lpad",
        "rpad",
        "pad",
        "bar",
        "bitstring",
        "repeat",
        "string_repeat",
        "printf",
        "format",
        "space",
        "which_secret",
        "create_sort_key",
        "csv_scan",
        "list_files",
        "version",
        "current_database",
        "current_schema",
        "current_schemas",
        "unnest",
        "explode",
        "explode_outer",
        "posexplode",
        "flatten",
        "list_duplicate",
        "array_duplicate",
    }
)

FORBIDDEN_FUNCTION_PREFIXES: tuple[str, ...] = (
    "read_",
    "duckdb_",
    "pragma_",
    "sqlite_",
    "postgres_",
    "mysql_",
    "http_",
    "parquet_",
    "iceberg_",
    "delta_",
    "sniff_",
)

FORBIDDEN_FUNCTION_SUFFIXES: tuple[str, ...] = (
    "_scan",
    "_attach",
    "_secret",
    "_secrets",
)

FORBIDDEN_FUNC_CLASSES: frozenset[str] = frozenset(
    {
        "explodinggenerateseries",
        "generateseries",
        "arrayrange",
        "repeat",
        "pad",
        "lpad",
        "rpad",
        "listresize",
        "bar",
        "printf",
        "format",
        "space",
        "unnest",
        "explode",
        "explodeouter",
        "posexplode",
        "flatten",
    }
)


def _is_forbidden_function_name(fn_name: str) -> bool:
    if not fn_name:
        return False
    return (
        fn_name in FORBIDDEN_FUNCTIONS
        or fn_name.startswith(FORBIDDEN_FUNCTION_PREFIXES)
        or fn_name.endswith(FORBIDDEN_FUNCTION_SUFFIXES)
    )

DANGEROUS_KEYWORDS: frozenset[str] = frozenset(
    {
        "ATTACH",
        "DETACH",
        "COPY",
        "EXPORT",
        "IMPORT",
        "PRAGMA",
        "INSTALL",
        "LOAD",
        "CALL",
        "EXECUTE",
        "PREPARE",
        "VACUUM",
        "CHECKPOINT",
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "CREATE",
        "TRUNCATE",
        "MERGE",
    }
)


def _check_dangerous_keywords(cleaned: str) -> None:
    """Scan SQL tokens for dangerous write/DDL/system keywords while ignoring string literals and comments."""
    try:
        tokens = _DUCKDB_DIALECT.tokenize(cleaned)
    except Exception as exc:
        raise SqlGuardError(f"SQL syntax parse error: {exc}") from exc

    for tok in tokens:
        if tok.token_type in (TokenType.STRING, TokenType.IDENTIFIER):
            continue
        if tok.text.upper() in DANGEROUS_KEYWORDS:
            raise SqlGuardError("SQL contains forbidden write/DDL/system keywords.")


def _unwrap_parens(expr: exp.Expression) -> exp.Expression:
    cur = expr
    while isinstance(cur, exp.Paren) and isinstance(cur.this, exp.Expression):
        cur = cur.this
    return cur


def _collect_direct_columns(expr: exp.Expression) -> list[exp.Column]:
    """Collect column references in a join predicate without descending into nested SELECT subqueries."""
    cols: list[exp.Column] = []

    def _walk(node: exp.Expression) -> None:
        if isinstance(node, (exp.Select, exp.Union, exp.Subquery)):
            return
        if isinstance(node, exp.Column):
            cols.append(node)
            return
        for value in node.args.values():
            if isinstance(value, exp.Expression):
                _walk(value)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, exp.Expression):
                        _walk(item)

    _walk(expr)
    return cols


def _iter_or_disjuncts(expr: exp.Expression) -> list[exp.Expression]:
    unwrapped = _unwrap_parens(expr)
    if isinstance(unwrapped, exp.Or):
        out: list[exp.Expression] = []
        if isinstance(unwrapped.this, exp.Expression):
            out.extend(_iter_or_disjuncts(unwrapped.this))
        if isinstance(unwrapped.expression, exp.Expression):
            out.extend(_iter_or_disjuncts(unwrapped.expression))
        return out
    return [unwrapped]


def _iter_and_conjuncts(expr: exp.Expression) -> list[exp.Expression]:
    unwrapped = _unwrap_parens(expr)
    if isinstance(unwrapped, exp.And):
        out: list[exp.Expression] = []
        if isinstance(unwrapped.this, exp.Expression):
            out.extend(_iter_and_conjuncts(unwrapped.this))
        if isinstance(unwrapped.expression, exp.Expression):
            out.extend(_iter_and_conjuncts(unwrapped.expression))
        return out
    return [unwrapped]


def _extract_source_alias_and_view(source: exp.Expression | None) -> tuple[str | None, str | None]:
    """Return (lowercased alias_or_name, lowercased base allowed view name or None)."""
    if source is None:
        return None, None
    alias = (source.alias_or_name or "").strip().lower() or None
    if isinstance(source, exp.Table):
        raw_name = (source.name or "").strip().lower()
        base_view = raw_name if raw_name in ALLOWED_VIEW_COLUMNS else None
        return alias or raw_name or None, base_view
    return alias, None


def _side_table_possibilities(
    cols: list[exp.Column],
    *,
    rhs_alias: str | None,
    rhs_base_view: str | None,
    prior_views: dict[str, str | None] | None,
) -> tuple[bool, bool]:
    """Return (can_reference_rhs, can_reference_prior) for one side of a JOIN equality predicate."""
    qual_tables = {c.table.lower() for c in cols if c.table}
    unq_names = {(c.name or "").lower() for c in cols if not c.table and (c.name or "").strip()}

    can_rhs = False
    can_prior = False

    if rhs_alias:
        if rhs_alias in qual_tables:
            can_rhs = True
        if prior_views is not None:
            prior_aliases = set(prior_views.keys())
            if qual_tables & prior_aliases:
                can_prior = True
        elif qual_tables - {rhs_alias}:
            can_prior = True

        if unq_names:
            # Never conservatively assume unqualified columns belong to an opaque CTE/subquery:
            # require explicit alias qualification whenever either side involves a non-base-view source.
            has_known_rhs = rhs_base_view in ALLOWED_VIEW_COLUMNS
            has_known_prior = bool(prior_views) and all(v in ALLOWED_VIEW_COLUMNS for v in prior_views.values())
            if has_known_rhs and has_known_prior:
                rhs_cols = ALLOWED_VIEW_COLUMNS[rhs_base_view]  # type: ignore[index]
                prior_cols: set[str] = set()
                for v in prior_views.values():  # type: ignore[union-attr]
                    if v in ALLOWED_VIEW_COLUMNS:
                        prior_cols.update(ALLOWED_VIEW_COLUMNS[v])
                if any(name in rhs_cols and name not in prior_cols for name in unq_names):
                    can_rhs = True
                if any(name in prior_cols and name not in rhs_cols for name in unq_names):
                    can_prior = True

    return can_rhs, can_prior


_SIMPLE_SINGLE_ARG_KEY_TRANSFORMS = (
    exp.Lower,
    exp.Upper,
    exp.Date,
    exp.Year,
    exp.Month,
    exp.Day,
)

_ALLOWED_CAST_BASE_TYPES: frozenset[str] = frozenset(
    {
        "VARCHAR",
        "TEXT",
        "CHAR",
        "NCHAR",
        "NVARCHAR",
        "BPCHAR",
        "STRING",
        "TINYINT",
        "SMALLINT",
        "INT",
        "INTEGER",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINT",
        "UINTEGER",
        "UBIGINT",
        "UHUGEINT",
        "INT1",
        "INT2",
        "INT4",
        "INT8",
        "INT128",
        "FLOAT",
        "DOUBLE",
        "REAL",
        "DECIMAL",
        "NUMERIC",
        "DATE",
        "TIME",
        "TIMETZ",
        "TIMESTAMP",
        "TIMESTAMPNTZ",
        "TIMESTAMPTZ",
        "TIMESTAMPLTZ",
        "TIMESTAMP_S",
        "TIMESTAMP_MS",
        "TIMESTAMP_NS",
        "DATETIME",
        "UUID",
    }
)

_ALLOWED_DATE_TRUNC_UNITS: frozenset[str] = frozenset(
    {
        "year",
        "quarter",
        "month",
        "week",
        "day",
        "hour",
        "minute",
        "second",
        "millisecond",
        "microsecond",
    }
)

# Require at least one real date/time directive (excluding constant text, %%, %C century, %p AM/PM, %n/%t)
_VALID_STRFTIME_SPEC_CHARS: frozenset[str] = frozenset("YymdHjIMSFTsWUVGgxXcBbhkelufzZ")
_STRFTIME_FLAGS: frozenset[str] = frozenset("-_0^#")


def _is_scalar_key_literal(expr: exp.Expression) -> bool:
    unwrapped = _unwrap_parens(expr)
    if isinstance(unwrapped, exp.Literal):
        return True
    if isinstance(unwrapped, exp.Neg) and isinstance(unwrapped.this, exp.Literal):
        return True
    return False


def _extract_int_literal(expr: exp.Expression | None) -> int | None:
    if not isinstance(expr, exp.Expression):
        return None
    node = _unwrap_parens(expr)
    sign = 1
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Expression):
        sign = -1
        node = _unwrap_parens(node.this)
    if isinstance(node, exp.Literal) and node.is_int:
        try:
            return sign * int(node.this)
        except (TypeError, ValueError):
            return None
    return None


def _extract_positive_int_literal(expr: exp.Expression | None) -> int | None:
    val = _extract_int_literal(expr)
    return val if (val is not None and val >= 1) else None


def _extract_string_literal(expr: exp.Expression | None) -> str | None:
    if not isinstance(expr, exp.Expression):
        return None
    node = _unwrap_parens(expr)
    if isinstance(node, exp.Literal) and node.is_string:
        return str(node.this)
    return None


def _extract_unit_name(expr: exp.Expression | None) -> str | None:
    literal = _extract_string_literal(expr)
    if literal is not None:
        return literal.strip().lower()
    if isinstance(expr, exp.Expression):
        node = _unwrap_parens(expr)
        if isinstance(node, exp.Var) and node.name:
            return str(node.name).strip().lower()
    return None


def _is_valid_strftime_format(expr: exp.Expression | None) -> bool:
    fmt = _extract_string_literal(expr)
    if not fmt:
        return False
    i = 0
    n = len(fmt)
    while i < n:
        if fmt[i] == "%":
            i += 1
            if i < n and fmt[i] == "%":
                i += 1
                continue
            if i < n and fmt[i] in _STRFTIME_FLAGS:
                i += 1
            if i < n and fmt[i] in _VALID_STRFTIME_SPEC_CHARS:
                return True
        else:
            i += 1
    return False


def _is_safe_join_cast_type(target_type: exp.Expression | None) -> bool:
    if not isinstance(target_type, exp.DataType):
        return False
    raw_type = target_type.this
    type_name = str(raw_type.name if hasattr(raw_type, "name") else raw_type or "").strip().upper()
    if type_name not in _ALLOWED_CAST_BASE_TYPES:
        return False
    # Reject lossy zero-length / negative-length types such as VARCHAR(0), CHAR(0), DECIMAL(0, 0)
    for idx, param in enumerate(target_type.expressions):
        val_expr: exp.Expression | None = param if isinstance(param, exp.Expression) else None
        while isinstance(val_expr, exp.Expression) and not isinstance(val_expr, (exp.Literal, exp.Neg)):
            inner = val_expr.this
            if not isinstance(inner, exp.Expression):
                break
            val_expr = inner
        dim = _extract_int_literal(val_expr)
        if dim is not None:
            if dim < 0:
                return False
            if idx == 0 and dim == 0:
                return False
    return True


def _is_valid_join_key_operand(expr: exp.Expression) -> bool:
    """Return True iff expr is a real column or safe deterministic scalar key transform (never lossy/constant-folded)."""
    node = _unwrap_parens(expr)
    if isinstance(node, exp.Column):
        return True
    if isinstance(node, _SIMPLE_SINGLE_ARG_KEY_TRANSFORMS):
        return isinstance(node.this, exp.Expression) and _is_valid_join_key_operand(node.this)
    if isinstance(node, exp.TryCast):
        # TRY_CAST silently maps unparseable values to NULL, allowing COALESCE(TRY_CAST(...), 0) Cartesian folding.
        return False
    if isinstance(node, exp.Cast):
        if bool(node.args.get("safe")):
            return False
        return (
            isinstance(node.this, exp.Expression)
            and _is_valid_join_key_operand(node.this)
            and _is_safe_join_cast_type(node.to)
        )
    if isinstance(node, exp.Trim):
        if not isinstance(node.this, exp.Expression) or not _is_valid_join_key_operand(node.this):
            return False
        if node.expression is not None:
            chars = _extract_string_literal(node.expression)
            if chars is None or len(chars) > 4:
                return False
        return True
    if isinstance(node, (exp.Left, exp.Right)):
        return (
            isinstance(node.this, exp.Expression)
            and _is_valid_join_key_operand(node.this)
            and _extract_positive_int_literal(node.expression) is not None
        )
    if isinstance(node, exp.Substring):
        if not isinstance(node.this, exp.Expression) or not _is_valid_join_key_operand(node.this):
            return False
        start_val = _extract_int_literal(node.args.get("start"))
        if start_val is None or start_val == 0 or abs(start_val) > 64:
            return False
        length_arg = node.args.get("length")
        if length_arg is not None and _extract_positive_int_literal(length_arg) is None:
            return False
        return True
    if isinstance(node, exp.TimeToStr):
        this_arg = node.this
        fmt_arg = node.args.get("format") or node.expression
        if not isinstance(this_arg, exp.Expression) or not isinstance(fmt_arg, exp.Expression):
            return False
        if _is_valid_join_key_operand(this_arg) and _is_valid_strftime_format(fmt_arg):
            return True
        if _is_valid_join_key_operand(fmt_arg) and _is_valid_strftime_format(this_arg):
            return True
        return False
    if isinstance(node, (exp.DateTrunc, exp.TimestampTrunc)):
        unit_str = _extract_unit_name(node.args.get("unit"))
        if not unit_str or unit_str not in _ALLOWED_DATE_TRUNC_UNITS:
            return False
        return isinstance(node.this, exp.Expression) and _is_valid_join_key_operand(node.this)
    if isinstance(node, (exp.StrToTime, exp.StrToDate)):
        if not isinstance(node.this, exp.Expression) or not _is_valid_join_key_operand(node.this):
            return False
        fmt_arg = node.args.get("format") or node.expression
        if fmt_arg is not None and not _is_valid_strftime_format(fmt_arg):
            return False
        return True
    if isinstance(node, exp.Coalesce):
        # First argument must itself be a real key operand; leading constant literal like COALESCE('x', col)
        # short-circuits to a constant and collapses the JOIN into a Cartesian product.
        if not isinstance(node.this, exp.Expression) or not _is_valid_join_key_operand(node.this):
            return False
        for extra in node.expressions:
            if not isinstance(extra, exp.Expression):
                return False
            if not (_is_valid_join_key_operand(extra) or _is_scalar_key_literal(extra) or isinstance(_unwrap_parens(extra), exp.Null)):
                return False
        return True
    if isinstance(node, (exp.Concat, exp.DPipe)):
        parts: list[exp.Expression] = []
        if isinstance(node, exp.DPipe):
            if isinstance(node.this, exp.Expression):
                parts.append(node.this)
            if isinstance(node.expression, exp.Expression):
                parts.append(node.expression)
        else:
            parts.extend(e for e in node.expressions if isinstance(e, exp.Expression))
        if not parts:
            return False
        has_key = False
        for part in parts:
            if _is_valid_join_key_operand(part):
                has_key = True
            elif not _is_scalar_key_literal(part):
                return False
        return has_key
    if isinstance(node, (exp.Add, exp.Sub)):
        # Allow simple offset joins like `a.slot_no + 1 = b.slot_no` while rejecting `a.slot_no - a.slot_no`.
        if not isinstance(node.this, exp.Expression) or not isinstance(node.expression, exp.Expression):
            return False
        lhs_key = _is_valid_join_key_operand(node.this)
        rhs_key = _is_valid_join_key_operand(node.expression)
        if lhs_key and _is_scalar_key_literal(node.expression):
            return True
        if isinstance(node, exp.Add) and rhs_key and _is_scalar_key_literal(node.this):
            return True
        return False
    return False


def _is_cross_table_join_predicate(
    expr: exp.Expression,
    *,
    rhs_alias: str | None = None,
    rhs_base_view: str | None = None,
    prior_views: dict[str, str | None] | None = None,
) -> bool:
    """Return True iff expr is an equality predicate relating the joined RHS table to a distinct prior table."""
    node = _unwrap_parens(expr)
    if isinstance(node, exp.Or):
        disjuncts = _iter_or_disjuncts(node)
        return bool(disjuncts) and all(
            _branch_has_cross_table_join(
                d,
                rhs_alias=rhs_alias,
                rhs_base_view=rhs_base_view,
                prior_views=prior_views,
            )
            for d in disjuncts
        )
    # Reject NullSafeEQ (IS NOT DISTINCT FROM / <=>) as a primary JOIN equality because NULL=NULL pairs explode sparse columns
    if not isinstance(node, exp.EQ):
        return False
    if not isinstance(node.left, exp.Expression) or not isinstance(node.right, exp.Expression):
        return False
    left = _unwrap_parens(node.left)
    right = _unwrap_parens(node.right)
    if left == right:
        return False
    if not _is_valid_join_key_operand(left) or not _is_valid_join_key_operand(right):
        return False
    left_cols = _collect_direct_columns(left)
    right_cols = _collect_direct_columns(right)
    if not left_cols or not right_cols:
        return False
    left_tables = {c.table.lower() for c in left_cols if c.table}
    right_tables = {c.table.lower() for c in right_cols if c.table}
    left_has_unq = any(not c.table for c in left_cols)
    right_has_unq = any(not c.table for c in right_cols)
    if not left_has_unq and not right_has_unq:
        if len(left_tables | right_tables) < 2 or left_tables == right_tables:
            return False
        if rhs_alias:
            prior_aliases = set(prior_views.keys()) if prior_views is not None else None
            if rhs_alias in left_tables and rhs_alias not in right_tables:
                return prior_aliases is None or bool(right_tables & prior_aliases)
            if rhs_alias in right_tables and rhs_alias not in left_tables:
                return prior_aliases is None or bool(left_tables & prior_aliases)
            return False
        return prior_views is None

    left_names = {(c.name or "").lower() for c in left_cols}
    right_names = {(c.name or "").lower() for c in right_cols}
    if not left_names or not right_names or left_names == right_names:
        return False

    if rhs_alias:
        l_rhs, l_prior = _side_table_possibilities(
            left_cols,
            rhs_alias=rhs_alias,
            rhs_base_view=rhs_base_view,
            prior_views=prior_views,
        )
        r_rhs, r_prior = _side_table_possibilities(
            right_cols,
            rhs_alias=rhs_alias,
            rhs_base_view=rhs_base_view,
            prior_views=prior_views,
        )
        # Reject predicates that never reference rhs_alias or repeat rhs_alias explicitly on both sides
        if (rhs_alias in left_tables and rhs_alias in right_tables) or not (
            (l_rhs and r_prior and rhs_alias not in right_tables)
            or (r_rhs and l_prior and rhs_alias not in left_tables)
        ):
            return False
    return True


def _branch_has_cross_table_join(
    branch: exp.Expression,
    *,
    rhs_alias: str | None = None,
    rhs_base_view: str | None = None,
    prior_views: dict[str, str | None] | None = None,
) -> bool:
    conjuncts = _iter_and_conjuncts(branch)
    return any(
        _is_cross_table_join_predicate(
            c,
            rhs_alias=rhs_alias,
            rhs_base_view=rhs_base_view,
            prior_views=prior_views,
        )
        for c in conjuncts
    )


def _validate_join_on_condition(
    on_expr: exp.Expression,
    *,
    rhs_alias: str | None = None,
    rhs_base_view: str | None = None,
    prior_views: dict[str, str | None] | None = None,
) -> None:
    """Reject constant, tautological, self-equal, or non-equi/single-table JOIN ON predicates that cause Cartesian products."""
    for branch in _iter_or_disjuncts(on_expr):
        unwrapped = _unwrap_parens(branch)
        direct_cols = _collect_direct_columns(unwrapped)
        if not direct_cols:
            raise SqlGuardError(
                "JOIN ON clause cannot be a constant or tautological predicate (Cartesian product guard)."
            )
        if (
            isinstance(unwrapped, (exp.EQ, exp.NullSafeEQ))
            and isinstance(unwrapped.left, exp.Expression)
            and isinstance(unwrapped.right, exp.Expression)
            and _unwrap_parens(unwrapped.left) == _unwrap_parens(unwrapped.right)
        ):
            raise SqlGuardError(
                "JOIN ON clause cannot compare a column to itself (Cartesian product guard)."
            )
        if not _branch_has_cross_table_join(
            unwrapped,
            rhs_alias=rhs_alias,
            rhs_base_view=rhs_base_view,
            prior_views=prior_views,
        ):
            raise SqlGuardError(
                "JOIN ON clause must contain a cross-table equality predicate relating the joined table to a distinct table (Cartesian product guard)."
            )


def _validate_single_join(
    join_node: exp.Join,
    *,
    rhs_alias: str | None = None,
    rhs_base_view: str | None = None,
    prior_views: dict[str, str | None] | None = None,
) -> None:
    kind = (join_node.kind or "").strip().upper()
    if "CROSS" in kind:
        raise SqlGuardError(
            "CROSS JOIN (Cartesian product) is forbidden; use explicit JOIN ... ON ... or JOIN ... USING (...)."
        )
    if "NATURAL" in kind:
        raise SqlGuardError(
            "NATURAL JOIN is forbidden; use explicit JOIN ... ON ... or JOIN ... USING (...)."
        )
    on_expr = join_node.args.get("on")
    using_expr = join_node.args.get("using")
    if on_expr is None and not using_expr:
        raise SqlGuardError(
            "Implicit or unconditioned JOIN (Cartesian product) is forbidden; provide an explicit ON or USING clause."
        )
    if isinstance(on_expr, exp.Expression):
        if not rhs_alias:
            raise SqlGuardError(
                "JOIN ... ON target must have a table name or explicit alias (Cartesian product guard)."
            )
        _validate_join_on_condition(
            on_expr,
            rhs_alias=rhs_alias,
            rhs_base_view=rhs_base_view,
            prior_views=prior_views,
        )


def _validate_no_cartesian_joins(tree: exp.Expression) -> None:
    """Block CROSS JOIN, NATURAL JOIN, comma joins, and unconditioned/tautological/unlinked JOINs."""
    validated_join_ids: set[int] = set()

    for node in tree.walk():
        if isinstance(node, exp.From):
            from_count = (1 if node.this is not None else 0) + len(node.expressions)
            if from_count > 1:
                raise SqlGuardError(
                    "Implicit comma joins (Cartesian product) are forbidden; use explicit JOIN ... ON ... or JOIN ... USING (...)."
                )
        elif isinstance(node, exp.Select):
            prior_views: dict[str, str | None] = {}
            from_clause = node.args.get("from") or node.args.get("from_")
            if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Expression):
                lhs_alias, lhs_view = _extract_source_alias_and_view(from_clause.this)
                if lhs_alias:
                    prior_views[lhs_alias] = lhs_view
            for join_node in node.args.get("joins") or []:
                if not isinstance(join_node, exp.Join):
                    continue
                rhs_alias, rhs_view = _extract_source_alias_and_view(
                    join_node.this if isinstance(join_node.this, exp.Expression) else None
                )
                _validate_single_join(
                    join_node,
                    rhs_alias=rhs_alias,
                    rhs_base_view=rhs_view,
                    prior_views=dict(prior_views),
                )
                validated_join_ids.add(id(join_node))
                if rhs_alias:
                    prior_views[rhs_alias] = rhs_view

    for node in tree.walk():
        if isinstance(node, exp.Join) and id(node) not in validated_join_ids:
            rhs_alias, rhs_view = _extract_source_alias_and_view(
                node.this if isinstance(node.this, exp.Expression) else None
            )
            _validate_single_join(node, rhs_alias=rhs_alias, rhs_base_view=rhs_view)


class SqlGuardError(ValueError):
    """Raised when a SQL query violates read-only AST or view allowlist rules."""


@dataclass(frozen=True)
class ValidatedSql:
    sql: str
    referenced_views: list[str]
    enforced_limit: int


def _validate_table_scopes(
    node: exp.Expression,
    visible_ctes: frozenset[str],
    referenced: list[str],
) -> None:
    """Walk AST with lexical CTE visibility so out-of-scope CTEs cannot mask base tables."""
    if isinstance(node, exp.Table):
        if isinstance(node.this, (exp.Func, exp.Anonymous)):
            raise SqlGuardError("Table-valued functions are forbidden.")
        if isinstance(node.this, exp.Literal):
            raise SqlGuardError("File-path or literal table replacement scans are forbidden.")
        if node.db or node.catalog:
            raise SqlGuardError("Cross-schema or cross-database table references are forbidden.")
        name = (node.name or "").lower()
        if not name or name in visible_ctes:
            return
        if name not in ALLOWED_VIEWS:
            raise SqlGuardError(
                f"Table/view '{name}' is not in allowlist. Allowed views: {sorted(ALLOWED_VIEWS)}."
            )
        if name not in referenced:
            referenced.append(name)
        return

    child_visible = visible_ctes
    with_clause = node.args.get("with") or node.args.get("with_")
    if isinstance(with_clause, exp.With):
        scoped = set(visible_ctes)
        for cte in with_clause.expressions:
            if isinstance(cte, exp.CTE):
                # Non-recursive CTEs may only see ancestor CTEs and earlier siblings — never
                # themselves or later sibling CTEs.
                for k, v in cte.args.items():
                    if k == "alias":
                        continue
                    if isinstance(v, exp.Expression):
                        _validate_table_scopes(v, frozenset(scoped), referenced)
                    elif isinstance(v, (list, tuple)):
                        for item in v:
                            if isinstance(item, exp.Expression):
                                _validate_table_scopes(item, frozenset(scoped), referenced)
                cte_name = (cte.alias_or_name or "").lower()
                if cte_name:
                    scoped.add(cte_name)
            elif isinstance(cte, exp.Expression):
                _validate_table_scopes(cte, frozenset(scoped), referenced)
        child_visible = frozenset(scoped)

    for key, value in node.args.items():
        if key in ("with", "with_"):
            continue
        if isinstance(value, exp.Expression):
            _validate_table_scopes(value, child_visible, referenced)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, exp.Expression):
                    _validate_table_scopes(item, child_visible, referenced)


def validate_and_rewrite_sql(raw_sql: str, max_limit: int = 50) -> ValidatedSql:
    """Strictly validate a DuckDB SQL string via sqlglot AST and enforce view allowlist + LIMIT."""
    if not isinstance(raw_sql, str) or not raw_sql.strip():
        raise SqlGuardError("SQL query is empty.")

    if isinstance(max_limit, bool):
        raise SqlGuardError("Invalid max_limit value.")
    try:
        safe_max_limit = max(1, min(int(max_limit), 200))
    except (TypeError, ValueError, OverflowError) as exc:
        raise SqlGuardError("Invalid max_limit value.") from exc
    cleaned = raw_sql.strip().rstrip(";").strip()
    if len(cleaned) > 4000:
        raise SqlGuardError("SQL query exceeds maximum length (4000 chars).")

    _check_dangerous_keywords(cleaned)

    try:
        statements = sqlglot.parse(cleaned, read="duckdb")
    except Exception as exc:
        raise SqlGuardError(f"SQL syntax parse error: {exc}") from exc

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise SqlGuardError("Only a single SELECT statement is allowed.")

    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union)):
        raise SqlGuardError(f"Only SELECT queries are permitted, got {type(tree).__name__}.")

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise SqlGuardError(f"Forbidden SQL AST node: {type(node).__name__}.")
        if isinstance(node, exp.With) and node.args.get("recursive"):
            raise SqlGuardError("Recursive CTEs (WITH RECURSIVE) are forbidden.")
        if isinstance(node, exp.Anonymous):
            fn_name = (node.name or "").lower()
            if _is_forbidden_function_name(fn_name):
                raise SqlGuardError(f"Forbidden DuckDB function: {fn_name}.")
        if isinstance(node, exp.Func):
            fn_name = node.sql_name().lower()
            cls_name = type(node).__name__.lower()
            if _is_forbidden_function_name(fn_name) or cls_name in FORBIDDEN_FUNC_CLASSES:
                raise SqlGuardError(f"Forbidden SQL function: {fn_name or cls_name}.")

    _validate_no_cartesian_joins(tree)

    referenced: list[str] = []
    _validate_table_scopes(tree, frozenset(), referenced)

    if not referenced:
        raise SqlGuardError(f"Query must reference at least one allowed view: {sorted(ALLOWED_VIEWS)}.")

    # Enforce row limit (only honor plain integer row limits within [1, safe_max_limit]; rewrite PERCENT/% limits)
    existing_limit = tree.args.get("limit")
    enforced_limit = safe_max_limit
    existing_limit_sql = existing_limit.sql(dialect="duckdb").lower() if existing_limit is not None else ""
    has_percent_limit = (
        existing_limit is not None
        and (
            bool(existing_limit.args.get("percent"))
            or bool(existing_limit.args.get("limit_options"))
            or "percent" in existing_limit_sql
            or "%" in existing_limit_sql
        )
    )
    if (
        existing_limit is not None
        and not has_percent_limit
        and isinstance(existing_limit.expression, exp.Literal)
        and existing_limit.expression.is_int
    ):
        try:
            lim_val = int(existing_limit.expression.this)
            if 1 <= lim_val <= safe_max_limit:
                enforced_limit = lim_val
            else:
                tree = tree.limit(safe_max_limit)
        except ValueError:
            tree = tree.limit(safe_max_limit)
    else:
        tree = tree.limit(safe_max_limit)

    safe_sql = tree.sql(dialect="duckdb")
    return ValidatedSql(sql=safe_sql, referenced_views=referenced, enforced_limit=enforced_limit)
