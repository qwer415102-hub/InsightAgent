from dataclasses import dataclass

from sqlglot import Dialect, exp
from sqlglot.errors import ErrorLevel, SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.scope import Scope, traverse_scope
from sqlglot.tokens import TokenType

from insight_agent.database.schema import TABLES

MAX_SQL_BYTES = 8192
MAX_TOKENS = 800
MAX_NODES = 400
MAX_JOINS = 6
MAX_TABLE_REFERENCES = 16
MAX_NESTING = 24
_DUCKDB = Dialect.get_or_raise("duckdb")

# Concrete expression types only. Subclasses of Func are denied by default.
_FUNCTIONS = {
    exp.Abs, exp.Avg, exp.Cast, exp.Ceil, exp.Coalesce, exp.Count, exp.DenseRank,
    exp.Extract, exp.Floor, exp.Lag, exp.Lead, exp.Length, exp.Lower, exp.Max,
    exp.Min, exp.Nullif, exp.Rank, exp.Round, exp.RowNumber, exp.Substring,
    exp.Sum, exp.TimestampTrunc, exp.TryCast, exp.Upper,
}
_SYNTAX = {
    exp.Add, exp.Alias, exp.And, exp.Between, exp.Boolean, exp.Case, exp.Column,
    exp.CTE, exp.DataType, exp.DataTypeParam, exp.Distinct, exp.Div, exp.EQ,
    exp.Exists, exp.Filter, exp.From, exp.Group, exp.GT, exp.GTE, exp.Having,
    exp.Identifier, exp.If, exp.In, exp.Interval, exp.Is, exp.Join, exp.Like,
    exp.ILike, exp.Limit, exp.Literal, exp.LT, exp.LTE, exp.Mod, exp.Mul, exp.NEQ,
    exp.Neg, exp.Not, exp.Null, exp.Offset, exp.Or, exp.Order, exp.Ordered,
    exp.Paren, exp.Select, exp.Star, exp.Sub, exp.Subquery, exp.Table,
    exp.TableAlias, exp.Var, exp.Where, exp.Window, exp.WindowSpec, exp.With,
}
_ALLOWED_NODES = _FUNCTIONS | _SYNTAX
_CAST_TYPES = {
    exp.DataType.Type.BIGINT, exp.DataType.Type.BOOLEAN, exp.DataType.Type.DATE,
    exp.DataType.Type.DECIMAL, exp.DataType.Type.DOUBLE, exp.DataType.Type.FLOAT,
    exp.DataType.Type.INT, exp.DataType.Type.SMALLINT, exp.DataType.Type.TIMESTAMP,
    exp.DataType.Type.VARCHAR,
}
_DATE_UNITS = {"DAY", "WEEK", "MONTH", "QUARTER", "YEAR", "HOUR", "MINUTE", "SECOND"}
_SINGLE_ROW_AGGREGATES = {exp.Avg, exp.Count, exp.Max, exp.Min, exp.Sum}
_SELECT_ARGUMENTS = {"expressions", "from_", "joins", "with_", "where", "group",
                     "having", "order", "distinct", "limit", "offset"}


class PolicyError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class ApprovedQuery:
    sql: str
    tables: tuple[str, ...]


def _parse(sql: str) -> exp.Select:
    try:
        if len(sql.encode("utf-8")) > MAX_SQL_BYTES:
            raise PolicyError("query_too_complex")
        tokens = _DUCKDB.tokenize(sql)
        if len(tokens) > MAX_TOKENS:
            raise PolicyError("query_too_complex")
        semicolons = [index for index, token in enumerate(tokens) if token.token_type == TokenType.SEMICOLON]
        if not tokens or semicolons not in ([], [len(tokens) - 1]):
            raise PolicyError("invalid_sql")
        # Remove the single optional delimiter (and any trailing comment).
        if semicolons:
            sql = sql[:tokens[-1].start]
        statements = _DUCKDB.parse(sql, error_level=ErrorLevel.RAISE)
    except (SqlglotError, RecursionError, UnicodeError):
        raise PolicyError("invalid_sql") from None
    if len(statements) != 1 or statements[0] is None:
        raise PolicyError("invalid_sql")
    if type(statements[0]) is not exp.Select:
        raise PolicyError("denied_sql")
    return statements[0]


def _validate_nodes(query: exp.Select) -> None:
    stack = [(query, 0)]
    count = joins = tables = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        joins += type(node) is exp.Join
        tables += type(node) is exp.Table
        if count > MAX_NODES or depth > MAX_NESTING or joins > MAX_JOINS or tables > MAX_TABLE_REFERENCES:
            raise PolicyError("query_too_complex")
        if type(node) not in _ALLOWED_NODES:
            raise PolicyError("denied_sql")
        if isinstance(node, exp.Select):
            if any(value and name not in _SELECT_ARGUMENTS for name, value in node.args.items()):
                raise PolicyError("denied_sql")
        if isinstance(node, exp.With) and node.args.get("recursive"):
            raise PolicyError("denied_sql")
        if isinstance(node, exp.Table):
            if not isinstance(node.this, exp.Identifier) or node.db or node.catalog:
                raise PolicyError("denied_sql")
            if any(value and name not in {"this", "alias"} for name, value in node.args.items()):
                raise PolicyError("denied_sql")
        if isinstance(node, exp.Column) and (node.db or node.catalog):
            raise PolicyError("denied_sql")
        if isinstance(node, exp.DataType) and node.this not in _CAST_TYPES:
            raise PolicyError("denied_sql")
        if isinstance(node, exp.Var):
            unit = node.name.upper()
            if isinstance(node.parent, exp.Interval):
                unit = unit.removesuffix("S")
            if (
                node.arg_key != "unit"
                or type(node.parent) not in {exp.Interval, exp.Extract, exp.TimestampTrunc}
                or unit not in _DATE_UNITS
            ):
                raise PolicyError("denied_sql")
        stack.extend((child, depth + 1) for child in node.iter_expressions())


def _single_row_aggregate(source: exp.Expression | Scope) -> bool:
    # An ungrouped aggregate supplies one row for the rolling-date anchor.
    if not isinstance(source, Scope) or type(source.expression) is not exp.Select:
        return False
    query = source.expression
    return (
        not any(query.args.get(key) for key in ("group", "having", "joins", "offset"))
        and bool(query.expressions)
        and all(
            type(expression.this if isinstance(expression, exp.Alias) else expression)
            in _SINGLE_ROW_AGGREGATES
            for expression in query.expressions
        )
    )


def _joins_scope(scope: Scope) -> None:
    query = scope.expression
    from_clause = query.args.get("from_")
    if not from_clause:
        return
    preceding = {from_clause.this.alias_or_name}
    for join in query.args.get("joins", ()):
        target = join.this.alias_or_name
        if target not in scope.selected_sources or join.method or join.kind not in {"", "INNER", "OUTER", "CROSS"}:
            raise PolicyError("denied_sql")
        if join.kind == "CROSS":
            if not _single_row_aggregate(scope.selected_sources[target][1]):
                raise PolicyError("query_too_complex")
        elif not join.args.get("using"):
            on = join.args.get("on")
            if not on:
                raise PolicyError("query_too_complex")
            for condition in on.flatten() if isinstance(on, exp.And) else (on.unnest(),):
                if not isinstance(condition, exp.EQ):
                    raise PolicyError("query_too_complex")
                left, right = condition.this, condition.expression
                if not isinstance(left, exp.Column) or not isinstance(right, exp.Column):
                    raise PolicyError("query_too_complex")
                other = right.table if left.table == target else left.table
                if target not in (left.table, right.table) or other not in preceding:
                    raise PolicyError("query_too_complex")
        preceding.add(target)


def validate_query(sql: str) -> ApprovedQuery:
    query = _parse(sql)
    _validate_nodes(query)
    tables = set()
    resolved = set()
    try:
        normalize_identifiers(query, dialect="duckdb")
        for scope in traverse_scope(query):
            for node, source in scope.selected_sources.values():
                if isinstance(node, exp.Table):
                    resolved.add(id(node))
                if isinstance(source, exp.Table):
                    if source.name.lower() not in TABLES:
                        raise PolicyError("denied_sql")
                    tables.add(source.name.lower())
            _joins_scope(scope)
        if any(id(node) not in resolved for node in query.find_all(exp.Table)):
            raise PolicyError("denied_sql")
        canonical = query.sql(dialect="duckdb", comments=False, unsupported_level=ErrorLevel.RAISE)
    except (SqlglotError, RecursionError):
        raise PolicyError("invalid_sql") from None
    return ApprovedQuery(canonical, tuple(sorted(tables)))
