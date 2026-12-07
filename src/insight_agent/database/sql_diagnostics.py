"""Read-only SQL shape and catalog diagnostics for the repair loop."""

import re
from collections import deque

from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.scope import traverse_scope

from insight_agent.database.schema import TABLES
from insight_agent.database.sql_policy import PolicyError, _joins_scope, _parse, _validate_nodes


def _shape(sql: str) -> tuple[exp.Select, set[str]]:
    query = _parse(sql)
    _validate_nodes(query)
    normalize_identifiers(query, dialect="duckdb")
    tables = set()
    for scope in traverse_scope(query):
        _joins_scope(scope)
        for _, source in scope.selected_sources.values():
            if isinstance(source, exp.Table):
                tables.add(source.name.lower())
    return query, tables


def sql_identity(sql: str) -> str:
    try:
        # The parser removes syntactic whitespace without changing string literals.
        query = _parse(sql)
        normalize_identifiers(query, dialect="duckdb")
        return query.sql(dialect="duckdb", comments=False)
    except (PolicyError, SqlglotError, RecursionError):
        return sql.strip()


def cross_query_ctes(sql: str, previous: list[str]) -> list[str]:
    try:
        _, physical = _shape(sql)
    except (PolicyError, SqlglotError, RecursionError):
        return []
    missing = physical - TABLES.keys()
    if not missing:
        return []
    earlier = set()
    for source in previous:
        try:
            query, _ = _shape(source)
        except (PolicyError, SqlglotError, RecursionError):
            continue
        earlier.update(cte.alias.lower() for cte in query.ctes)
    return sorted(missing) if missing <= earlier else []


_UNKNOWN_NAME = re.compile(
    r'(?i)(?:referenced column|does not have a column named|column|referenced table|table with name)\s+"([\w.]+)"'
)


def catalog_repair_hints(sql: str, diagnostic: str, selection: list[str]) -> list[dict]:
    names = {name.rsplit(".", 1)[-1].lower() for name in _UNKNOWN_NAME.findall(diagnostic)}
    if not names:
        return []
    try:
        query, active = _shape(sql)
    except (PolicyError, SqlglotError, RecursionError):
        return []
    selected = set(selection) & TABLES.keys()
    qualifiers = names.copy()
    names.update(column.name.lower() for column in query.find_all(exp.Column) if column.table.lower() in qualifiers)
    edges = {name: [] for name in sorted(selected)}
    for name in edges:
        for fk in TABLES[name].foreign_keys:
            if fk.references_table in edges:
                joins = [f"{name}.{left} = {fk.references_table}.{right}"
                         for left, right in zip(fk.columns, fk.references_columns, strict=True)]
                edges[name].append((fk.references_table, joins))
                edges[fk.references_table].append((name, joins))
    paths = {name: [] for name in sorted(active & selected)}
    queue = deque(paths)
    while queue:
        source = queue.popleft()
        for target, joins in edges[source]:
            if target not in paths:
                paths[target] = [*paths[source], joins]
                queue.append(target)
    return [
        {"column": column.name, "type": column.type, "owner": table, "join_path": paths.get(table)}
        for table in sorted(selected) for column in TABLES[table].columns if column.name.lower() in names
    ]
