from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from insight_agent.database.connection import open_readonly_database
from insight_agent.database.demo import check_database
from insight_agent.database.sql_policy import validate_query
from insight_agent.eval.compare import Rows, results_equal, wire_cell
from insight_agent.eval.suite import DATASET_CONTENT_SHA256, Case

_REVIEW_GROUPS = {
    "status_by_month", "signups_by_region", "completed_by_region",
    "net_by_region", "net_pair", "count_and_top",
}


def _reference_data(db) -> dict:
    regions = dict(db.execute("SELECT customer_id, region FROM customers").fetchall())
    status_counts: dict[str, Counter] = defaultdict(Counter)
    signup_counts: dict[str, Counter] = defaultdict(Counter)
    regional_counts: dict[str, Counter] = defaultdict(Counter)
    region_net: dict[str, dict] = defaultdict(lambda: defaultdict(Decimal))
    product_units: dict[str, Counter] = defaultdict(Counter)
    active: dict[int, tuple[str, str]] = {}
    for order, customer, when, state in db.execute("SELECT * FROM orders").fetchall():
        month = str(when)[:7]
        status_counts[month][state] += 1
        if state == "completed":
            region = regions[customer]
            active[order] = (month, region)
            regional_counts[month][region] += 1
    for _, region, signup, _ in db.execute("SELECT * FROM customers").fetchall():
        signup_counts[str(signup)[:7]][region] += 1
    for order, product, quantity, price, discount in db.execute("SELECT * FROM order_items").fetchall():
        if order in active:
            month, region = active[order]
            region_net[month][region] += quantity * price - discount
            product_units[month][product] += quantity
    for _, order, _, _, amount, _, _ in db.execute("SELECT * FROM refunds").fetchall():
        if order in active:
            month, region = active[order]
            region_net[month][region] -= amount
    return {
        "status_by_month": status_counts,
        "signups_by_region": signup_counts,
        "completed_by_region": regional_counts,
        "net_by_region": region_net,
        "top_units": product_units,
    }


def _crosscheck(case: Case, data: dict) -> list[list[tuple]]:
    family = case.family
    if family == "net_pair":
        return [sorted(data["net_by_region"][month].items()) for month in case.months]
    if family == "count_and_top":
        first, second = case.months
        return [
            [(data["status_by_month"][first]["completed"],)],
            sorted(data["top_units"][second].items(), key=lambda row: (-row[1], row[0]))[:5],
        ]
    return [sorted(data[family][case.months[0]].items())]


def validate_gold(database: Path, cases: list[Case]) -> tuple[dict[str, list[Rows]], list[dict]]:
    summary = check_database(database)
    case_id_to_gold = {}
    review = []
    if summary["content_sha256"] != DATASET_CONTENT_SHA256:
        raise ValueError("Database fingerprint does not match the frozen benchmark.")
    with open_readonly_database(database) as db:
        facts = _reference_data(db)
        for case in cases:
            if (case.expected == "answer" and not case.gold) or (case.group == "multi" and len(case.gold) != 2):
                raise ValueError(f"{case.case_id}: unexpected gold query count")
            expected = []
            for statement in case.gold:
                approved = validate_query(statement.sql)
                execution = db.execute(approved.sql)
                data = execution.fetchmany(101)
                if len(data) > 100 or bool(data) != (case.expected == "answer"):
                    raise ValueError(f"{case.case_id}: gold result exceeds the cap or contradicts the label")
                expected.append(Rows(
                    column_types=[str(column[1]) for column in execution.description],
                    rows=[[wire_cell(value) for value in row] for row in data],
                ))
            case_id_to_gold[case.case_id] = expected
            if case.family in _REVIEW_GROUPS:
                reference = _crosscheck(case, facts)
                for actual, oracle in zip(expected, reference, strict=True):
                    candidate = Rows(
                        column_types=actual.column_types, rows=[[wire_cell(value) for value in row] for row in oracle]
                    )
                    if not results_equal(actual, candidate, ordered=True):
                        raise ValueError(f"{case.case_id}: independent Python cross-check failed")
                review.append({
                    "case_id": case.case_id, "family": case.family, "question": case.question,
                    "query_count": len(expected), "python_crosscheck": "pass", "human_review": "pending",
                })
    return case_id_to_gold, review
