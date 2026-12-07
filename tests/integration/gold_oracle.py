import re
from collections import Counter, defaultdict
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import duckdb
from duckdb import DuckDBPyConnection

ZERO = Decimal("0.00")


def load_gold(path: Path) -> dict[str, str]:
    _, *sections = re.split(r"^-- (G\d{2}) .+$", path.read_text(encoding="utf-8"), flags=re.M)
    queries = dict(zip(sections[::2], sections[1::2], strict=True))
    assert list(queries) == [f"G{index:02}" for index in range(1, 16)]
    return queries


def _rounded_ratio(numerator: int | Decimal, denominator: int, quantum: str) -> Decimal:
    return (Decimal(numerator) / denominator).quantize(Decimal(quantum), rounding=ROUND_HALF_UP)


def _q3(day: date) -> bool:
    return day.year == 2026 and day.month in (7, 8, 9)


def expected_results(connection: DuckDBPyConnection) -> dict[str, list[tuple]]:
    """Compute expected outputs in Python from raw facts, independently of the SQL."""
    customers = {
        customer_id: region
        for customer_id, region in connection.execute("SELECT customer_id, region FROM customers").fetchall()
    }
    products = dict(connection.execute("SELECT product_id, category FROM products").fetchall())
    orders = connection.execute("SELECT * FROM orders").fetchall()
    completed = {
        order_id: (customer_id, day)
        for order_id, customer_id, day, status in orders
        if status == "completed"
    }
    last_day = max(day for _, _, day, _ in orders)
    recent_months = set()
    month = last_day.replace(day=1)
    for _ in range(6):
        recent_months.add(month)
        month = date.fromordinal(month.toordinal() - 1).replace(day=1)

    sale_by_order = defaultdict(lambda: ZERO)
    sold_by_category = Counter()
    recent_sold_by_product = Counter()
    for order, product, quantity, price, discount in connection.execute(
        "SELECT * FROM order_items"
    ).fetchall():
        if order in completed:
            sale_by_order[order] += quantity * price - discount
            sold_by_category[products[product]] += quantity
            if completed[order][1].replace(day=1) in recent_months:
                recent_sold_by_product[product] += quantity

    refund_by_order = defaultdict(lambda: ZERO)
    returned_by_category = Counter()
    refunds_by_original_month = defaultdict(lambda: ZERO)
    refunds_by_event_month = defaultdict(lambda: ZERO)
    for _, order, product, event_day, amount, quantity, _ in connection.execute(
        "SELECT * FROM refunds"
    ).fetchall():
        if order in completed:
            refund_by_order[order] += amount
            returned_by_category[products[product]] += quantity
            event_month = event_day.replace(day=1)
            order_month = completed[order][1].replace(day=1)
            if event_month in recent_months and event_day <= last_day:
                refunds_by_event_month[event_month] += amount
            if order_month in recent_months:
                refunds_by_original_month[order_month] += amount

    q3_net_by_region = defaultdict(lambda: ZERO)
    q3_orders_by_region = Counter()
    recent_net_by_month = defaultdict(lambda: ZERO)
    recent_orders_by_customer = Counter()
    for order_id, (customer, day) in completed.items():
        region = customers[customer]
        net = sale_by_order[order_id] - refund_by_order.get(order_id, ZERO)
        if _q3(day):
            q3_net_by_region[region] += net
            q3_orders_by_region[region] += 1
        month = day.replace(day=1)
        if month in recent_months:
            recent_net_by_month[month] += net
            recent_orders_by_customer[customer] += 1

    customers_by_region = Counter()
    repeat_by_region = Counter()
    for customer, count in recent_orders_by_customer.items():
        region = customers[customer]
        customers_by_region[region] += 1
        if count >= 2:
            repeat_by_region[region] += 1

    spend_by_channel = defaultdict(lambda: ZERO)
    spend_by_region = defaultdict(lambda: ZERO)
    for day, region, channel, amount in connection.execute("SELECT * FROM marketing_spend").fetchall():
        if _q3(day):
            spend_by_channel[channel] += amount
            spend_by_region[region] += amount
    signups = Counter(
        region
        for region, day in connection.execute("SELECT region, signup_date FROM customers").fetchall()
        if _q3(day)
    )

    gross = sum(sale_by_order.values(), ZERO)
    refunded = sum(refund_by_order.values(), ZERO)
    return {
        "G01": [(len(completed),)],
        "G02": [(gross,)],
        "G03": [(refunded,)],
        "G04": [(gross - refunded,)],
        "G05": [
            (region, count, _rounded_ratio(q3_net_by_region[region], count, "0.01"))
            for region, count in sorted(q3_orders_by_region.items())
        ],
        "G06": [
            (region, count, repeat_by_region[region], _rounded_ratio(repeat_by_region[region], count, "0.0001"))
            for region, count in sorted(customers_by_region.items())
        ],
        "G07": [
            (category, sold, returned_by_category[category], _rounded_ratio(returned_by_category[category], sold, "0.0001"))
            for category, sold in sorted(sold_by_category.items())
        ],
        "G08": sorted(recent_net_by_month.items()),
        "G09": sorted(q3_net_by_region.items()),
        "G10": sorted(spend_by_channel.items()),
        "G11": sorted(refunds_by_event_month.items()),
        "G12": sorted(refunds_by_original_month.items()),
        "G13": [(region, spend, signups[region]) for region, spend in sorted(spend_by_region.items())],
        "G14": sorted(recent_sold_by_product.items(), key=lambda row: (-row[1], row[0]))[:5],
        "G15": sorted(Counter(status for _, _, _, status in orders).items()),
    }


def assert_gold_matches_oracle(queries_path: Path, database: Path) -> None:
    with duckdb.connect(
        str(database), read_only=True, config={"threads": 1, "enable_external_access": "false"}
    ) as connection:
        expected = expected_results(connection)
        for query_id, sql in load_gold(queries_path).items():
            actual = connection.execute(sql).fetchall()
            assert actual == expected[query_id], query_id
            assert [[type(value) for value in row] for row in actual] == [
                [type(value) for value in row] for row in expected[query_id]
            ], query_id
