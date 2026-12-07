from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from csv import writer
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from random import Random

from insight_agent.database.schema import DATASET, TABLES

REGIONS = ("华东", "华南", "华北", "西部")
CHANNELS = ("搜索", "社交", "站内")
CATEGORIES = ("数码", "家居", "美妆", "食品", "运动")
REFUND_REASONS = ("不符合预期", "商品破损", "重复购买")
CUSTOMER_COUNT = 5_000
ORDER_COUNT = 30_000
PRODUCTS_PER_CATEGORY = 24
DAY_COUNT = (DATASET.as_of_date - DATASET.covered_from).days + 1
EXPECTED_COUNTS = {
    "customers": CUSTOMER_COUNT,
    "products": len(CATEGORIES) * PRODUCTS_PER_CATEGORY,
    "orders": ORDER_COUNT,
    "marketing_spend": DAY_COUNT * len(REGIONS) * len(CHANNELS),
}


def _money(cents: int) -> Decimal:
    return Decimal(cents).scaleb(-2)


def _customers(rng: Random) -> Iterator[tuple[int, str, date, str]]:
    for customer_id in range(1, CUSTOMER_COUNT + 1):
        region = REGIONS[(customer_id - 1) % len(REGIONS)]
        offset = 0 if customer_id <= len(REGIONS) else min(
            rng.randrange(DAY_COUNT), rng.randrange(DAY_COUNT)
        )
        yield (
            customer_id,
            region,
            DATASET.covered_from + timedelta(days=offset),
            rng.choice(CHANNELS),
        )


def _products(rng: Random) -> Iterator[tuple[int, str, str, int]]:
    for category_index, category in enumerate(CATEGORIES):
        for index in range(PRODUCTS_PER_CATEGORY):
            product_id = category_index * PRODUCTS_PER_CATEGORY + index + 1
            unit_cost = rng.randint(500, 14_000) * (2 if category == "数码" else 1)
            yield product_id, category, f"合成品牌{index % 8 + 1:02}", unit_cost


def _marketing(rng: Random, days: tuple[date, ...]) -> Iterator[tuple[date, str, str, Decimal]]:
    for day in days:
        for region_index, region in enumerate(REGIONS):
            for channel_index, channel in enumerate(CHANNELS):
                cents = rng.randint(10_000, 35_000) + 2500 * (3 - region_index + channel_index)
                if day.year == 2026 and 7 <= day.month <= 9:
                    cents = cents * 130 // 100
                yield day, region, channel, _money(cents)


def write_seed_csvs(directory: Path) -> None:
    rng = Random(DATASET.seed)
    days = tuple(DATASET.covered_from + timedelta(days=index) for index in range(DAY_COUNT))
    day_weights = [4 if day.month in (6, 11, 12) else 3 for day in days]
    order_days = [
        DATASET.covered_from,
        DATASET.as_of_date,
        *rng.choices(days, day_weights, k=ORDER_COUNT - 2),
    ]

    with ExitStack() as files:
        writers = {
            name: writer(files.enter_context(
                (directory / f"{name}.csv").open("w", encoding="utf-8", newline="")
            ))
            for name in TABLES
        }
        signups: dict[str, list[tuple[date, int]]] = defaultdict(list)
        for customer_id, region, signup, channel in _customers(rng):
            writers["customers"].writerow((customer_id, region, signup, channel))
            signups[region].append((signup, customer_id))
        for rows in signups.values():
            rows.sort()

        products: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for product_id, category, brand, cost in _products(rng):
            writers["products"].writerow((product_id, category, brand, _money(cost)))
            products[category].append((product_id, cost))
        writers["marketing_spend"].writerows(_marketing(rng, days))

        refund_id = 0
        for order_id, ordered_at in enumerate(order_days, 1):
            region = rng.choices(REGIONS, (38, 27, 23, 12))[0]
            eligible = bisect_right(signups[region], (ordered_at, CUSTOMER_COUNT))
            _, customer_id = signups[region][rng.randrange(eligible)]
            status = rng.choices(("completed", "cancelled", "pending"), (91, 6, 3))[0]
            writers["orders"].writerow((order_id, customer_id, ordered_at, status))

            seasonal = ordered_at.month in (6, 11, 12)
            north_or_west = region in ("华北", "西部")
            categories = rng.choices(
                CATEGORIES,
                (36 if seasonal else 25, 25, 14 if north_or_west else 22, 18, 12),
                k=rng.randint(1, 4),
            )
            for category in dict.fromkeys(categories):
                for product_id, cost in rng.sample(products[category], categories.count(category)):
                    quantity = rng.randint(1, 4)
                    price = cost * rng.randint(135, 195) // 100
                    discount = quantity * price * rng.randint(0, 24 if seasonal else 15) // 100
                    writers["order_items"].writerow(
                        (order_id, product_id, quantity, _money(price), _money(discount))
                    )
                    return_chance = 9 if category == "数码" else 5
                    if status != "completed" or rng.randrange(100) >= return_chance:
                        continue
                    refund_id += 1
                    returned = rng.randint(1, quantity)
                    amount = (quantity * price - discount) * returned // quantity
                    refund_date = min(
                        ordered_at + timedelta(days=rng.randint(1, 28)), DATASET.as_of_date
                    )
                    writers["refunds"].writerow((
                        refund_id, order_id, product_id, refund_date, _money(amount), returned,
                        rng.choice(REFUND_REASONS),
                    ))
