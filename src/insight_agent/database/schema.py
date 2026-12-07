from dataclasses import dataclass
from datetime import date

from duckdb import DuckDBPyConnection


@dataclass(frozen=True)
class Dataset:
    dataset_version: str
    synthetic: bool
    seed: int
    covered_from: date
    as_of_date: date
    timezone: str
    currency: str


DATASET = Dataset(
    dataset_version="synth-v1",
    synthetic=True,
    seed=20261124,
    covered_from=date(2025, 1, 1),
    as_of_date=date(2026, 10, 31),
    timezone="Asia/Shanghai",
    currency="CNY",
)


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    description: str


@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    references_table: str
    references_columns: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    name: str
    description: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]
    foreign_keys: tuple[ForeignKey, ...] = ()


TABLES = {
    table.name: table
    for table in (
        Table(
            "customers",
            "每位合成客户一行。地区为客户归属地区。",
            (
                Column("customer_id", "INTEGER", "客户编号"),
                Column("region", "VARCHAR", "华东、华南、华北或西部"),
                Column("signup_date", "DATE", "注册日"),
                Column("acquisition_channel", "VARCHAR", "获客渠道"),
            ),
            ("customer_id",),
        ),
        Table(
            "products",
            "每个合成商品一行。",
            (
                Column("product_id", "INTEGER", "商品编号"),
                Column("category", "VARCHAR", "商品品类"),
                Column("brand", "VARCHAR", "合成品牌"),
                Column("unit_cost", "DECIMAL(12,2)", "单位成本，CNY"),
            ),
            ("product_id",),
        ),
        Table(
            "orders",
            "每笔订单一行。销售与复购指标只纳入 completed。",
            (
                Column("order_id", "INTEGER", "订单编号"),
                Column("customer_id", "INTEGER", "下单客户编号"),
                Column("ordered_at", "DATE", "订单创建日"),
                Column("status", "VARCHAR", "completed、cancelled 或 pending"),
            ),
            ("order_id",),
            (ForeignKey(("customer_id",), "customers", ("customer_id",)),),
        ),
        Table(
            "order_items",
            "每笔订单中的每种商品一行。折扣为行级金额。",
            (
                Column("order_id", "INTEGER", "订单编号"),
                Column("product_id", "INTEGER", "商品编号"),
                Column("quantity", "INTEGER", "下单件数"),
                Column("unit_price", "DECIMAL(12,2)", "折扣前单位售价，CNY"),
                Column("discount_amount", "DECIMAL(12,2)", "该行全部件数的折扣，CNY"),
            ),
            ("order_id", "product_id"),
            (
                ForeignKey(("order_id",), "orders", ("order_id",)),
                ForeignKey(("product_id",), "products", ("product_id",)),
            ),
        ),
        Table(
            "refunds",
            "每次退款事件一行。同一订单可有多笔退款。销售额口径须先按订单聚合。",
            (
                Column("refund_id", "INTEGER", "退款事件编号"),
                Column("order_id", "INTEGER", "原订单编号"),
                Column("product_id", "INTEGER", "退回商品编号，与订单编号一起定位原明细"),
                Column("refunded_at", "DATE", "退款发生日"),
                Column("refund_amount", "DECIMAL(12,2)", "本次退款金额，CNY"),
                Column("returned_quantity", "INTEGER", "本次退回件数"),
                Column("reason", "VARCHAR", "合成退款原因"),
            ),
            ("refund_id",),
            (
                ForeignKey(("order_id", "product_id"), "order_items", ("order_id", "product_id")),
            ),
        ),
        Table(
            "marketing_spend",
            "每个日期、地区和渠道一行。与客户聚合到同粒度后比较。",
            (
                Column("spend_date", "DATE", "费用发生日"),
                Column("region", "VARCHAR", "投放地区"),
                Column("channel", "VARCHAR", "投放渠道"),
                Column("spend_amount", "DECIMAL(12,2)", "费用，CNY"),
            ),
            ("spend_date", "region", "channel"),
        ),
    )
}

TABLE_CHECKS = {
    "products": ("unit_cost > 0",),
    "orders": ("status IN ('completed', 'cancelled', 'pending')",),
    "order_items": (
        "quantity > 0",
        "unit_price > 0",
        "discount_amount >= 0 AND discount_amount < quantity * unit_price",
    ),
    "refunds": ("returned_quantity > 0", "refund_amount > 0"),
    "marketing_spend": ("spend_amount > 0",),
}


def create_tables(connection: DuckDBPyConnection) -> None:
    for table in TABLES.values():
        definitions = [f"{column.name} {column.type} NOT NULL" for column in table.columns]
        definitions.append(f"PRIMARY KEY ({', '.join(table.primary_key)})")
        for key in table.foreign_keys:
            definitions.append(
                f"FOREIGN KEY ({', '.join(key.columns)}) "
                f"REFERENCES {key.references_table} ({', '.join(key.references_columns)})"
            )
        definitions.extend(f"CHECK ({check})" for check in TABLE_CHECKS.get(table.name, ()))
        connection.execute(f"CREATE TABLE {table.name} ({', '.join(definitions)})")

    connection.execute(
        """
        CREATE TABLE dataset_metadata (
            dataset_version VARCHAR PRIMARY KEY,
            synthetic BOOLEAN NOT NULL CHECK (synthetic),
            seed INTEGER NOT NULL,
            covered_from DATE NOT NULL,
            as_of_date DATE NOT NULL,
            timezone VARCHAR NOT NULL,
            currency VARCHAR NOT NULL
        )
        """
    )
