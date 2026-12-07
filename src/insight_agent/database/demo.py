import hashlib
import json
from dataclasses import asdict
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
from duckdb import DuckDBPyConnection

from insight_agent.database.connection import DB_CONFIG, open_readonly_database
from insight_agent.database.generate import EXPECTED_COUNTS, write_seed_csvs
from insight_agent.database.schema import DATASET, TABLES, create_tables

BUSINESS_CHECKS = (
    (
        "order before signup",
        "SELECT 1 FROM orders JOIN customers USING (customer_id) WHERE ordered_at < signup_date",
        (),
    ),
    (
        "signup dates outside dataset",
        "SELECT 1 FROM customers WHERE signup_date NOT BETWEEN ? AND ?",
        (DATASET.covered_from, DATASET.as_of_date),
    ),
    (
        "marketing dates outside dataset",
        "SELECT 1 FROM marketing_spend WHERE spend_date NOT BETWEEN ? AND ?",
        (DATASET.covered_from, DATASET.as_of_date),
    ),
    ("order without items", "SELECT 1 FROM orders ANTI JOIN order_items USING (order_id)", ()),
    (
        "refund dates and status",
        """
        SELECT 1 FROM refunds JOIN orders USING (order_id)
        WHERE status <> 'completed' OR refunded_at < ordered_at OR refunded_at > ?
        """,
        (DATASET.as_of_date,),
    ),
    (
        "refunds exceed line quantities or paid amount",
        """
        SELECT 1
        FROM refunds JOIN order_items USING (order_id, product_id)
        GROUP BY order_id, product_id, quantity, unit_price, discount_amount
        HAVING SUM(returned_quantity) > quantity
            OR SUM(refund_amount) > quantity * unit_price - discount_amount
        """,
        (),
    ),
)


def _validate(connection: DuckDBPyConnection) -> dict[str, int]:
    metadata = connection.execute("SELECT * FROM dataset_metadata").fetchall()
    if metadata != [tuple(asdict(DATASET).values())]:
        raise ValueError("Unexpected dataset metadata")
    boundaries = connection.execute("SELECT MIN(ordered_at), MAX(ordered_at) FROM orders").fetchone()
    if boundaries != (DATASET.covered_from, DATASET.as_of_date):
        raise ValueError("Unexpected order date coverage")
    statuses = connection.execute("SELECT DISTINCT status FROM orders").fetchall()
    if set(statuses) != {("completed",), ("cancelled",), ("pending",)}:
        raise ValueError("Missing expected order status")

    counts = {}
    for table in TABLES.values():
        (count,) = connection.execute(f"SELECT COUNT(*) FROM {table.name}").fetchone()
        if count <= 0 or count != EXPECTED_COUNTS.get(table.name, count):
            raise ValueError(f"Unexpected row count for {table.name}: {count}")
        counts[table.name] = count
        key_columns = ", ".join(table.primary_key)
        null_key = " OR ".join(f"{key} IS NULL" for key in table.primary_key)
        invalid_key = connection.execute(
            f"SELECT 1 FROM {table.name} GROUP BY {key_columns} "
            f"HAVING COUNT(*) > 1 OR {null_key} LIMIT 1"
        ).fetchone()
        if invalid_key:
            raise ValueError(f"Invalid primary key for {table.name}")
        for key in table.foreign_keys:
            conditions = " AND ".join(
                f"child.{column} = parent.{reference}"
                for column, reference in zip(key.columns, key.references_columns, strict=True)
            )
            orphan = connection.execute(
                f"SELECT 1 FROM {table.name} child ANTI JOIN {key.references_table} parent "
                f"ON {conditions} LIMIT 1"
            ).fetchone()
            if orphan:
                raise ValueError(f"Invalid foreign key for {table.name} -> {key.references_table}")

    for message, sql, parameters in BUSINESS_CHECKS:
        if connection.execute(f"{sql} LIMIT 1", parameters).fetchone():
            raise ValueError(f"Data validation failed: {message}")
    return counts


def _fingerprint(connection: DuckDBPyConnection) -> str:
    digest = hashlib.sha256()
    for table in TABLES.values():
        digest.update(f"{table.name}\n".encode("utf-8"))
        rows = connection.execute(f"SELECT * FROM {table.name} ORDER BY {', '.join(table.primary_key)}")
        while batch := rows.fetchmany(2048):
            for row in batch:
                serial = json.dumps(row, ensure_ascii=False, default=str, separators=(",", ":"))
                digest.update(f"{serial}\n".encode("utf-8"))
    return digest.hexdigest()


def check_database(path: Path) -> dict[str, object]:
    with open_readonly_database(path) as connection:
        return {
            **asdict(DATASET),
            "row_counts": _validate(connection),
            "content_sha256": _fingerprint(connection),
        }


def create_database(path: Path) -> dict[str, object]:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Database output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".seed-", dir=path.parent) as staging:
        directory = Path(staging)
        write_seed_csvs(directory)
        database = directory / "demo.duckdb"
        with duckdb.connect(str(database), config=DB_CONFIG) as connection:
            create_tables(connection)
            for table in TABLES:
                connection.execute(
                    f"COPY {table} FROM ? (FORMAT CSV, HEADER FALSE)",
                    [str(directory / f"{table}.csv")],
                )
            connection.execute(
                "INSERT INTO dataset_metadata VALUES (?, ?, ?, ?, ?, ?, ?)",
                list(asdict(DATASET).values()),
            )
        summary = check_database(database)
        # Publish only the completed database, with no replacement if another run won the race.
        link(database, path)
    return summary
