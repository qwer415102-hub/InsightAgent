from datetime import date
from decimal import Decimal
from pathlib import Path
from shutil import copyfile

import duckdb
import pytest
from fastapi.testclient import TestClient
from gold_oracle import assert_gold_matches_oracle, load_gold

from insight_agent.api.main import create_app
from insight_agent.database.catalog import metric_definitions
from insight_agent.database.demo import check_database, create_database
from insight_agent.database.schema import TABLES, create_tables

GOLD_PATH = Path(__file__).with_name("gold_queries.sql")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo") / "demo.duckdb"
    return path, create_database(path)


def test_seeded_data_matches_full_rebuild(demo, tmp_path):
    path, first = demo
    second = create_database(tmp_path / "rebuilt.duckdb")
    assert check_database(path) == first == second
    assert first["dataset_version"] == "synth-v1"
    assert first["synthetic"] is True
    assert first["seed"] == 20261124
    assert first["covered_from"] == date(2025, 1, 1)
    assert first["as_of_date"] == date(2026, 10, 31)
    assert first["row_counts"]["orders"] == 30_000
    assert set(first["row_counts"]) == set(TABLES)
    assert all(count > 0 for count in first["row_counts"].values())
    assert first["content_sha256"] == "ad0a0346a867e3ea7ec5cbfc3bcc0a89f0d5775b1d39cde8d57114243532b420"


def test_existing_database_is_preserved(demo):
    path, original = demo
    with pytest.raises(FileExistsError):
        create_database(path)
    assert check_database(path) == original


def test_primary_and_foreign_keys_reject_bad_rows():
    with duckdb.connect(":memory:") as connection:
        create_tables(connection)
        connection.execute("INSERT INTO customers VALUES (1, '华东', DATE '2025-01-01', '搜索')")
        connection.execute("INSERT INTO orders VALUES (1, 1, DATE '2025-01-01', 'completed')")
        with pytest.raises(duckdb.ConstraintException, match="Duplicate key"):
            connection.execute("INSERT INTO orders VALUES (1, 1, DATE '2025-01-01', 'completed')")
        with pytest.raises(duckdb.ConstraintException, match="foreign key"):
            connection.execute("INSERT INTO orders VALUES (2, 99, DATE '2025-01-01', 'completed')")
        connection.execute("INSERT INTO products VALUES (10, '数码', '甲', 20), (20, '美妆', '乙', 10)")
        connection.execute("INSERT INTO order_items VALUES (1, 10, 1, 50, 0)")
        with pytest.raises(duckdb.ConstraintException, match="foreign key"):
            connection.execute(
                "INSERT INTO refunds VALUES (1, 1, 20, DATE '2025-01-02', 10, 1, '重复购买')"
            )


def test_self_check_rejects_inconsistent_refund(demo, tmp_path):
    broken = tmp_path / "broken.duckdb"
    copyfile(demo[0], broken)
    with duckdb.connect(str(broken)) as connection:
        connection.execute("""
            UPDATE refunds SET refunded_at = DATE '2025-01-01'
            WHERE refund_id = (
                SELECT MIN(refund_id) FROM refunds JOIN orders USING (order_id)
                WHERE ordered_at > DATE '2025-01-01'
            )
        """)
    with pytest.raises(ValueError, match="refund dates and status"):
        check_database(broken)


def test_schema_api_lists_business_tables_and_filters_names(demo):
    with TestClient(create_app()) as client:
        response = client.get("/datasets/synth-v1/schema")
        assert response.status_code == 200
        catalog = response.json()
        assert catalog["dataset"]["synthetic"] is True
        assert catalog["dataset"]["as_of_date"] == "2026-10-31"
        assert catalog["recent_six_months_start"] == "2026-05-01"
        assert {table["name"] for table in catalog["tables"]} == set(TABLES)
        assert {metric["name"] for metric in catalog["metrics"]} >= {
            "gross_sales", "refund_total", "net_sales", "aov",
            "repeat_purchase_rate", "category_return_rate", "refund_event_total",
        }
        response = client.get("/datasets/synth-v1/schema", params={"table": "refunds"})
        assert response.status_code == 200
        returned_table, = response.json()["tables"]
        with duckdb.connect(str(demo[0]), read_only=True) as connection:
            actual = connection.execute("DESCRIBE refunds").fetchall()
        assert [(column["name"], column["type"]) for column in returned_table["columns"]] == [
            (name, data_type) for name, data_type, *_ in actual
        ]
        for name in ("dataset_metadata", "refunds; SELECT 1"):
            response = client.get("/datasets/synth-v1/schema", params={"table": name})
            assert response.status_code == 404


def test_gold_queries_support_the_full_seeded_database(demo):
    assert_gold_matches_oracle(GOLD_PATH, demo[0])
    assert {query for metric in metric_definitions() for query in metric.gold_queries} == set(
        load_gold(GOLD_PATH)
    )


def test_gold_queries_against_manually_calculated_refund_fixture():
    queries = load_gold(GOLD_PATH)
    with duckdb.connect(":memory:", config={"threads": 1}) as connection:
        create_tables(connection)
        connection.execute("""
            INSERT INTO customers VALUES
                (1, '华东', DATE '2025-01-01', '搜索'),
                (2, '华东', DATE '2025-01-01', '站内'),
                (3, '华南', DATE '2025-01-01', '站内');
            INSERT INTO products VALUES (1, '家居', '甲', 40), (2, '数码', '乙', 20);
            INSERT INTO orders VALUES
                (1, 1, DATE '2026-07-31', 'completed'),
                (2, 1, DATE '2026-08-01', 'completed'),
                (3, 2, DATE '2026-08-02', 'cancelled'),
                (4, 2, DATE '2026-10-31', 'pending'),
                (5, 2, DATE '2026-04-30', 'completed'),
                (6, 3, DATE '2025-01-01', 'completed');
            INSERT INTO order_items VALUES
                (1, 1, 3, 70, 20), (1, 2, 1, 50, 0), (2, 1, 1, 100, 0),
                (3, 1, 1, 1000, 0), (4, 2, 1, 1000, 0), (5, 1, 1, 100, 0),
                (6, 2, 1, 50, 0);
            INSERT INTO refunds VALUES
                (1, 1, 1, DATE '2026-08-01', 40, 1, '商品破损'),
                (2, 1, 1, DATE '2026-08-02', 55, 1, '商品破损'),
                (3, 1, 2, DATE '2026-08-02', 50, 1, '重复购买');
        """)
        # The first order paid 190 + 50 and refunded 40 + 55 + 50. Net is 95.
        assert connection.execute(queries["G02"]).fetchall() == [(Decimal("490.00"),)]
        assert connection.execute(queries["G03"]).fetchall() == [(Decimal("145.00"),)]
        assert connection.execute(queries["G04"]).fetchall() == [(Decimal("345.00"),)]
        assert connection.execute(queries["G05"]).fetchall() == [("华东", 2, Decimal("97.50"))]
        assert connection.execute(queries["G06"]).fetchall() == [("华东", 1, 1, Decimal("1.0000"))]
        assert connection.execute(queries["G07"]).fetchall() == [
            ("家居", 5, 2, Decimal("0.4000")),
            ("数码", 2, 1, Decimal("0.5000")),
        ]
        assert connection.execute(queries["G08"]).fetchall() == [
            (date(2026, 7, 1), Decimal("95.00")),
            (date(2026, 8, 1), Decimal("100.00")),
        ]
        assert connection.execute(queries["G11"]).fetchall() == [(date(2026, 8, 1), Decimal("145.00"))]
        assert connection.execute(queries["G12"]).fetchall() == [(date(2026, 7, 1), Decimal("145.00"))]
        assert connection.execute("SELECT * FROM orders WHERE ordered_at >= DATE '2027-01-01'").fetchall() == []
