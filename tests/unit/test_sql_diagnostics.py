from insight_agent.database.sql_diagnostics import catalog_repair_hints, cross_query_ctes, sql_identity


def test_binder_column_owner_and_catalog_path():
    hints = catalog_repair_hints("SELECT p.region FROM products p JOIN order_items i USING (product_id)",
                                'Binder Error: Table "p" does not have a column named "region"',
                                ["products", "order_items", "orders", "customers"])
    assert hints == [{
        "column": "region", "type": "VARCHAR", "owner": "customers",
        "join_path": [["order_items.order_id = orders.order_id"], ["orders.customer_id = customers.customer_id"]],
    }]
    assert not catalog_repair_hints("SELECT region FROM products", 'Referenced column "region" not found', ["products"])


def test_cte_scope_and_deduplication():
    prior = ["WITH counts AS (SELECT COUNT(*) AS n FROM orders) SELECT n FROM counts"]
    assert cross_query_ctes("SELECT n FROM counts", prior) == ["counts"]
    assert cross_query_ctes(prior[0], prior) == []
    assert cross_query_ctes("SELECT n FROM other_table", prior) == []
    assert cross_query_ctes("SELECT n FROM counts; SELECT n FROM counts", prior) == []
    assert sql_identity(" select   count(*) from Orders ") == sql_identity("SELECT COUNT(*) FROM orders")
    assert sql_identity("SELECT ' A ' FROM orders") != sql_identity("SELECT 'a' FROM orders")
