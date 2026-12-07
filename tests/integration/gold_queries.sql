-- G01 全期完成了多少笔订单？
SELECT COUNT(*) AS completed_orders
FROM orders
WHERE status = 'completed';

-- G02 全期折后销售额是多少？
SELECT COALESCE(SUM(i.quantity * i.unit_price - i.discount_amount), 0) AS gross_sales
FROM order_items i
JOIN orders o USING (order_id)
WHERE o.status = 'completed';

-- G03 全期按原订单计的退款额是多少？
WITH order_refunds AS (
    SELECT order_id, SUM(refund_amount) AS refund FROM refunds GROUP BY order_id
)
SELECT COALESCE(SUM(r.refund), 0) AS refund_total
FROM orders o JOIN order_refunds r USING (order_id)
WHERE o.status = 'completed';

-- G04 全期净销售额是多少？
WITH sale AS (
    SELECT order_id, SUM(quantity * unit_price - discount_amount) AS gross
    FROM order_items GROUP BY order_id
), refund AS (
    SELECT order_id, SUM(refund_amount) AS refunded FROM refunds GROUP BY order_id
)
SELECT COALESCE(SUM(s.gross - COALESCE(r.refunded, 0)), 0) AS net_sales
FROM orders o JOIN sale s USING (order_id) LEFT JOIN refund r USING (order_id)
WHERE o.status = 'completed';

-- G05 2026 年第三季度各地区净客单价是多少？
WITH sale AS (
    SELECT order_id, SUM(quantity * unit_price - discount_amount) AS gross
    FROM order_items GROUP BY order_id
), refund AS (
    SELECT order_id, SUM(refund_amount) AS refunded FROM refunds GROUP BY order_id
)
SELECT c.region, COUNT(*) AS completed_orders,
       CAST(ROUND(SUM(s.gross - COALESCE(r.refunded, 0)) / NULLIF(COUNT(*), 0), 2)
            AS DECIMAL(18,2)) AS aov
FROM orders o JOIN customers c USING (customer_id)
JOIN sale s USING (order_id) LEFT JOIN refund r USING (order_id)
WHERE o.status = 'completed'
  AND o.ordered_at >= DATE '2026-07-01' AND o.ordered_at < DATE '2026-10-01'
GROUP BY c.region ORDER BY c.region;

-- G06 最近六个月各地区的活跃购买客户数和复购率是多少？
WITH anchor AS (
    SELECT MAX(ordered_at) AS as_of FROM orders
), customer_orders AS (
    SELECT c.region, o.customer_id, COUNT(DISTINCT o.order_id) AS orders_placed
    FROM orders o JOIN customers c USING (customer_id) CROSS JOIN anchor
    WHERE o.status = 'completed'
      AND o.ordered_at BETWEEN DATE_TRUNC('month', as_of) - INTERVAL '5 months' AND as_of
    GROUP BY c.region, o.customer_id
)
SELECT region, COUNT(*) AS buying_customers,
       COUNT(*) FILTER (WHERE orders_placed >= 2) AS repeat_customers,
       CAST(ROUND(COUNT(*) FILTER (WHERE orders_placed >= 2) / NULLIF(COUNT(*), 0), 4)
            AS DECIMAL(9,4)) AS repeat_purchase_rate
FROM customer_orders GROUP BY region ORDER BY region;

-- G07 各品类的售出件数、退回件数和全期退货率是多少？
WITH returns_by_line AS (
    SELECT order_id, product_id, SUM(returned_quantity) AS returned
    FROM refunds GROUP BY order_id, product_id
)
SELECT p.category, SUM(i.quantity) AS units_sold,
       SUM(COALESCE(r.returned, 0)) AS units_returned,
       CAST(ROUND(SUM(COALESCE(r.returned, 0)) / NULLIF(SUM(i.quantity), 0), 4)
            AS DECIMAL(9,4)) AS return_rate
FROM order_items i JOIN orders o USING (order_id) JOIN products p USING (product_id)
LEFT JOIN returns_by_line r USING (order_id, product_id)
WHERE o.status = 'completed'
GROUP BY p.category ORDER BY p.category;

-- G08 最近六个月逐月净销售额是多少？
WITH anchor AS (
    SELECT MAX(ordered_at) AS as_of FROM orders
), sale AS (
    SELECT order_id, SUM(quantity * unit_price - discount_amount) AS gross
    FROM order_items GROUP BY order_id
), refund AS (
    SELECT order_id, SUM(refund_amount) AS refunded FROM refunds GROUP BY order_id
)
SELECT CAST(DATE_TRUNC('month', o.ordered_at) AS DATE) AS month,
       SUM(s.gross - COALESCE(r.refunded, 0)) AS net_sales
FROM orders o JOIN sale s USING (order_id) LEFT JOIN refund r USING (order_id)
CROSS JOIN anchor
WHERE o.status = 'completed'
  AND o.ordered_at BETWEEN DATE_TRUNC('month', as_of) - INTERVAL '5 months' AND as_of
GROUP BY 1 ORDER BY 1;

-- G09 2026 年第三季度各地区净销售额是多少？
WITH sale AS (
    SELECT order_id, SUM(quantity * unit_price - discount_amount) AS gross
    FROM order_items GROUP BY order_id
), refund AS (
    SELECT order_id, SUM(refund_amount) AS refunded FROM refunds GROUP BY order_id
)
SELECT c.region, SUM(s.gross - COALESCE(r.refunded, 0)) AS net_sales
FROM orders o JOIN customers c USING (customer_id)
JOIN sale s USING (order_id) LEFT JOIN refund r USING (order_id)
WHERE o.status = 'completed'
  AND o.ordered_at >= DATE '2026-07-01' AND o.ordered_at < DATE '2026-10-01'
GROUP BY c.region ORDER BY c.region;

-- G10 2026 年第三季度各渠道营销费用是多少？
SELECT channel, SUM(spend_amount) AS marketing_spend
FROM marketing_spend
WHERE spend_date >= DATE '2026-07-01' AND spend_date < DATE '2026-10-01'
GROUP BY channel ORDER BY channel;

-- G11 最近六个月按退款发生月计的退款额是多少？
WITH anchor AS (SELECT MAX(ordered_at) AS as_of FROM orders)
SELECT CAST(DATE_TRUNC('month', r.refunded_at) AS DATE) AS month,
       SUM(r.refund_amount) AS refund_event_total
FROM refunds r JOIN orders o USING (order_id) CROSS JOIN anchor
WHERE o.status = 'completed'
  AND r.refunded_at BETWEEN DATE_TRUNC('month', as_of) - INTERVAL '5 months' AND as_of
GROUP BY 1 ORDER BY 1;

-- G12 最近六个月按原订单月计的退款额是多少？
WITH anchor AS (
    SELECT MAX(ordered_at) AS as_of FROM orders
), order_refunds AS (
    SELECT order_id, SUM(refund_amount) AS refunded FROM refunds GROUP BY order_id
)
SELECT CAST(DATE_TRUNC('month', o.ordered_at) AS DATE) AS month,
       SUM(r.refunded) AS refund_total
FROM orders o JOIN order_refunds r USING (order_id) CROSS JOIN anchor
WHERE o.status = 'completed'
  AND o.ordered_at BETWEEN DATE_TRUNC('month', as_of) - INTERVAL '5 months' AND as_of
GROUP BY 1 ORDER BY 1;

-- G13 2026 年第三季度各地区的营销费用和新注册客户数是多少？
WITH spend AS (
    SELECT region, SUM(spend_amount) AS total
    FROM marketing_spend
    WHERE spend_date >= DATE '2026-07-01' AND spend_date < DATE '2026-10-01'
    GROUP BY region
), signups AS (
    SELECT region, COUNT(DISTINCT customer_id) AS customers
    FROM customers
    WHERE signup_date >= DATE '2026-07-01' AND signup_date < DATE '2026-10-01'
    GROUP BY region
)
SELECT s.region, s.total, COALESCE(c.customers, 0) AS new_customers
FROM spend s LEFT JOIN signups c USING (region) ORDER BY s.region;

-- G14 最近六个月销量前五的商品及件数是多少？
WITH anchor AS (SELECT MAX(ordered_at) AS as_of FROM orders)
SELECT i.product_id, SUM(i.quantity) AS units_sold
FROM order_items i JOIN orders o USING (order_id) CROSS JOIN anchor
WHERE o.status = 'completed'
  AND o.ordered_at BETWEEN DATE_TRUNC('month', as_of) - INTERVAL '5 months' AND as_of
GROUP BY i.product_id ORDER BY units_sold DESC, i.product_id LIMIT 5;

-- G15 全期各状态分别有多少笔订单？
SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status ORDER BY status;
