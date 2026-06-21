-- ============================================================
-- 02_business_questions.sql
-- Ten analytical queries answering realistic stakeholder
-- questions for the e-commerce business. Demonstrates window
-- functions, CTEs, joins, aggregation, and ranking.
-- ============================================================

-- Q1: Month-over-month revenue growth rate
WITH monthly AS (
    SELECT strftime('%Y-%m', order_date) AS year_month,
           SUM(net_revenue) AS revenue
    FROM orders
    GROUP BY 1
)
SELECT year_month,
       revenue,
       ROUND(
         100.0 * (revenue - LAG(revenue) OVER (ORDER BY year_month))
         / LAG(revenue) OVER (ORDER BY year_month), 2
       ) AS mom_growth_pct
FROM monthly
ORDER BY year_month;


-- Q2: Top 10 customers by lifetime net revenue
SELECT c.customer_id,
       c.region,
       c.acquisition_channel,
       COUNT(DISTINCT o.order_id) AS total_orders,
       ROUND(SUM(o.net_revenue), 2) AS lifetime_revenue,
       ROUND(AVG(o.net_revenue), 2) AS avg_order_value
FROM customers c
JOIN orders o ON o.customer_id = c.customer_id
GROUP BY c.customer_id
ORDER BY lifetime_revenue DESC
LIMIT 10;


-- Q3: Revenue, profit margin, and return rate by category
SELECT category,
       COUNT(DISTINCT order_id) AS orders,
       ROUND(SUM(net_revenue), 2) AS revenue,
       ROUND(SUM(profit), 2) AS profit,
       ROUND(100.0 * SUM(profit) / SUM(net_revenue), 2) AS margin_pct,
       ROUND(100.0 * AVG(is_returned), 2) AS return_rate_pct
FROM orders
GROUP BY category
ORDER BY revenue DESC;


-- Q4: Regional performance ranked by revenue per order
SELECT region,
       COUNT(DISTINCT order_id) AS orders,
       ROUND(SUM(net_revenue), 2) AS revenue,
       ROUND(AVG(net_revenue), 2) AS avg_order_value,
       RANK() OVER (ORDER BY SUM(net_revenue) DESC) AS revenue_rank
FROM orders
GROUP BY region;


-- Q5: Does discounting actually grow net profit, or just revenue?
SELECT
  CASE
    WHEN discount_pct = 0 THEN 'No discount'
    WHEN discount_pct <= 10 THEN 'Low (1-10%)'
    WHEN discount_pct <= 20 THEN 'Medium (11-20%)'
    ELSE 'High (20%+)'
  END AS discount_band,
  COUNT(*) AS orders,
  ROUND(AVG(net_revenue), 2) AS avg_revenue,
  ROUND(AVG(profit), 2) AS avg_profit,
  ROUND(100.0 * AVG(profit) / AVG(net_revenue), 2) AS avg_margin_pct
FROM orders
GROUP BY discount_band
ORDER BY avg_margin_pct DESC;


-- Q6: Customer cohort retention - % of customers who ordered again
-- within 90 days of their first purchase, by signup month
WITH first_orders AS (
    SELECT customer_id, MIN(order_date) AS first_order_date
    FROM orders
    GROUP BY customer_id
),
repeat_flags AS (
    SELECT f.customer_id,
           strftime('%Y-%m', f.first_order_date) AS cohort_month,
           CASE WHEN EXISTS (
               SELECT 1 FROM orders o2
               WHERE o2.customer_id = f.customer_id
                 AND o2.order_date > f.first_order_date
                 AND o2.order_date <= date(f.first_order_date, '+90 days')
           ) THEN 1 ELSE 0 END AS repeated_within_90d
    FROM first_orders f
)
SELECT cohort_month,
       COUNT(*) AS cohort_size,
       SUM(repeated_within_90d) AS repeat_customers,
       ROUND(100.0 * SUM(repeated_within_90d) / COUNT(*), 2) AS repeat_rate_pct
FROM repeat_flags
GROUP BY cohort_month
ORDER BY cohort_month;


-- Q7: Average order value (AOV) and order frequency by acquisition channel
SELECT acquisition_channel,
       COUNT(DISTINCT order_id) AS orders,
       COUNT(DISTINCT customer_id) AS customers,
       ROUND(AVG(net_revenue), 2) AS aov,
       ROUND(1.0 * COUNT(DISTINCT order_id) / COUNT(DISTINCT customer_id), 2) AS orders_per_customer
FROM orders
GROUP BY acquisition_channel
ORDER BY aov DESC;


-- Q8: Shipping speed vs customer satisfaction
SELECT shipping_days,
       COUNT(*) AS orders,
       ROUND(AVG(customer_satisfaction), 2) AS avg_satisfaction,
       ROUND(100.0 * AVG(is_returned), 2) AS return_rate_pct
FROM orders
GROUP BY shipping_days
ORDER BY shipping_days;


-- Q9: Year-over-year comparison for the same calendar month (seasonality check)
SELECT
  strftime('%m', order_date) AS month_no,
  strftime('%Y', order_date) AS year,
  ROUND(SUM(net_revenue), 2) AS revenue
FROM orders
GROUP BY month_no, year
ORDER BY month_no, year;


-- Q10: Customers at risk of churn - no order in the last 180 days
-- but who had previously ordered at least twice (high-value at-risk segment)
SELECT c.customer_id,
       c.region,
       MAX(o.order_date) AS last_order_date,
       COUNT(DISTINCT o.order_id) AS lifetime_orders,
       ROUND(SUM(o.net_revenue), 2) AS lifetime_revenue
FROM customers c
JOIN orders o ON o.customer_id = c.customer_id
GROUP BY c.customer_id
HAVING COUNT(DISTINCT o.order_id) >= 2
   AND julianday((SELECT MAX(order_date) FROM orders)) - julianday(MAX(o.order_date)) > 180
ORDER BY lifetime_revenue DESC
LIMIT 20;
