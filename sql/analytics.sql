-- SQLite — run against artifacts/retailiq.sqlite.
SELECT store, category, SUM(revenue) AS revenue, SUM(units) AS units
FROM sales GROUP BY store, category ORDER BY revenue DESC;

WITH weekly AS (
 SELECT store, strftime('%Y-%W', date) AS week, SUM(revenue) AS revenue
 FROM sales GROUP BY store, week
), growth AS (
 SELECT *, LAG(revenue) OVER(PARTITION BY store ORDER BY week) AS previous
 FROM weekly
)
SELECT *, ROUND(100.0*(revenue-previous)/NULLIF(previous,0),2) AS growth_pct FROM growth;

SELECT model, SUM(sold)/NULLIF(SUM(demand),0) AS fill_rate, SUM(cost) AS simulated_cost
FROM inventory GROUP BY model;
