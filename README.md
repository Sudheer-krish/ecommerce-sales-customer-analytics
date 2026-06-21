# E-Commerce Sales & Customer Analytics

End-to-end data analytics project on a UK-based online retailer's order data — from raw, messy transactional data through to an interactive dashboard, SQL business-question answers, customer segmentation, and a churn prediction model.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-data%20wrangling-150458?logo=pandas&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-SQLite-4479A1?logo=sqlite&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-machine%20learning-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-interactive%20dashboard-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

## Why this project

Retail/e-commerce businesses live and die on three questions: where is revenue actually coming from, which customers are worth protecting, and is the business bleeding margin without realising it. This project answers all three using the kind of messy, imperfect order data a Data Analyst is handed in the real world — not a pre-cleaned Kaggle CSV.

## Business questions answered

1. How is revenue trending month over month, and how strong is seasonality?
2. Which product categories and regions actually drive profit, not just revenue?
3. Is the company's discounting strategy growing profit or just buying revenue?
4. Which customers are most valuable, and which are at risk of churning?
5. What actually predicts churn — and can we catch it before satisfaction drops?

## Dataset

A synthetically generated but realistically distributed dataset of **4,200 orders** from **850 customers** across 8 UK regions (London, Manchester, Birmingham, Edinburgh, Glasgow, Leeds, Bristol, Liverpool), spanning Jan 2023–Dec 2025. It includes genuine real-world messiness — duplicate rows, inconsistent text casing, invalid negative values, missing fields — handled explicitly in `src/data_cleaning.py` rather than assumed away.

| File | Description |
|---|---|
| `data/raw/orders.csv` | Raw order-level transactions (pre-cleaning) |
| `data/raw/customers.csv` | Customer master data: signup date, region, acquisition channel |

Schema, generation logic, and the seasonality/discount/return-rate assumptions are documented in [`gen_data.py`](gen_data.py).

## Project structure

```
├── data/raw/                  Raw extracts (orders, customers)
├── src/
│   ├── data_cleaning.py       Dedup, fix invalid values, feature engineering, RFM base table
│   ├── eda.py                 KPI summary + 5 exploratory charts
│   ├── run_sql.py             Loads data into SQLite and runs sql/02_business_questions.sql
│   ├── customer_segmentation.py   RFM scoring + KMeans clustering
│   ├── churn_prediction_model.py  Random Forest vs Logistic Regression churn model
│   └── build_dashboard.py     Builds the interactive Plotly dashboard
├── sql/
│   ├── 01_schema.sql           Table definitions
│   └── 02_business_questions.sql  10 analytical queries (CTEs, window functions, joins)
├── notebooks/
│   └── full_analysis.ipynb    Executed end-to-end walkthrough notebook
├── dashboard/
│   └── index.html             Self-contained interactive dashboard (open directly in a browser)
├── reports/figures/           Saved chart images
└── requirements.txt
```

## Key findings

**1. Revenue is heavily seasonal — November and December alone account for a disproportionate share of annual sales.** Planning, staffing and stock decisions need to be built around this peak rather than an averaged monthly run-rate.

![Monthly revenue and profit trend](reports/figures/01_monthly_revenue_trend.png)

**2. Electronics dominates revenue but margin is consistent (~36%) across every category** — there's no single underperforming category dragging down profitability.

![Revenue by category](reports/figures/02_category_revenue.png)

**3. Discounting is a margin trap.** Average profit margin falls from **43.3% at no discount to 22.6% at 20%+ discount**. Discounting is growing top-line revenue but quietly eroding the bottom line — it should be targeted at clearing specific slow-moving stock, not used as a blanket growth lever.

![Discount band vs profit margin](reports/figures/04_discount_vs_margin.png)

**4. London leads on absolute revenue, but Liverpool and Edinburgh have the highest average order value** — regional strategy shouldn't just chase order volume.

![Revenue by region](reports/figures/03_regional_revenue.png)

**5. RFM segmentation cleanly separates the customer base into actionable tiers** — Champions (252 customers) and Loyal Customers (201) drive a disproportionate share of lifetime value, while 108 customers have fully Hibernated and are unlikely to be worth re-activation spend.

![RFM customer segments](reports/figures/06_rfm_segments.png)

**6. Order frequency and total monetary value are the strongest predictors of churn — stronger than satisfaction score.** This means retention teams can act on declining purchase cadence *before* a customer ever reports being unhappy.

![Churn model feature importance](reports/figures/07_churn_feature_importance.png)

Full SQL output, the cohort retention analysis, and the model's precision/recall/ROC-AUC numbers are in [`notebooks/full_analysis.ipynb`](notebooks/full_analysis.ipynb) and printed by `src/run_sql.py` / `src/churn_prediction_model.py`.

## Interactive dashboard

[`dashboard/index.html`](dashboard/index.html) — a self-contained Plotly dashboard (no server needed, just open it in a browser) showing live KPI cards, the monthly trend, category and region breakdowns, and customer segment distribution. Built with `src/build_dashboard.py`.

## SQL

Ten business questions are answered in [`sql/02_business_questions.sql`](sql/02_business_questions.sql), including month-over-month growth with `LAG()` window functions, a 90-day cohort retention analysis built on correlated subqueries, `RANK()`-based regional leaderboards, and a churn-risk query joining customers to their order history. All queries are verified against the cleaned dataset in `src/run_sql.py`.

## Machine learning

`src/churn_prediction_model.py` benchmarks a Random Forest against a Logistic Regression baseline for predicting customer churn (no purchase in 180+ days), using a proper `ColumnTransformer` + `Pipeline` to handle numeric scaling and categorical encoding without leakage. Reports ROC-AUC, precision/recall, and feature importance — model performance is reported honestly (ROC-AUC ≈ 0.72–0.73), not inflated.

## How to reproduce

```bash
pip install -r requirements.txt

python src/data_cleaning.py          # clean raw data, engineer features
python src/eda.py                    # generate KPI summary + charts
python src/run_sql.py                # build SQLite db, run all 10 SQL queries
python src/customer_segmentation.py  # RFM + KMeans segmentation
python src/churn_prediction_model.py # train & evaluate churn models
python src/build_dashboard.py        # build the interactive HTML dashboard
```

Or open [`notebooks/full_analysis.ipynb`](notebooks/full_analysis.ipynb) for the full narrative walkthrough with inline outputs already executed.

## Skills demonstrated

`SQL (CTEs, window functions, joins)` · `Python (pandas, numpy)` · `Data cleaning & validation` · `Exploratory data analysis` · `Data visualization (matplotlib, seaborn, Plotly)` · `Customer segmentation (RFM, KMeans)` · `Predictive modeling (scikit-learn)` · `Interactive dashboarding` · `Business storytelling`

## Author

**Sudheer Rendla** — Data Analyst | SQL · Python · Power BI · Tableau
[LinkedIn](https://linkedin.com/in/rendla-sudheer) · rendlasudheerkrishnareddy@gmail.com

## License

MIT — see [LICENSE](LICENSE).
