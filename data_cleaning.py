"""
data_cleaning.py
-----------------
Loads the raw orders/customers extracts, fixes data-quality issues that
are typical of real-world order data (duplicate rows, inconsistent
casing, invalid negative values, missing values), and engineers the
features used throughout the rest of the analysis.

Run:
    python src/data_cleaning.py
"""
import pandas as pd
import numpy as np
import os

RAW_DIR = "data/raw"
PROC_DIR = "data/processed"


def load_raw():
    orders = pd.read_csv(f"{RAW_DIR}/orders.csv", parse_dates=["order_date"])
    customers = pd.read_csv(f"{RAW_DIR}/customers.csv", parse_dates=["signup_date"])
    return orders, customers


def clean_orders(orders: pd.DataFrame) -> pd.DataFrame:
    df = orders.copy()
    before = len(df)

    # 1. Drop exact duplicate rows (duplicate order_id is our key signal)
    df = df.drop_duplicates(subset="order_id", keep="first")

    # 2. Normalise text casing inconsistencies (e.g. "birmingham" vs "Birmingham")
    df["region"] = df["region"].str.strip().str.title()

    # 3. Fix invalid negative shipping_days (data-entry errors) -> impute with median per region
    invalid_shipping = df["shipping_days"] < 0
    median_shipping = df.loc[~invalid_shipping, "shipping_days"].median()
    df.loc[invalid_shipping, "shipping_days"] = median_shipping

    # 4. Impute missing satisfaction scores with the category median
    df["customer_satisfaction"] = df.groupby("category")["customer_satisfaction"].transform(
        lambda s: s.fillna(s.median())
    )

    # 5. Feature engineering
    df["order_year"] = df["order_date"].dt.year
    df["order_month"] = df["order_date"].dt.month
    df["order_year_month"] = df["order_date"].dt.to_period("M").astype(str)
    df["is_weekend"] = df["order_date"].dt.dayofweek.isin([5, 6])
    df["profit_margin_pct"] = np.where(
        df["net_revenue"] > 0, (df["profit"] / df["net_revenue"]) * 100, 0
    )
    df["aov_bucket"] = pd.cut(
        df["net_revenue"],
        bins=[0, 25, 75, 150, 300, np.inf],
        labels=["<£25", "£25-75", "£75-150", "£150-300", "£300+"],
    )

    after = len(df)
    print(f"[clean_orders] rows before={before} after_dedup={after} "
          f"(removed {before - after} duplicate rows)")
    print(f"[clean_orders] imputed {invalid_shipping.sum()} invalid shipping_days values")
    return df


def build_customer_features(orders: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """RFM-style aggregation: Recency, Frequency, Monetary value per customer."""
    snapshot_date = orders["order_date"].max() + pd.Timedelta(days=1)

    agg = orders.groupby("customer_id").agg(
        recency_days=("order_date", lambda s: (snapshot_date - s.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("net_revenue", "sum"),
        avg_order_value=("net_revenue", "mean"),
        total_profit=("profit", "sum"),
        return_rate=("is_returned", "mean"),
        avg_satisfaction=("customer_satisfaction", "mean"),
        first_purchase=("order_date", "min"),
        last_purchase=("order_date", "max"),
    ).reset_index()

    cust = customers.merge(agg, on="customer_id", how="left")
    cust["frequency"] = cust["frequency"].fillna(0)
    cust["monetary"] = cust["monetary"].fillna(0)
    cust["recency_days"] = cust["recency_days"].fillna(
        (snapshot_date - cust["signup_date"]).dt.days
    )
    # churn label: no purchase in the most recent 180 days but has purchased before
    cust["churned"] = ((cust["recency_days"] > 180) & (cust["frequency"] > 0)).astype(int)
    return cust


def main():
    os.makedirs(PROC_DIR, exist_ok=True)
    orders, customers = load_raw()
    orders_clean = clean_orders(orders)
    customer_features = build_customer_features(orders_clean, customers)

    orders_clean.to_csv(f"{PROC_DIR}/orders_clean.csv", index=False)
    customer_features.to_csv(f"{PROC_DIR}/customer_features.csv", index=False)

    print("\n[main] Saved cleaned datasets to", PROC_DIR)
    print(orders_clean.describe(include="all").T[["count", "mean", "std"]].head(10))


if __name__ == "__main__":
    main()
