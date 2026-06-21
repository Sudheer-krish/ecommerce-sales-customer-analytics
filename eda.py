"""
eda.py
------
Exploratory analysis answering the core business questions a Data
Analyst would be asked in this scenario, and saves the supporting
charts to reports/figures/.

Run:
    python src/eda.py
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_theme(style="whitegrid", palette="muted")
FIG_DIR = "reports/figures"
os.makedirs(FIG_DIR, exist_ok=True)


def load():
    return pd.read_csv("data/processed/orders_clean.csv", parse_dates=["order_date"])


def kpi_summary(df: pd.DataFrame) -> dict:
    kpis = {
        "total_revenue": df["net_revenue"].sum(),
        "total_profit": df["profit"].sum(),
        "total_orders": df["order_id"].nunique(),
        "avg_order_value": df["net_revenue"].mean(),
        "overall_margin_pct": df["profit"].sum() / df["net_revenue"].sum() * 100,
        "return_rate_pct": df["is_returned"].mean() * 100,
        "avg_shipping_days": df["shipping_days"].mean(),
        "avg_satisfaction": df["customer_satisfaction"].mean(),
    }
    return kpis


def monthly_revenue_trend(df):
    monthly = df.groupby("order_year_month").agg(
        revenue=("net_revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique")
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(11, 4.5), dpi=85)
    ax1.plot(monthly["order_year_month"], monthly["revenue"], marker="o", color="#2563eb", label="Net Revenue")
    ax1.plot(monthly["order_year_month"], monthly["profit"], marker="o", color="#16a34a", label="Profit")
    ax1.set_xticklabels(monthly["order_year_month"], rotation=60, ha="right", fontsize=7)
    ax1.set_ylabel("£")
    ax1.set_title("Monthly Net Revenue & Profit (2023-2025)", fontsize=12, fontweight="bold")
    ax1.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/01_monthly_revenue_trend.png")
    plt.close()
    return monthly


def category_performance(df):
    cat = df.groupby("category").agg(
        revenue=("net_revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique")
    ).sort_values("revenue", ascending=False).reset_index()
    cat["margin_pct"] = cat["profit"] / cat["revenue"] * 100

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=85)
    sns.barplot(data=cat, y="category", x="revenue", ax=ax, color="#2563eb")
    ax.set_title("Revenue by Product Category", fontsize=12, fontweight="bold")
    ax.set_xlabel("Net Revenue (£)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/02_category_revenue.png")
    plt.close()
    return cat


def regional_performance(df):
    reg = df.groupby("region").agg(
        revenue=("net_revenue", "sum"), orders=("order_id", "nunique"),
        avg_satisfaction=("customer_satisfaction", "mean")
    ).sort_values("revenue", ascending=False).reset_index()

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=85)
    sns.barplot(data=reg, x="region", y="revenue", ax=ax, color="#7c3aed")
    ax.set_title("Revenue by Region", fontsize=12, fontweight="bold")
    ax.set_ylabel("Net Revenue (£)")
    ax.set_xlabel("")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/03_regional_revenue.png")
    plt.close()
    return reg


def discount_margin_relationship(df):
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=85)
    bins = pd.cut(df["discount_pct"], bins=[-1, 0, 5, 10, 15, 20, 100])
    grp = df.groupby(bins)["profit_margin_pct"].mean().reset_index()
    grp["discount_pct"] = grp["discount_pct"].astype(str)
    sns.barplot(data=grp, x="discount_pct", y="profit_margin_pct", ax=ax, color="#dc2626")
    ax.set_title("Avg Profit Margin vs Discount Band", fontsize=12, fontweight="bold")
    ax.set_xlabel("Discount Band (%)")
    ax.set_ylabel("Avg Profit Margin (%)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/04_discount_vs_margin.png")
    plt.close()


def channel_performance(df):
    ch = df.groupby("acquisition_channel").agg(
        revenue=("net_revenue", "sum"), orders=("order_id", "nunique")
    ).sort_values("revenue", ascending=False).reset_index()

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=85)
    sns.barplot(data=ch, y="acquisition_channel", x="revenue", ax=ax, color="#0891b2")
    ax.set_title("Revenue by Acquisition Channel", fontsize=12, fontweight="bold")
    ax.set_xlabel("Net Revenue (£)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/05_channel_revenue.png")
    plt.close()
    return ch


def main():
    df = load()
    kpis = kpi_summary(df)
    print("=== KPI Summary ===")
    for k, v in kpis.items():
        print(f"  {k}: {v:,.2f}")

    monthly = monthly_revenue_trend(df)
    cat = category_performance(df)
    reg = regional_performance(df)
    discount_margin_relationship(df)
    ch = channel_performance(df)

    print("\n=== Top categories by revenue ===")
    print(cat.to_string(index=False))
    print("\n=== Regions by revenue ===")
    print(reg.to_string(index=False))
    print("\n=== Channels by revenue ===")
    print(ch.to_string(index=False))
    print(f"\n[main] Saved {len(os.listdir(FIG_DIR))} figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
