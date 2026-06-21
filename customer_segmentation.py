"""
customer_segmentation.py
-------------------------
RFM (Recency, Frequency, Monetary) scoring + KMeans clustering to
segment customers into actionable marketing groups.

Run:
    python src/customer_segmentation.py
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

FIG_DIR = "reports/figures"


def rfm_scores(cust: pd.DataFrame) -> pd.DataFrame:
    df = cust.copy()
    df["R_score"] = pd.qcut(df["recency_days"].rank(method="first"), 4, labels=[4, 3, 2, 1]).astype(int)
    df["F_score"] = pd.qcut(df["frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    df["M_score"] = pd.qcut(df["monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    df["RFM_score"] = df["R_score"] + df["F_score"] + df["M_score"]

    def label(row):
        if row["RFM_score"] >= 10:
            return "Champions"
        elif row["RFM_score"] >= 8:
            return "Loyal Customers"
        elif row["RFM_score"] >= 6:
            return "Potential Loyalists"
        elif row["RFM_score"] >= 4:
            return "At Risk"
        else:
            return "Hibernating"

    df["rfm_segment"] = df.apply(label, axis=1)
    return df


def kmeans_segments(cust: pd.DataFrame, k: int = 4):
    features = cust[["recency_days", "frequency", "monetary"]].fillna(0)
    scaled = StandardScaler().fit_transform(features)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    cust = cust.copy()
    cust["cluster"] = km.fit_predict(scaled)

    summary = cust.groupby("cluster").agg(
        customers=("customer_id", "count"),
        avg_recency=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    ).round(1)
    return cust, summary


def plot_segments(cust: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5), dpi=85)
    seg_counts = cust["rfm_segment"].value_counts()
    sns.barplot(x=seg_counts.values, y=seg_counts.index, ax=ax, color="#0f766e")
    ax.set_title("Customer Count by RFM Segment", fontsize=12, fontweight="bold")
    ax.set_xlabel("Customers")
    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(f"{FIG_DIR}/06_rfm_segments.png")
    plt.close()


def main():
    cust = pd.read_csv("data/processed/customer_features.csv")
    cust = rfm_scores(cust)
    cust, cluster_summary = kmeans_segments(cust)
    plot_segments(cust)

    print("=== RFM Segment Distribution ===")
    print(cust["rfm_segment"].value_counts().to_string())
    print("\n=== KMeans Cluster Profile (k=4) ===")
    print(cluster_summary.to_string())

    cust.to_csv("data/processed/customer_segments.csv", index=False)
    print("\n[main] Saved data/processed/customer_segments.csv")


if __name__ == "__main__":
    main()
