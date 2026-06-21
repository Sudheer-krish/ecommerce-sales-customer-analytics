"""
build_dashboard.py
--------------------
Builds a single self-contained interactive HTML dashboard (Plotly)
summarising the headline KPIs, monthly trend, category/region mix,
and customer segments. Acts as the BI-tool deliverable (Power BI /
Tableau equivalent) for this project — open dashboard/index.html in
any browser, no server required.

Run:
    python src/build_dashboard.py
"""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio


def load():
    orders = pd.read_csv("data/processed/orders_clean.csv", parse_dates=["order_date"])
    cust = pd.read_csv("data/processed/customer_segments.csv")
    return orders, cust


def main():
    orders, cust = load()

    monthly = orders.groupby("order_year_month").agg(
        revenue=("net_revenue", "sum"), profit=("profit", "sum")
    ).reset_index()
    cat = orders.groupby("category")["net_revenue"].sum().sort_values(ascending=False)
    reg = orders.groupby("region")["net_revenue"].sum().sort_values(ascending=False)
    seg = cust["rfm_segment"].value_counts()

    total_revenue = orders["net_revenue"].sum()
    total_profit = orders["profit"].sum()
    total_orders = orders["order_id"].nunique()
    aov = orders["net_revenue"].mean()
    margin = total_profit / total_revenue * 100
    return_rate = orders["is_returned"].mean() * 100

    fig = make_subplots(
        rows=3, cols=2,
        specs=[[{"colspan": 2}, None],
               [{"type": "domain"}, {"type": "xy"}],
               [{"type": "xy"}, {"type": "domain"}]],
        subplot_titles=("Monthly Revenue & Profit", "Revenue by Category",
                         "Revenue by Region", "Customer Segments (RFM)"),
        vertical_spacing=0.12, row_heights=[0.42, 0.29, 0.29],
    )

    fig.add_trace(go.Scatter(x=monthly["order_year_month"], y=monthly["revenue"],
                              name="Revenue", mode="lines+markers", line=dict(color="#2563eb")), row=1, col=1)
    fig.add_trace(go.Scatter(x=monthly["order_year_month"], y=monthly["profit"],
                              name="Profit", mode="lines+markers", line=dict(color="#16a34a")), row=1, col=1)

    fig.add_trace(go.Pie(labels=cat.index, values=cat.values, hole=0.45,
                          marker=dict(colors=["#2563eb", "#7c3aed", "#0891b2", "#16a34a", "#dc2626", "#ea580c"])),
                  row=2, col=1)

    fig.add_trace(go.Bar(x=reg.index, y=reg.values, marker_color="#7c3aed", showlegend=False), row=2, col=2)

    fig.add_trace(go.Bar(x=seg.values, y=seg.index, orientation="h", marker_color="#0f766e", showlegend=False),
                  row=3, col=1)

    top_clusters = cust.groupby("cluster").agg(customers=("customer_id", "count"),
                                                monetary=("monetary", "mean")).reset_index()
    fig.add_trace(go.Pie(labels=[f"Cluster {c}" for c in top_clusters["cluster"]],
                          values=top_clusters["customers"], hole=0.45), row=3, col=2)

    fig.update_layout(
        height=950,
        title=dict(
            text=(f"<b>E-Commerce Sales & Customer Analytics Dashboard</b><br>"
                  f"<span style='font-size:13px'>Revenue: £{total_revenue:,.0f} &nbsp;|&nbsp; "
                  f"Profit: £{total_profit:,.0f} &nbsp;|&nbsp; Orders: {total_orders:,} &nbsp;|&nbsp; "
                  f"AOV: £{aov:,.0f} &nbsp;|&nbsp; Margin: {margin:.1f}% &nbsp;|&nbsp; "
                  f"Return rate: {return_rate:.1f}%</span>"),
            x=0.02, xanchor="left",
        ),
        template="plotly_white",
        font=dict(family="Inter, Arial, sans-serif"),
        margin=dict(t=120),
    )
    fig.update_xaxes(tickangle=60, tickfont=dict(size=8), row=1, col=1)

    import os
    os.makedirs("dashboard", exist_ok=True)
    pio.write_html(fig, file="dashboard/index.html", include_plotlyjs="cdn", full_html=True)
    print("[main] Wrote dashboard/index.html")


if __name__ == "__main__":
    main()
