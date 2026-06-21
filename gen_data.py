"""
Generates a realistic synthetic e-commerce sales dataset for a UK-based
online retailer. Includes seasonality, regional skew, category mix,
discounting, returns, and customer repeat-purchase patterns so the
downstream EDA / SQL / ML analysis has genuine signal to find.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

rng = np.random.default_rng(42)

N_CUSTOMERS = 850
N_ORDERS = 4200

regions = ["London", "Manchester", "Birmingham", "Edinburgh", "Glasgow", "Leeds", "Bristol", "Liverpool"]
region_weights = [0.28, 0.16, 0.13, 0.09, 0.08, 0.10, 0.08, 0.08]

categories = {
    "Electronics": (60, 900, 0.18),
    "Home & Garden": (15, 350, 0.32),
    "Fashion": (10, 180, 0.42),
    "Sports & Outdoors": (12, 260, 0.30),
    "Books & Media": (5, 45, 0.10),
    "Beauty & Health": (6, 120, 0.22),
}
cat_names = list(categories.keys())
cat_weights = [0.22, 0.18, 0.20, 0.14, 0.10, 0.16]

channels = ["Organic Search", "Paid Search", "Email", "Social Media", "Direct", "Referral"]
channel_weights = [0.27, 0.20, 0.14, 0.16, 0.15, 0.08]

segments = ["New", "Returning", "VIP"]

# ---- Customers ----
signup_start = datetime(2023, 1, 1)
signup_end = datetime(2025, 9, 30)
cust_ids = [f"CUST-{i:05d}" for i in range(1, N_CUSTOMERS + 1)]
signup_dates = [signup_start + timedelta(days=int(rng.integers(0, (signup_end - signup_start).days))) for _ in cust_ids]
cust_region = rng.choice(regions, size=N_CUSTOMERS, p=region_weights)
cust_channel = rng.choice(channels, size=N_CUSTOMERS, p=channel_weights)
# latent propensity to reorder (drives realistic churn / repeat patterns)
loyalty_score = np.clip(rng.normal(0.45, 0.22, size=N_CUSTOMERS), 0.02, 0.97)

customers = pd.DataFrame({
    "customer_id": cust_ids,
    "signup_date": signup_dates,
    "region": cust_region,
    "acquisition_channel": cust_channel,
    "loyalty_score": loyalty_score,
})

# ---- Orders ----
order_start = datetime(2023, 1, 1)
order_end = datetime(2025, 12, 31)
total_days = (order_end - order_start).days

# seasonality: bump in Nov (Black Friday) and Dec (Christmas)
def seasonal_weight(day_offset):
    d = order_start + timedelta(days=int(day_offset))
    base = 1.0
    if d.month == 11 and 20 <= d.day <= 30:
        base = 3.2
    elif d.month == 12 and d.day <= 24:
        base = 2.4
    elif d.month in (1,):
        base = 0.7
    return base

all_days = np.arange(total_days)
day_weights = np.array([seasonal_weight(d) for d in all_days], dtype=float)
day_weights = day_weights / day_weights.sum()
day_offsets = rng.choice(all_days, size=N_ORDERS, p=day_weights)
order_dates = [order_start + timedelta(days=int(d)) for d in day_offsets]

# customers with higher loyalty_score get picked more often (repeat buyers)
cust_pick_p = loyalty_score / loyalty_score.sum()
order_cust_idx = rng.choice(np.arange(N_CUSTOMERS), size=N_ORDERS, p=cust_pick_p)
order_customer_id = customers["customer_id"].values[order_cust_idx]
order_region = customers["region"].values[order_cust_idx]
order_channel = customers["acquisition_channel"].values[order_cust_idx]

order_category = rng.choice(cat_names, size=N_ORDERS, p=cat_weights)
unit_price = np.zeros(N_ORDERS)
return_rate_cat = np.zeros(N_ORDERS)
for cat, (lo, hi, ret) in categories.items():
    mask = order_category == cat
    unit_price[mask] = rng.uniform(lo, hi, size=mask.sum())
    return_rate_cat[mask] = ret

quantity = rng.integers(1, 5, size=N_ORDERS)
discount_pct = np.clip(rng.choice([0, 0, 0, 5, 10, 15, 20, 25], size=N_ORDERS) / 100, 0, 0.5)
# Black Friday / Christmas orders get heavier discounts
is_peak = np.array([1 if seasonal_weight(d) > 1.5 else 0 for d in day_offsets])
discount_pct = np.where(is_peak == 1, np.clip(discount_pct + rng.uniform(0.05, 0.20, size=N_ORDERS), 0, 0.6), discount_pct)

gross_revenue = unit_price * quantity
net_revenue = gross_revenue * (1 - discount_pct)
cost_ratio = rng.uniform(0.45, 0.68, size=N_ORDERS)  # COGS as % of gross
cost = gross_revenue * cost_ratio
profit = net_revenue - cost

is_returned = rng.binomial(1, return_rate_cat * (1 - 0.4 * (discount_pct > 0)))
shipping_days = np.clip(rng.normal(3.4, 1.4, size=N_ORDERS), 1, 14).round().astype(int)
satisfaction = np.clip(5 - shipping_days * 0.15 - is_returned * 1.8 + rng.normal(0, 0.6, size=N_ORDERS), 1, 5).round(1)

orders = pd.DataFrame({
    "order_id": [f"ORD-{i:06d}" for i in range(1, N_ORDERS + 1)],
    "order_date": order_dates,
    "customer_id": order_customer_id,
    "region": order_region,
    "acquisition_channel": order_channel,
    "category": order_category,
    "quantity": quantity,
    "unit_price": unit_price.round(2),
    "discount_pct": (discount_pct * 100).round(1),
    "gross_revenue": gross_revenue.round(2),
    "net_revenue": net_revenue.round(2),
    "cost": cost.round(2),
    "profit": profit.round(2),
    "is_returned": is_returned,
    "shipping_days": shipping_days,
    "customer_satisfaction": satisfaction,
})
orders = orders.sort_values("order_date").reset_index(drop=True)

# inject a small amount of realistic messiness for the cleaning step to handle
dirty_idx = rng.choice(orders.index, size=60, replace=False)
orders.loc[dirty_idx[:20], "customer_satisfaction"] = np.nan
orders.loc[dirty_idx[20:35], "shipping_days"] = -1  # bad data entry
orders.loc[dirty_idx[35:45], "region"] = orders.loc[dirty_idx[35:45], "region"].str.lower()
dup_rows = orders.loc[dirty_idx[45:55]]
orders = pd.concat([orders, dup_rows], ignore_index=True)  # duplicate rows

out_dir = "/sessions/friendly-busy-fermi/mnt/outputs/portfolio_project/data/raw"
import os
os.makedirs(out_dir, exist_ok=True)
orders.to_csv(f"{out_dir}/orders.csv", index=False)
customers.to_csv(f"{out_dir}/customers.csv", index=False)
print("orders:", orders.shape, "customers:", customers.shape)
print(orders.head(3).to_string())
