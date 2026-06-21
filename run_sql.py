"""
run_sql.py
----------
Loads the cleaned data into a local SQLite database and executes
sql/02_business_questions.sql, printing the result of each query.
This proves out every query in sql/ against real data.

Run:
    python src/run_sql.py
"""
import sqlite3
import pandas as pd
import re

DB_PATH = "/tmp/analytics.db"


def build_db():
    import os
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=MEMORY")
    with open("sql/01_schema.sql") as f:
        conn.executescript(f.read())

    customers = pd.read_csv("data/raw/customers.csv")
    orders = pd.read_csv("data/processed/orders_clean.csv")

    customers.to_sql("customers", conn, if_exists="append", index=False)
    orders[[
        "order_id", "order_date", "customer_id", "region", "acquisition_channel",
        "category", "quantity", "unit_price", "discount_pct", "gross_revenue",
        "net_revenue", "cost", "profit", "is_returned", "shipping_days",
        "customer_satisfaction",
    ]].to_sql("orders", conn, if_exists="append", index=False)
    conn.commit()
    return conn


def split_statements(sql_text: str):
    # split on semicolons that are not inside the script's comments-only lines
    statements = [s.strip() for s in sql_text.split(";") if s.strip() and not s.strip().startswith("--")]
    return statements


def main():
    conn = build_db()
    with open("sql/02_business_questions.sql") as f:
        sql_text = f.read()

    # Split into individual queries: a new block starts at every "-- Qn:" line
    lines = sql_text.splitlines()
    blocks, current, headers, current_header = [], [], [], None
    for line in lines:
        m = re.match(r"--\s*(Q\d+):\s*(.*)", line)
        if m:
            if current_header is not None:
                blocks.append(current)
            current_header = m.group(1)
            headers.append(f"{m.group(1)}: {m.group(2)}")
            current = []
        else:
            current.append(line)
    if current_header is not None:
        blocks.append(current)

    for header, block_lines in zip(headers, blocks):
        # drop any remaining full-comment lines (continuation of the header, separators, etc.)
        query = "\n".join(l for l in block_lines if not l.strip().startswith("--")).strip()
        print(f"\n===== {header} =====")
        try:
            df = pd.read_sql_query(query, conn)
            print(df.head(8).to_string(index=False))
        except Exception as e:
            print("ERROR:", e)

    conn.close()


if __name__ == "__main__":
    main()
