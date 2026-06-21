-- ============================================================
-- 01_schema.sql
-- Schema for the e-commerce sales & customer analytics project.
-- Designed for SQLite (used in this repo) but written in
-- portable ANSI SQL that runs unchanged on PostgreSQL / MySQL.
-- ============================================================

DROP TABLE IF EXISTS customers;
CREATE TABLE customers (
    customer_id          TEXT PRIMARY KEY,
    signup_date           DATE NOT NULL,
    region                TEXT NOT NULL,
    acquisition_channel    TEXT NOT NULL,
    loyalty_score          REAL
);

DROP TABLE IF EXISTS orders;
CREATE TABLE orders (
    order_id              TEXT PRIMARY KEY,
    order_date             DATE NOT NULL,
    customer_id           TEXT NOT NULL REFERENCES customers(customer_id),
    region                TEXT NOT NULL,
    acquisition_channel    TEXT NOT NULL,
    category              TEXT NOT NULL,
    quantity              INTEGER NOT NULL,
    unit_price             REAL NOT NULL,
    discount_pct           REAL NOT NULL,
    gross_revenue          REAL NOT NULL,
    net_revenue            REAL NOT NULL,
    cost                  REAL NOT NULL,
    profit                REAL NOT NULL,
    is_returned            INTEGER NOT NULL,
    shipping_days          INTEGER NOT NULL,
    customer_satisfaction  REAL
);

CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_date ON orders(order_date);
CREATE INDEX idx_orders_category ON orders(category);
