"""
churn_prediction_model.py
---------------------------
Predicts which customers are likely to churn (no purchase in the
last 180 days) using a Random Forest classifier, benchmarked
against a Logistic Regression baseline. Reports precision/recall/
F1/ROC-AUC and feature importance.

Run:
    python src/churn_prediction_model.py
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, RocCurveDisplay
import os

FIG_DIR = "reports/figures"


def load():
    return pd.read_csv("data/processed/customer_features.csv")


def build_pipeline(model):
    numeric = ["frequency", "monetary", "avg_order_value", "total_profit",
               "return_rate", "avg_satisfaction", "loyalty_score"]
    categorical = ["region", "acquisition_channel"]

    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("pre", pre), ("model", model)]), numeric, categorical


def main():
    cust = load()
    cust = cust.dropna(subset=["frequency", "monetary"])
    cust = cust[cust["frequency"] > 0]  # only customers who have purchased at least once

    target = "churned"
    feature_cols = ["frequency", "monetary", "avg_order_value", "total_profit",
                     "return_rate", "avg_satisfaction", "loyalty_score",
                     "region", "acquisition_channel"]

    X = cust[feature_cols]
    y = cust[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    results = {}
    for name, model in [
        ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight="balanced")),
    ]:
        pipe, numeric, categorical = build_pipeline(model)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        report = classification_report(y_test, preds, output_dict=True)
        results[name] = {"pipe": pipe, "auc": auc, "report": report}

        print(f"\n=== {name} ===")
        print(f"ROC-AUC: {auc:.3f}")
        print(classification_report(y_test, preds))

    # Feature importance from the Random Forest
    rf_pipe = results["Random Forest"]["pipe"]
    rf_model = rf_pipe.named_steps["model"]
    feature_names = (
        numeric + list(rf_pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(categorical))
    )
    importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False)
    print("\n=== Top 8 features driving churn prediction (Random Forest) ===")
    print(importances.head(8).to_string())

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=85)
    importances.head(8).sort_values().plot(kind="barh", ax=ax, color="#b91c1c")
    ax.set_title("Top Churn Drivers (Random Forest Feature Importance)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(f"{FIG_DIR}/07_churn_feature_importance.png")
    plt.close()

    # ROC curve comparison
    fig, ax = plt.subplots(figsize=(6, 5), dpi=85)
    for name, res in results.items():
        RocCurveDisplay.from_estimator(res["pipe"], X_test, y_test, ax=ax, name=f"{name} (AUC={res['auc']:.2f})")
    ax.set_title("ROC Curve: Churn Prediction Models", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/08_roc_curve.png")
    plt.close()

    print(f"\n[main] Best model: {'Random Forest' if results['Random Forest']['auc'] > results['Logistic Regression']['auc'] else 'Logistic Regression'}")


if __name__ == "__main__":
    main()
