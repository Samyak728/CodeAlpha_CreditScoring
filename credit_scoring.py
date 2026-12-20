"""
CodeAlpha ML Internship - Task 1: Credit Scoring Model

Predicts an individual's creditworthiness (good / bad) from financial history.
Models: Logistic Regression, Decision Tree, Random Forest.
Metrics: Precision, Recall, F1-Score, ROC-AUC.

Usage
-----
  # Run on the built-in synthetic demo data (no download needed)
  python credit_scoring.py

  # Run on a real dataset (e.g. German Credit, Give Me Some Credit, Lending Club)
  python credit_scoring.py --csv path/to/data.csv --target default

The target column must be binary: 1 = bad credit / default, 0 = good credit.
All other columns are used as features (numeric and categorical are handled).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
OUT_DIR = "outputs"


def make_synthetic_credit_data(n=5000, seed=RANDOM_STATE):
    """Synthetic applicant data. NOT real people: for demonstration only."""
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 70, n)
    income = rng.lognormal(mean=10.8, sigma=0.5, size=n).round(0)          # annual income
    employment_years = np.clip(rng.normal((age - 21) * 0.5, 3), 0, None).round(1)
    total_debt = (income * rng.uniform(0.0, 1.5, n)).round(0)
    credit_limit = (income * rng.uniform(0.2, 1.0, n)).round(0)
    credit_utilization = np.clip(rng.beta(2, 3, n), 0, 1).round(3)
    num_credit_lines = rng.integers(1, 15, n)
    late_payments_12m = rng.poisson(0.8, n)
    past_defaults = rng.binomial(1, 0.07, n)
    home_ownership = rng.choice(["rent", "mortgage", "own"], n, p=[0.4, 0.4, 0.2])
    loan_purpose = rng.choice(["car", "education", "home", "business", "personal"], n)

    dti = total_debt / income  # debt-to-income
    logit = (-3.2 + 2.0 * dti + 1.8 * credit_utilization + 0.45 * late_payments_12m
             + 1.6 * past_defaults - 0.04 * employment_years - 0.000004 * income
             + 0.25 * (home_ownership == "rent") + rng.normal(0, 0.6, n))
    default = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame(dict(
        age=age, income=income, employment_years=employment_years,
        total_debt=total_debt, credit_limit=credit_limit,
        credit_utilization=credit_utilization, num_credit_lines=num_credit_lines,
        late_payments_12m=late_payments_12m, past_defaults=past_defaults,
        home_ownership=home_ownership, loan_purpose=loan_purpose, default=default))
    # inject some missing values so imputation is exercised
    for col in ["income", "employment_years"]:
        df.loc[rng.choice(n, int(n * 0.03), replace=False), col] = np.nan
    return df


def engineer_features(df):
    """Feature engineering from financial history (only if source columns exist)."""
    df = df.copy()
    if {"total_debt", "income"} <= set(df.columns):
        df["debt_to_income"] = df["total_debt"] / df["income"].replace(0, np.nan)
    if {"credit_limit", "income"} <= set(df.columns):
        df["limit_to_income"] = df["credit_limit"] / df["income"].replace(0, np.nan)
    if {"late_payments_12m", "num_credit_lines"} <= set(df.columns):
        df["late_per_line"] = df["late_payments_12m"] / df["num_credit_lines"].clip(lower=1)
    return df


def build_preprocessor(X):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("oh", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="Path to a real credit dataset (CSV)")
    ap.add_argument("--target", default="default", help="Binary target column (1 = bad credit)")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.csv:
        df = pd.read_csv(args.csv)
        source = args.csv
    else:
        df = make_synthetic_credit_data()
        source = "synthetic demo data"
        df.to_csv(os.path.join(OUT_DIR, "synthetic_credit_data.csv"), index=False)
    print(f"Data source: {source}  shape={df.shape}")
    print(f"Default rate: {df[args.target].mean():.3f}")

    df = engineer_features(df)
    y = df[args.target].astype(int)
    X = df.drop(columns=[args.target])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30,
                                                class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=RANDOM_STATE),
    }

    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted, probas = [], {}, {}
    for name, clf in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        fitted[name], probas[name] = pipe, proba
        rows.append(dict(Model=name,
                         Precision=precision_score(y_test, pred),
                         Recall=recall_score(y_test, pred),
                         F1=f1_score(y_test, pred),
                         ROC_AUC=roc_auc_score(y_test, proba),
                         CV_ROC_AUC=cv_auc))
        print(f"\n=== {name} ===")
        print(classification_report(y_test, pred, target_names=["good", "bad"]))

    results = pd.DataFrame(rows).set_index("Model").round(4)
    print("\nSummary (hold-out test set):")
    print(results)
    results.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"))

    # ROC curves
    plt.figure(figsize=(6, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC curves - credit scoring"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "roc_curves.png"), dpi=150); plt.close()

    # Confusion matrix of the best model
    best = results["ROC_AUC"].idxmax()
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test,
                                          display_labels=["good", "bad"], ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix - {best}")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "confusion_matrix_best.png"), dpi=150)
    plt.close()

    # Random-forest feature importance
    rf = fitted["Random Forest"]
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values()
    imp.tail(12).plot.barh(figsize=(7, 5), title="Random Forest - top feature importances")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()

    print(f"\nBest model by ROC-AUC: {best}. Plots and tables saved in ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
