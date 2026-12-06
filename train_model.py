"""Train and compare product-title category classifiers."""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

LABEL_ALIASES = {name.casefold(): name for name in ["Fridge Freezers", "Washing Machines", "Mobile Phones", "CPUs", "TVs", "Fridges", "Dishwashers", "Digital Cameras", "Microwaves", "Freezers"]}
LABEL_ALIASES.update({"fridge": "Fridges", "cpu": "CPUs", "mobile phone": "Mobile Phones"})
TARGET_COLUMN = "category"
TITLE_COLUMN = "title"

from features import TitleStats

def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Read the source data, standardize names/labels, and remove unusable rows."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"Product Title": TITLE_COLUMN, "Category Label": TARGET_COLUMN})
    required = {TITLE_COLUMN, TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV nedostaje kolone: {sorted(missing)}")
    df = df[[TITLE_COLUMN, TARGET_COLUMN]].copy()
    df[TITLE_COLUMN] = df[TITLE_COLUMN].fillna("").astype(str).str.strip()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype("string").str.strip()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].str.casefold().map(lambda x: LABEL_ALIASES.get(x, x) if pd.notna(x) else pd.NA)
    df = df.replace({TITLE_COLUMN: {"": np.nan}}).dropna(subset=[TITLE_COLUMN, TARGET_COLUMN])
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str)
    return df.reset_index(drop=True)


def make_pipeline(classifier) -> Pipeline:
    features = ColumnTransformer(
        transformers=[
            ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, strip_accents="unicode"), TITLE_COLUMN),
            ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200_000, sublinear_tf=True, strip_accents="unicode"), TITLE_COLUMN),
            ("title_stats", Pipeline([("extract", TitleStats()), ("scale", StandardScaler())]), TITLE_COLUMN),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def compare_models(X_train, X_test, y_train, y_test):
    candidates = {
        "Logistic Regression": LogisticRegression(C=4.0, max_iter=3000, solver="lbfgs", class_weight="balanced"),
        "Linear SVM": LinearSVC(C=1.5, class_weight="balanced", random_state=42, max_iter=10000),
    }
    results = {}
    for name, estimator in candidates.items():
        model = make_pipeline(estimator)
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        results[name] = {
            "model": model,
            "accuracy": float(accuracy_score(y_test, predicted)),
            "macro_f1": float(f1_score(y_test, predicted, average="macro")),
            "weighted_f1": float(f1_score(y_test, predicted, average="weighted")),
            "report": classification_report(y_test, predicted, output_dict=True, zero_division=0),
            "predicted": predicted,
        }
        print(f"{name}: accuracy={results[name]['accuracy']:.4f}, macro-F1={results[name]['macro_f1']:.4f}, weighted-F1={results[name]['weighted_f1']:.4f}")
    return results


def train(csv_path="products.csv", model_path="model/product_category_model.pkl", metrics_path="model/metrics.json", test_size=0.2, random_state=42):
    df = load_dataset(csv_path)
    X, y = df[[TITLE_COLUMN]], df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    results = compare_models(X_train, X_test, y_train, y_test)
    best_name = max(results, key=lambda name: (results[name]["macro_f1"], results[name]["accuracy"]))
    best_template = results[best_name]["model"].named_steps["classifier"]
    final_model = make_pipeline(best_template)
    final_model.fit(X, y)
    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    summary = {
        "selected_model": best_name,
        "selection_metric": "macro_f1",
        "dataset_rows_used": len(df),
        "excluded_rows": int(pd.read_csv(csv_path).shape[0] - len(df)),
        "classes": sorted(y.unique().tolist()),
        "test_size": test_size,
        "random_state": random_state,
        "comparison": {name: {k: v for k, v in info.items() if k in ("accuracy", "macro_f1", "weighted_f1", "report")} for name, info in results.items()},
    }
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Selected model: {best_name}; saved to {model_path}")
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="products.csv", help="Putanja do products.csv")
    parser.add_argument("--model", default="model/product_category_model.pkl", help="Putanja za sačuvani model")
    parser.add_argument("--metrics", default="model/metrics.json", help="Putanja za metrike")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    train(args.data, args.model, args.metrics, args.test_size)

