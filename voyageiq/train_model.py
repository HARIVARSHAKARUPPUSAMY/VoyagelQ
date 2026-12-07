"""
VoyageIQ – Training, Evaluation, and Model Serialization Pipeline
=================================================================
Trains an explainable DecisionTreeClassifier pipeline on the Seaborn Titanic
dataset, runs depth-tuning (1–12) to detect overfitting, generates EDA and
evaluation plots, and saves the fitted sklearn Pipeline to
`models/voyageiq_model.joblib`.

Usage:
    python train_model.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COL = "survived"
FEATURE_COLS = ["pclass", "sex", "age", "fare"]
SELECTED_COLS = [TARGET_COL] + FEATURE_COLS

BASE_DIR = Path(__file__).resolve().parent
DATA_FALLBACK_PATH = BASE_DIR / "data" / "titanic.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODEL_DIR / "voyageiq_model.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics_summary.json"


def load_titanic_data() -> pd.DataFrame:
    """Load the Titanic dataset via Seaborn with a local CSV fallback."""
    try:
        df = sns.load_dataset("titanic")
    except Exception:
        if not DATA_FALLBACK_PATH.exists():
            raise RuntimeError(
                "Could not download Seaborn 'titanic' dataset and local fallback "
                f"{DATA_FALLBACK_PATH} was not found."
            )
        df = pd.read_csv(DATA_FALLBACK_PATH)

    missing_cols = [c for c in SELECTED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    df = df[SELECTED_COLS].copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    df["pclass"] = df["pclass"].astype(int)
    df["sex"] = df["sex"].astype(str).str.strip().str.lower()
    return df


def run_exploratory_analysis(df: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    """Compute EDA statistics and save clean visual summaries."""
    sns.set_theme(style="whitegrid", context="notebook")
    missing_counts = df.isnull().sum().to_dict()

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        "VoyageIQ — Titanic Exploratory Data Analysis (n = 891)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # 1. Overall survival count
    survival_counts = df[TARGET_COL].value_counts().sort_index()
    axes[0, 0].bar(
        ["Did Not Survive (0)", "Survived (1)"],
        [survival_counts.get(0, 0), survival_counts.get(1, 0)],
        color=["#dc2626", "#16a34a"],
        width=0.55,
    )
    axes[0, 0].set_title("Overall Survival Distribution")
    axes[0, 0].set_ylabel("Passenger Count")

    # 2. Survival rate by Passenger Class
    class_rates = df.groupby("pclass")[TARGET_COL].mean() * 100
    axes[0, 1].bar(
        ["1st Class", "2nd Class", "3rd Class"],
        class_rates.values,
        color=["#1e40af", "#3b82f6", "#93c5fd"],
        width=0.55,
    )
    axes[0, 1].set_title("Survival Rate by Passenger Class")
    axes[0, 1].set_ylabel("Survival Rate (%)")
    axes[0, 1].set_ylim(0, 100)

    # 3. Survival rate by Sex
    sex_rates = df.groupby("sex")[TARGET_COL].mean() * 100
    axes[1, 0].bar(
        ["Female", "Male"],
        [sex_rates.get("female", 0.0), sex_rates.get("male", 0.0)],
        color=["#0f766e", "#64748b"],
        width=0.5,
    )
    axes[1, 0].set_title("Survival Rate by Sex")
    axes[1, 0].set_ylabel("Survival Rate (%)")
    axes[1, 0].set_ylim(0, 100)

    # 4. Age distribution by survival status (non-null ages)
    sns.histplot(
        data=df.dropna(subset=["age"]),
        x="age",
        hue=TARGET_COL,
        bins=20,
        kde=True,
        palette={0: "#dc2626", 1: "#16a34a"},
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Age Distribution by Survival Outcome")
    axes[1, 1].set_xlabel("Age (Years)")
    axes[1, 1].set_ylabel("Passenger Count")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_dir / "eda_survival_overview.png", dpi=180)
    plt.close(fig)

    return {
        "total_passengers": int(len(df)),
        "survived_count": int(df[TARGET_COL].sum()),
        "non_survived_count": int((1 - df[TARGET_COL]).sum()),
        "overall_survival_rate_pct": round(float(df[TARGET_COL].mean() * 100), 2),
        "missing_values": {k: int(v) for k, v in missing_counts.items()},
    }


def build_pipeline(max_depth: int) -> Pipeline:
    """Create a leak-free preprocessing + DecisionTreeClassifier pipeline."""
    numeric_features = ["pclass", "age", "fare"]
    categorical_features = ["sex"]

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    classifier = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def run_depth_experiment(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> list[dict[str, float]]:
    """Compare training and testing accuracy across tree depths 1 to 12."""
    results: list[dict[str, float]] = []

    for depth in range(1, 13):
        pipe = build_pipeline(max_depth=depth)
        pipe.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, pipe.predict(X_train)) * 100
        test_acc = accuracy_score(y_test, pipe.predict(X_test)) * 100
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_mse = mean_squared_error(y_test, test_probs)

        results.append(
            {
                "depth": depth,
                "train_accuracy_pct": round(float(train_acc), 2),
                "test_accuracy_pct": round(float(test_acc), 2),
                "generalization_gap_pct": round(float(train_acc - test_acc), 2),
                "test_probability_mse": round(float(test_mse), 4),
            }
        )

    depths = [r["depth"] for r in results]
    train_scores = [r["train_accuracy_pct"] for r in results]
    test_scores = [r["test_accuracy_pct"] for r in results]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(depths, train_scores, marker="o", linewidth=2.2, label="Training Accuracy (%)")
    ax.plot(depths, test_scores, marker="s", linewidth=2.2, label="Testing Accuracy (%)")
    ax.axvline(x=4, color="#0f2942", linestyle="--", linewidth=1.4, label="Selected max_depth=4")
    ax.set_title("Decision Tree Depth Tuning (1–12): Detecting Overfitting", fontweight="bold")
    ax.set_xlabel("Maximum Tree Depth")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(depths)
    ax.set_ylim(70, 100)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "depth_tuning_overfitting.png", dpi=180)
    plt.close(fig)

    return results


def save_evaluation_plots(
    pipeline: Pipeline,
    y_test: pd.Series,
    y_pred: np.ndarray,
    output_dir: Path,
) -> list[dict[str, Any]]:
    """Save confusion matrix, feature importance, and decision tree plots."""
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted: Not Survived", "Predicted: Survived"],
        yticklabels=["Actual: Not Survived", "Actual: Survived"],
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Decision Tree, max_depth=4)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    # 2. Feature Importance
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf: DecisionTreeClassifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]

    importances = [
        {"feature": fname, "importance": round(float(imp), 4)}
        for fname, imp in sorted(
            zip(clean_names, clf.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(
        [item["feature"] for item in reversed(importances)],
        [item["importance"] * 100 for item in reversed(importances)],
        color="#1e40af",
        height=0.55,
    )
    ax.set_title("Feature Importance (Gini Impurity Reduction)", fontweight="bold")
    ax.set_xlabel("Relative Importance (%)")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=180)
    plt.close(fig)

    # 3. Decision Tree Diagram
    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(
        clf,
        feature_names=clean_names,
        class_names=["Not Survived", "Survived"],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("VoyageIQ Explainable Decision Tree (max_depth=4)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "decision_tree_structure.png", dpi=180)
    plt.close(fig)

    return importances


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    df = load_titanic_data()

    # 2. Exploratory data analysis
    eda_summary = run_exploratory_analysis(df, OUTPUT_DIR)

    # 3. Separate features & target, then split 80/20 with stratification
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 4. Majority-class baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    baseline_accuracy = accuracy_score(y_test, dummy.predict(X_test))

    # 5. Depth tuning (1–12) to identify overfitting
    depth_results = run_depth_experiment(X_train, X_test, y_train, y_test, OUTPUT_DIR)

    # 6. Train final DecisionTreeClassifier pipeline (max_depth=4)
    model_pipeline = build_pipeline(max_depth=4)
    model_pipeline.fit(X_train, y_train)

    # 7. Evaluate on held-out test set
    y_train_pred = model_pipeline.predict(X_train)
    y_test_pred = model_pipeline.predict(X_test)
    y_test_prob = model_pipeline.predict_proba(X_test)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_precision = precision_score(y_test, y_test_pred, zero_division=0)
    test_recall = recall_score(y_test, y_test_pred, zero_division=0)
    test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
    test_mse = mean_squared_error(y_test, y_test_prob)
    cm = confusion_matrix(y_test, y_test_pred).tolist()
    cls_report = classification_report(
        y_test,
        y_test_pred,
        target_names=["Not Survived", "Survived"],
        output_dict=True,
    )

    feature_importances = save_evaluation_plots(
        model_pipeline, y_test, y_test_pred, OUTPUT_DIR
    )

    # 8. Persist fitted pipeline using Joblib
    joblib.dump(model_pipeline, MODEL_PATH)

    metrics_payload = {
        "eda": eda_summary,
        "split": {
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "majority_baseline_accuracy_pct": round(float(baseline_accuracy * 100), 2),
        "model": {
            "algorithm": "DecisionTreeClassifier",
            "max_depth": 4,
            "random_state": RANDOM_STATE,
            "train_accuracy_pct": round(float(train_acc * 100), 2),
            "test_accuracy_pct": round(float(test_acc * 100), 2),
            "precision_survived": round(float(test_precision), 4),
            "recall_survived": round(float(test_recall), 4),
            "f1_survived": round(float(test_f1), 4),
            "probability_mse": round(float(test_mse), 4),
            "confusion_matrix": cm,
            "classification_report": cls_report,
            "feature_importances": feature_importances,
        },
        "depth_experiment": depth_results,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("=== VoyageIQ Training Complete ===")
    print(f"Majority-Class Baseline Accuracy : {baseline_accuracy * 100:.2f}%")
    print(f"Decision Tree (depth=4) Train Acc: {train_acc * 100:.2f}%")
    print(f"Decision Tree (depth=4) Test Acc : {test_acc * 100:.2f}%")
    print(f"Precision (Survived)             : {test_precision:.4f}")
    print(f"Recall (Survived)                : {test_recall:.4f}")
    print(f"F1-Score (Survived)              : {test_f1:.4f}")
    print(f"Probability MSE (Brier Score)    : {test_mse:.4f}")
    print(f"Saved pipeline to                : {MODEL_PATH}")
    print(f"Saved metrics & charts to        : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
