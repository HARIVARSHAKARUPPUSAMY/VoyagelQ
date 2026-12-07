"""
VoyageIQ – Explainable Passenger Survival Prediction Dashboard
==============================================================
Interactive Streamlit application that loads the pre-trained Joblib pipeline
(`models/voyageiq_model.joblib`) and provides real-time survival predictions,
decision-path explanations, and model evaluation metrics.

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "voyageiq_model.joblib"
METRICS_PATH = BASE_DIR / "outputs" / "metrics_summary.json"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="VoyageIQ — Passenger Survival Prediction",
    page_icon="🚢",
    layout="wide",
)


@st.cache_resource
def load_trained_pipeline() -> Any:
    """Load the serialized Joblib pipeline once without retraining."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{MODEL_PATH}'. "
            "Please run `python train_model.py` first to train and save the model."
        )
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict[str, Any] | None:
    """Load saved evaluation metrics generated during training."""
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_inputs(pclass: int, sex: str, age: float, fare: float) -> list[str]:
    """Validate passenger input values before inference."""
    errors: list[str] = []
    if pclass not in (1, 2, 3):
        errors.append("Passenger class must be 1, 2, or 3.")
    if sex not in ("female", "male"):
        errors.append("Gender must be either 'female' or 'male'.")
    if not (0.0 <= age <= 100.0):
        errors.append("Age must be between 0 and 100 years.")
    if not (0.0 <= fare <= 600.0):
        errors.append("Fare must be between £0.00 and £600.00.")
    return errors


def extract_decision_path(pipeline: Any, passenger_df: pd.DataFrame) -> list[str]:
    """Extract human-readable decision rules traversed for a single passenger."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(passenger_df)
    feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in preprocessor.get_feature_names_out()
    ]

    node_indicator = clf.decision_path(X_transformed)
    leaf_id = clf.apply(X_transformed)[0]
    tree = clf.tree_

    node_indices = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]

    steps: list[str] = []
    for node_id in node_indices:
        if leaf_id == node_id:
            counts = tree.value[node_id][0]
            total = int(counts.sum())
            surv_rate = (counts[1] / total) * 100 if total > 0 else 0.0
            steps.append(
                f"Leaf Node #{node_id}: {int(counts[1])}/{total} training passengers "
                f"survived ({surv_rate:.1f}%)"
            )
            continue

        feat_idx = tree.feature[node_id]
        feat_name = feature_names[feat_idx]
        threshold = tree.threshold[node_id]
        val = float(X_transformed[0, feat_idx])
        direction = "<=" if val <= threshold else ">"
        steps.append(
            f"Node #{node_id}: `{feat_name}` = {val:.2f} {direction} {threshold:.2f}"
        )

    return steps


def main() -> None:
    # 1. Project Title and Introduction
    st.title("VoyageIQ — Explainable Passenger Survival Prediction")
    st.markdown(
        "Supervised machine learning system trained on the Seaborn Titanic dataset "
        "using a leak-free **Scikit-Learn Pipeline** and an interpretable "
        "**Decision Tree Classifier (`max_depth=4`)**."
    )
    st.divider()

    try:
        pipeline = load_trained_pipeline()
    except Exception as exc:
        st.error(f"Model loading error: {exc}")
        st.info("Run `python train_model.py` in the project directory to generate `models/voyageiq_model.joblib`.")
        st.stop()

    metrics = load_metrics()

    left_col, right_col = st.columns([1, 1.35], gap="large")

    # 2–7. Passenger Input Form
    with left_col:
        st.subheader("Passenger Profile")
        with st.form("passenger_prediction_form"):
            pclass_label = st.selectbox(
                "Passenger Class",
                options=["1st Class (Upper)", "2nd Class (Middle)", "3rd Class (Lower)"],
                index=0,
            )
            pclass = int(pclass_label[0])

            sex_label = st.radio(
                "Gender",
                options=["Female", "Male"],
                horizontal=True,
            )
            sex = sex_label.lower()

            age = st.slider(
                "Age (Years)",
                min_value=0.5,
                max_value=80.0,
                value=29.0,
                step=0.5,
            )

            fare = st.number_input(
                "Ticket Fare (£)",
                min_value=0.0,
                max_value=550.0,
                value=32.20,
                step=1.0,
                format="%.2f",
            )

            submitted = st.form_submit_button(
                "Predict Survival",
                type="primary",
                use_container_width=True,
            )

    # 8–9. Prediction Output & Explainability
    with right_col:
        st.subheader("Prediction Result")
        if submitted:
            validation_errors = validate_inputs(pclass, sex, age, fare)
            if validation_errors:
                for err in validation_errors:
                    st.error(err)
            else:
                input_df = pd.DataFrame(
                    [{"pclass": pclass, "sex": sex, "age": age, "fare": fare}]
                )
                pred_class = int(pipeline.predict(input_df)[0])
                pred_probs = pipeline.predict_proba(input_df)[0]
                survival_prob = float(pred_probs[1])
                non_survival_prob = float(pred_probs[0])

                if pred_class == 1:
                    st.success(
                        f"**Predicted Outcome: SURVIVED** "
                        f"(Estimated survival probability: **{survival_prob * 100:.1f}%**)"
                    )
                else:
                    st.error(
                        f"**Predicted Outcome: DID NOT SURVIVE** "
                        f"(Estimated survival probability: **{survival_prob * 100:.1f}%**)"
                    )

                m1, m2 = st.columns(2)
                m1.metric("Survival Probability", f"{survival_prob * 100:.1f}%")
                m2.metric("Non-Survival Probability", f"{non_survival_prob * 100:.1f}%")
                st.progress(survival_prob)

                with st.expander("Explainable Decision Path", expanded=True):
                    for idx, step in enumerate(
                        extract_decision_path(pipeline, input_df), start=1
                    ):
                        st.markdown(f"{idx}. {step}")
        else:
            st.info(
                "Configure passenger class, gender, age, and fare on the left, "
                "then click **Predict Survival** to view the survival probability "
                "and decision path."
            )

    st.divider()

    # 10. Model Information & Evaluation Metrics
    st.subheader("Model Information & Evaluation Metrics")
    if metrics:
        model_info = metrics["model"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Test Accuracy", f"{model_info['test_accuracy_pct']:.2f}%")
        k2.metric(
            "Majority Baseline",
            f"{metrics['majority_baseline_accuracy_pct']:.2f}%",
        )
        k3.metric("Precision (Survived)", f"{model_info['precision_survived']:.3f}")
        k4.metric("Recall (Survived)", f"{model_info['recall_survived']:.3f}")
        k5.metric("Probability MSE", f"{model_info['probability_mse']:.4f}")

        st.caption(
            "Note: Accuracy alone does not establish model quality due to class imbalance "
            "(61.6% non-survived vs. 38.4% survived). Precision, recall, F1-score, and "
            "probability MSE provide a fuller evaluation."
        )

        tab_charts, tab_report, tab_limits = st.tabs(
            ["Evaluation Charts", "Classification Report", "Model Limitations"]
        )

        with tab_charts:
            c1, c2 = st.columns(2)
            cm_img = OUTPUT_DIR / "confusion_matrix.png"
            depth_img = OUTPUT_DIR / "depth_tuning_overfitting.png"
            fi_img = OUTPUT_DIR / "feature_importance.png"
            eda_img = OUTPUT_DIR / "eda_survival_overview.png"

            if cm_img.exists():
                c1.image(str(cm_img), caption="Test Set Confusion Matrix", use_container_width=True)
            if depth_img.exists():
                c2.image(str(depth_img), caption="Depth 1–12 Train vs. Test Accuracy", use_container_width=True)
            if fi_img.exists():
                c1.image(str(fi_img), caption="Gini Feature Importance", use_container_width=True)
            if eda_img.exists():
                c2.image(str(eda_img), caption="Exploratory Data Analysis", use_container_width=True)

        with tab_report:
            report_df = pd.DataFrame(model_info["classification_report"]).transpose()
            st.dataframe(report_df.style.format("{:.4f}", subset=["precision", "recall", "f1-score"]))

        with tab_limits:
            st.markdown(
                """
                - **Historical Context Bias**: Predictions reflect 1912 evacuation rules (*women and children first*, cabin class access) and do not generalize to modern maritime incidents.
                - **Small Sample Size**: Only 891 records (179 in the 20% test split), so small threshold changes can shift individual predictions.
                - **Missing Age Values**: 177 passengers lacked recorded ages and were imputed with the training median (`29.0` years), compressing variance for unknown-age records.
                - **Axis-Aligned Tree Boundaries**: `DecisionTreeClassifier` creates step-function probability estimates rather than smooth continuous curves.
                """
            )
    else:
        st.warning("Evaluation metrics file (`outputs/metrics_summary.json`) not found.")


if __name__ == "__main__":
    main()
