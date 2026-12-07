# VoyageIQ — PowerPoint Presentation Deck Content

This document provides complete slide-by-slide content, visual chart placement notes, and speaker notes for a 10-slide technical presentation of **VoyageIQ**.

---

## Slide 1: Title Slide
**Title:** VoyageIQ — An Explainable Passenger Survival Prediction System Using Machine Learning  
**Subtitle:** Supervised Classification, Overfitting Analysis & Interactive Deployment on the Titanic Manifest  
**Metadata:** Python 3.11 · Scikit-Learn · Pandas · Seaborn · Joblib · Streamlit  
**Speaker Notes:** Introduce VoyageIQ as an end-to-end, leak-free, and transparent machine learning system built to predict RMS Titanic survival outcomes and explain every prediction through explicit decision rules.

---

## Slide 2: Problem Statement & Project Objectives
**Headline:** Predicting Survival with Transparency Over Black-Box Complexity
- **Objective:** Build a supervised binary classifier (`survived`: `0` vs. `1`) using `pclass`, `sex`, `age`, and `fare`.
- **Engineering Goals:**
  - Eliminate data leakage using a unified `ColumnTransformer` + `Pipeline`.
  - Benchmark against a naive majority-class baseline (`61.45%`).
  - Sweep tree depths `1–12` to diagnose underfitting vs. overfitting.
  - Deploy a pre-trained Joblib model (`voyageiq_model.joblib`) in a responsive dashboard.
**Speaker Notes:** Emphasize why explainability matters—stakeholders need to understand *why* a prediction is made, not just receive an ungrounded binary label.

---

## Slide 3: Dataset & Missing Value Strategy
**Headline:** Seaborn Titanic Dataset (`n = 891`, 5 Selected Columns)
- **Source:** `sns.load_dataset("titanic")`
- **Features:** `pclass` (1/2/3), `sex` (female/male), `age` (0.42–80 yrs), `fare` (£0–£512.33)
- **Target Balance:** `342` Survived (`38.38%`) · `549` Did Not Survive (`61.62%`)
- **Missing Data Audit:** `age` has `177` missing values (`19.87%`); all other selected columns have `0` missing values.
- **Leak-Free Imputation:** Training-fold median (`29.0` yrs) learned strictly inside `X_train` (`n = 712`).
**Speaker Notes:** Highlight the danger of computing the median across all 891 rows before splitting—that leaks test-set distribution information into training.

---

## Slide 4: Exploratory Data Analysis (EDA)
**Headline:** Gender and Passenger Class Dominate Historical Survival Rates
- **Visual Placement:** `outputs/eda_survival_overview.png`
- **Key Findings:**
  - **Sex:** Female survival `74.20%` (`233/314`) vs. Male `18.89%` (`109/577`).
  - **Class:** 1st Class `62.96%` vs. 2nd Class `47.28%` vs. 3rd Class `24.24%`.
  - **Age:** Children (`0–9`) survived at `61.3%`, outpacing adults (`35.0%`–`43.7%`).
**Speaker Notes:** Point out the intersectional gap: 1st-class females had a 96.81% survival rate compared to 13.54% for 3rd-class males.

---

## Slide 5: Pipeline Architecture & Experimental Design
**Headline:** Leak-Free Scikit-Learn Pipeline & Stratified 80/20 Split
- **Split:** `80%` Train (`712` rows) / `20%` Test (`179` rows), `random_state=42`, `stratify=y`.
- **Preprocessing (`ColumnTransformer`):**
  - Numeric (`pclass`, `age`, `fare`): `SimpleImputer(strategy="median")`
  - Categorical (`sex`): `SimpleImputer` + `OneHotEncoder(drop="if_binary")`
- **Model:** `DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)`
- **Persistence:** `joblib.dump(pipeline, "models/voyageiq_model.joblib")`
**Speaker Notes:** Explain that wrapping preprocessing and the estimator into a single Pipeline guarantees identical transformations in training and production Streamlit inference.

---

## Slide 6: Depth Tuning (1–12) & Overfitting Detection
**Headline:** `max_depth=4` Balances Generalization and Interpretability
- **Visual Placement:** `outputs/depth_tuning_overfitting.png`
- **Empirical Findings:**
  - **Depths 1–2 (Underfitting):** Test accuracy `76.54%`; misses class/age nuances.
  - **Depth 4 (Optimal):** Train `84.27%`, Test **`82.12%`**, Gap `+2.15 pp`, Probability MSE `0.1478`.
  - **Depths 7–12 (Overfitting):** Train climbs to `94.38%`, while Test drops (`78.21%`–`81.01%`) and MSE worsens to `0.1855`.
**Speaker Notes:** Walk the audience through the diverging curves after depth 4—memorizing training noise hurts held-out probability calibration and test accuracy.

---

## Slide 7: Model Evaluation Beyond Accuracy
**Headline:** Confusion Matrix, Precision/Recall, F1 & Probability MSE
- **Visual Placement:** `outputs/confusion_matrix.png`
- **Test Metrics (`n = 179`):**
  - **Majority Baseline:** `61.45%` | **Model Test Accuracy:** `82.12%`
  - **Confusion Matrix:** `TN = 95`, `FP = 15`, `FN = 17`, `TP = 52`
  - **Survived Class:** Precision `0.7761` · Recall `0.7536` · F1 `0.7647`
  - **Probability MSE (Brier Score):** `0.1478`
- **Why Accuracy Alone Falls Short:** Class imbalance (`61.6%` non-survived) inflates naive baselines and hides false-negative vs. false-positive trade-offs.
**Speaker Notes:** Emphasize that accuracy is only one lens; the confusion matrix shows 52 of 69 survivors correctly identified alongside 17 missed survivors.

---

## Slide 8: Explainability & Feature Importance
**Headline:** Transparent Decision Rules Backed by Gini Importance
- **Visual Placement:** `outputs/feature_importance.png` & `outputs/decision_tree_structure.png`
- **Normalized Feature Importances (`max_depth=4`):**
  1. `sex_male` — `60.23%`
  2. `fare` — `14.81%`
  3. `pclass` — `14.21%`
  4. `age` — `10.76%`
**Speaker Notes:** Show how every passenger prediction in VoyageIQ traces an explicit path from root to leaf, displaying exact split thresholds and leaf survival proportions.

---

## Slide 9: Live Streamlit Application Walkthrough
**Headline:** Real-Time Inference Without Retraining on Startup
- **Workflow:**
  1. Loads `models/voyageiq_model.joblib` once via `@st.cache_resource`.
  2. Validates `pclass`, `sex`, `age`, and `fare` inputs.
  3. Displays **Predicted Outcome**, **Survival Probability Gauge**, **Decision Path**, and **Evaluation Metrics**.
- **Run Command:** `streamlit run app.py`
**Speaker Notes:** Demonstrate a high-survival profile (1st-class female, age 28, fare £80) vs. a low-survival profile (3rd-class male, age 32, fare £7.90).

---

## Slide 10: Model Limitations & Conclusion
**Headline:** Honest Constraints & Responsible ML Takeaways
- **Key Limitations:**
  - Historical 1912 bias (*women and children first*, class deck access).
  - `19.87%` missing ages imputed via single median (`29.0` yrs).
  - Step-function probabilities on a small sample (`n = 891`).
- **Conclusion:** VoyageIQ demonstrates disciplined ML engineering—leak-free pipelines, baseline comparison, overfitting control, honest metrics, and human-interpretable deployment.
**Speaker Notes:** Conclude with Q&A, reiterating that honest limitation reporting is a hallmark of production-grade data science.
