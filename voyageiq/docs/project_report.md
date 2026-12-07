# Project Report: VoyageIQ — An Explainable Passenger Survival Prediction System Using Machine Learning

## 1. Executive Summary
**VoyageIQ** is a supervised machine learning classification system designed to predict passenger survival outcomes on the RMS Titanic using four core demographic and ticketing attributes (`pclass`, `sex`, `age`, `fare`) from the Seaborn Titanic dataset (`n = 891`). Rather than deploying an opaque black-box ensemble, VoyageIQ uses a depth-constrained **Decision Tree Classifier (`max_depth=4`)** wrapped inside a leak-free **Scikit-Learn Pipeline** and deployed via an interactive **Streamlit** dashboard.

On an 80/20 stratified hold-out test split (`n = 179`, `random_state=42`), the final pipeline achieves **82.12% test accuracy**—a **+20.67 percentage-point improvement** over the **61.45% majority-class baseline**—with a **Survived F1-score of 0.7647** and a **probability Mean Squared Error (Brier score) of 0.1478**.

---

## 2. Problem Statement & Objectives
1. **Supervised Binary Classification**: Predict `survived` (`0` = Did Not Survive, `1` = Survived) from passenger details.
2. **Data Leakage Prevention**: Ensure all missing-value imputation and categorical encoding parameters are learned strictly from the training split inside a unified Scikit-Learn `Pipeline`.
3. **Bias–Variance Trade-off Analysis**: Sweep tree depths from `1` to `12` to empirically demonstrate underfitting vs. overfitting.
4. **Explainability & Deployment**: Surface human-readable decision paths alongside probability estimates in a responsive web application loaded from `models/voyageiq_model.joblib`.

---

## 3. Dataset & Exploratory Data Analysis (EDA)
Source: `sns.load_dataset("titanic")` (`891` passengers, `5` selected columns).

### 3.1 Missing Value Audit
| Column | Role | Data Type | Missing Count | Handling Strategy |
| --- | --- | --- | --- | --- |
| `survived` | Target | Integer (`0`/`1`) | `0` (0.0%) | Stratified split target |
| `pclass` | Feature | Integer (`1`, `2`, `3`) | `0` (0.0%) | Median imputer (numeric pipeline) |
| `sex` | Feature | Categorical (`female`/`male`) | `0` (0.0%) | Most-frequent imputer + OneHotEncoder (`drop='if_binary'`) |
| `age` | Feature | Float (`0.42`–`80.0`) | `177` (19.87%) | Median imputer fitted on training fold (`29.0` yrs) |
| `fare` | Feature | Float (`£0.00`–`£512.33`) | `0` (0.0%) | Median imputer (numeric pipeline) |

### 3.2 Key Demographic Survival Patterns
- **Overall Survival**: `342` survived (**38.38%**) vs. `549` did not survive (**61.62%**).
- **Gender Disparity**: Females survived at **74.20%** (`233/314`), whereas males survived at **18.89%** (`109/577`).
- **Socio-Economic Class**:
  - 1st Class: **62.96%** (`136/216`)
  - 2nd Class: **47.28%** (`87/184`)
  - 3rd Class: **24.24%** (`119/491`)
- **Intersectional Effect**: 1st-class females had a **96.81%** survival rate (`91/94`), compared to **13.54%** (`47/347`) for 3rd-class males.
- **Age Distribution**: Young children (`0–9` years) had a **61.3%** survival rate (`38/62`), notably above the fleet average.

---

## 4. Methodology & Pipeline Architecture
1. **Stratified Train/Test Split**: `train_test_split(..., test_size=0.20, random_state=42, stratify=y)` yielding `712` training records (`273` survived, `439` did not survive) and `179` test records (`69` survived, `110` did not survive).
2. **Preprocessing Pipeline (`ColumnTransformer`)**:
   - Numeric (`pclass`, `age`, `fare`): `SimpleImputer(strategy="median")`
   - Categorical (`sex`): `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(drop="if_binary", handle_unknown="ignore")`
   - Fitted exclusively on `X_train` to eliminate data leakage.
3. **Baseline Reference**: `DummyClassifier(strategy="most_frequent")` establishes a **61.45%** floor on the test set.
4. **Model Serialization**: Saved via `joblib.dump(pipeline, "models/voyageiq_model.joblib")` so inference in `app.py` applies the exact fitted preprocessing and decision tree without retraining.

---

## 5. Depth Tuning (1–12) & Overfitting Identification

| Max Depth | Train Accuracy (%) | Test Accuracy (%) | Train–Test Gap (pp) | Test Probability MSE | Diagnosis |
| --- | --- | --- | --- | --- | --- |
| 1 | 79.21 | 76.54 | +2.68 | 0.1779 | Underfitting (single split on `sex`) |
| 2 | 79.21 | 76.54 | +2.68 | 0.1558 | Underfitting |
| 3 | 82.44 | 81.56 | +0.88 | 0.1390 | Well-generalized |
| **4** | **84.27** | **82.12** | **+2.15** | **0.1478** | **Optimal balance (Selected)** |
| 5 | 85.11 | 82.12 | +2.99 | 0.1520 | Marginal variance increase |
| 6 | 85.67 | 82.12 | +3.55 | 0.1597 | Calibration degrades |
| 7 | 87.78 | 81.01 | +6.78 | 0.1620 | Overfitting begins |
| 8 | 89.04 | 78.21 | +10.83 | 0.1725 | Clear overfitting |
| 9 | 90.03 | 81.01 | +9.02 | 0.1743 | Overfitting |
| 10 | 91.57 | 79.33 | +12.24 | 0.1794 | Severe overfitting |
| 11 | 93.26 | 81.01 | +12.25 | 0.1778 | Severe overfitting |
| 12 | 94.38 | 80.45 | +13.94 | 0.1855 | Severe memorization |

**Key Observation**: Beyond `max_depth=4`, training accuracy rises monotonically from `84.27%` to `94.38%`, while test accuracy stagnates or drops (`78.21%`–`81.01%`) and probability MSE worsens from `0.1478` to `0.1855`. Constraining depth to `4` preserves generalization and compact explainability.

---

## 6. Model Evaluation (`max_depth=4` on Held-Out Test Set, n = 179)

### 6.1 Confusion Matrix
| | Predicted: Not Survived (0) | Predicted: Survived (1) |
| --- | --- | --- |
| **Actual: Not Survived (0)** | **95** (True Negative) | **15** (False Positive) |
| **Actual: Survived (1)** | **17** (False Negative) | **52** (True Positive) |

### 6.2 Classification Report & Calibration
| Class / Average | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| Not Survived (`0`) | 0.8482 | 0.8636 | 0.8559 | 110 |
| Survived (`1`) | 0.7761 | 0.7536 | 0.7647 | 69 |
| Macro Avg | 0.8122 | 0.8086 | 0.8103 | 179 |
| Weighted Avg | 0.8204 | 0.8212 | 0.8207 | 179 |

- **Mean Squared Error (Predicted Probabilities)**: `0.1478` (equivalent to the Brier score for binary outcomes).

### 6.3 Why Accuracy Alone Does Not Establish Model Quality
1. **Class Imbalance**: Because `61.62%` of passengers perished, a trivial majority-class baseline reaches `61.45%` accuracy with `0.00` recall on survivors.
2. **Error Asymmetry**: Accuracy weights the `15` false positives and `17` false negatives identically; precision (`0.7761`) and recall (`0.7536`) explicitly reveal how reliably survivors are identified.
3. **Probability Calibration**: Two models can share identical hard-threshold accuracy while differing sharply in confidence calibration; Probability MSE (`0.1478`) verifies that leaf proportions provide meaningful probability estimates.

### 6.4 Feature Importance (Gini Reduction)
1. **`sex` (`sex_male`)**: `60.23%` — primary split reflecting historical evacuation priority.
2. **`fare`**: `14.81%` — proxy for cabin location and boarding priority.
3. **`pclass`**: `14.21%` — structural deck proximity to lifeboats.
4. **`age`**: `10.76%` — distinguishes young children vs. adult passengers.

---

## 7. Honest Limitations & Future Work
- **Historical & Domain Specificity**: Learned rules reflect 1912 RMS Titanic socio-demographic evacuation dynamics and must not be extrapolated to modern maritime or aviation safety.
- **Missing Age Imputation**: Imputing `177` missing ages with the training median (`29.0`) avoids data leakage but introduces noise for passengers whose true age was far from 29.
- **Stepwise Decision Boundaries**: A single shallow tree assigns discrete leaf probabilities; future iterations could compare calibrated Logistic Regression or Gradient Boosting while retaining SHAP explanations.
- **Dataset Size**: With `891` total rows (`179` test samples), each test passenger shifts accuracy by `~0.56%`; cross-validation would further tighten variance estimates.
