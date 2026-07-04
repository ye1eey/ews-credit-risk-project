# Functional Requirements Specification (FRS)
## Predictive Early Warning Signal (EWS) System for Credit Risk

| | |
|---|---|
| **Document Owner** | Business Analyst / Project Lead |
| **Status** | Approved for Build |
| **Version** | 1.0 |
| **Date** | June 2026 |
| **Related Document** | [Business Requirements Document (BRD)](./BRD.md) |

---

## 1. Purpose

This FRS translates the business requirements in the [BRD](./BRD.md) into concrete
functional, data, and model specifications sufficient to build, evaluate, and hand over
the EWS credit risk model. Each functional requirement (FR) below traces back to one or
more business requirements (BR).

## 2. System Overview

The EWS is a **batch scoring pipeline** with four stages:

```
Raw Data Sources                Feature Engineering            Model                    Outputs
─────────────────               ────────────────────           ─────                    ───────
loan_static_raw.csv     ──┐                                                       ┌──►  Loan-level default
 (application/bureau)     ├──►  feature_engineering.py  ──►  train_model.py  ─────┤     probability score
loan_monthly_panel_raw.csv┘      (clean, impute, encode,        (Logistic Reg.     │
 (12mo repayment history)         aggregate behavioural          baseline +        ├──►  Ranked feature
                                  trend/volatility features)     Gradient Boosting) │     importance /
                                                                                    │     key risk drivers
                                                                                    └──►  ROC-AUC, recall/
                                                                                          precision report
```

Implementation: Python (NumPy, Pandas for data processing; scikit-learn for modeling;
Matplotlib for reporting visuals).

## 3. Data Requirements

### 3.1 Source 1 — Loan Static Table (`data/loan_static_raw.csv`)

One row per loan, captured at origination.

| Field | Type | Description |
|---|---|---|
| loan_id | string | Unique loan identifier |
| origination_date | date | Loan start date |
| region | categorical | Geographic region |
| annual_income | float | Borrower annual income |
| employment_length_yrs | float | Years in current employment |
| credit_score | float | Bureau credit score |
| dti_ratio | float | Debt-to-income ratio (%) |
| credit_utilization | float | Revolving credit utilization (0-1) |
| num_delinquencies_2yr | int | Delinquencies in prior 2 years |
| num_credit_inquiries_6mo | int | Credit inquiries in prior 6 months |
| months_since_last_delinquency | float | Recency of last delinquency (sentinel value where none on record) |
| loan_amount | float | Original loan amount |
| loan_term_months | int | Loan term (36 or 60) |
| interest_rate | float | Annual interest rate |
| revolving_balance | float | Outstanding revolving balance |
| macro_unemployment_rate | float | Regional macro indicator at origination |
| default_flag | int (0/1) | Target: defaulted within the outcome window |

### 3.2 Source 2 — Monthly Repayment Panel (`data/loan_monthly_panel_raw.csv`)

One row per loan per observation month (12 months).

| Field | Type | Description |
|---|---|---|
| loan_id | string | Foreign key to static table |
| month_index | int (1-12) | Month of observation window |
| payment_ratio | float | Amount paid / amount due for the month |
| days_past_due | int | Days past due at month end |

### 3.3 Data Quality Handling

| Issue | Field(s) affected | Handling |
|---|---|---|
| Missing values | annual_income, employment_length_yrs | Median imputation |
| Sentinel/placeholder values | months_since_last_delinquency (value = 99 meaning "no history") | Replaced with capped constant (24) + explicit `has_delinquency_history` flag |
| Outliers / data entry errors | annual_income (implausible high values) | Capped at 99.5th percentile |
| Right-skewed distributions | annual_income, loan_amount, revolving_balance | Log-transformed (`log1p`) |
| Categorical encoding | region | One-hot encoded |

## 4. Target Definition

`default_flag = 1` if the loan defaults within the 6-month outcome window immediately
following the 12-month observation window; `0` otherwise. Only data from the observation
window (months 1-12) is used as model input — no data from the outcome window is used in
feature engineering, to avoid label leakage (mitigates the leakage risk noted in BRD §10).

## 5. Functional Requirements

| FR ID | Functional Requirement | Traces to |
|---|---|---|
| FR-01 | The pipeline shall ingest the static loan table and monthly repayment panel as separate sources and join them on `loan_id`. | BR-01, BR-03 |
| FR-02 | The pipeline shall clean the static table: impute missing values, cap outliers, and log-transform skewed monetary fields. | BR-06 |
| FR-03 | The pipeline shall engineer behavioural features from the repayment panel, including: average/min/volatility of payment ratio, average/max days-past-due, and a recent-vs-early trend delta (deterioration signal) for both payment ratio and days-past-due. | BR-03, BR-04 |
| FR-04 | The pipeline shall compute underwriting-derived ratios not present in raw data (e.g. loan-to-income, installment-to-income). | BR-01 |
| FR-05 | The system shall train a baseline interpretable model (Logistic Regression) and a primary non-linear model (Gradient Boosting) on an identical train/test split, stratified by target. | BR-01 |
| FR-06 | The system shall report ROC-AUC for both models on a held-out test set. | BR-01, BO-02(BRD) |
| FR-07 | The system shall select an operating decision threshold that guarantees a minimum recall (≥ 80%) on the held-out test set, choosing the highest-precision threshold among those meeting the recall floor. | BR-02, BR-05 |
| FR-08 | The system shall report precision, recall, F1, and accuracy at the selected operating threshold, alongside the recall target used to select it. | BR-05 |
| FR-09 | The system shall extract and rank feature importances from the primary model and map the top drivers to a plain-language business interpretation. | BR-04 |
| FR-10 | The system shall persist the trained model, scaler, evaluation metrics, and visualizations (ROC curve, confusion matrix, feature importance chart) to a designated outputs directory for reuse and audit. | BR-06 |
| FR-11 | All data generation, feature engineering, training, and evaluation logic shall be implemented as separate, independently runnable scripts/modules to support reproducibility and future retraining. | BR-06, BR-07 |

## 6. Non-Functional Requirements

| ID | Requirement |
|---|---|
| NFR-01 | **Reproducibility** — all randomised steps (data generation, train/test split, model fitting) shall use fixed random seeds. |
| NFR-02 | **Explainability** — the primary model shall support native feature importance extraction (tree-based) rather than requiring a fully opaque architecture. |
| NFR-03 | **Modularity** — data generation, feature engineering, training, and evaluation shall be decoupled so any stage can be re-run independently (e.g. re-engineering features without regenerating raw data). |
| NFR-04 | **Portability** — the pipeline shall run in a standard Python environment (NumPy, Pandas, scikit-learn, Matplotlib) without external services or infrastructure dependencies. |
| NFR-05 | **Documentation** — every functional requirement shall be traceable to a business requirement (see §7 traceability matrix), and all outputs shall be accompanied by a plain-language evaluation report. |

## 7. Traceability Matrix (BR → FR)

| BR (Business Requirement) | Implemented by |
|---|---|
| BR-01 — Estimate probability of default | FR-01, FR-05, FR-06 |
| BR-02 — Recall-prioritised evaluation | FR-07, FR-08 |
| BR-03 — Use behavioural repayment data | FR-01, FR-03 |
| BR-04 — Interpretable key risk indicators | FR-03, FR-09 |
| BR-05 — Documented threshold rationale | FR-07, FR-08 |
| BR-06 — Reproducible, documented pipeline | FR-02, FR-10, FR-11, NFR-01, NFR-05 |
| BR-07 — Extensible to production scoring | FR-11, NFR-03, NFR-04 |

## 8. Model Specification

| Aspect | Specification |
|---|---|
| Baseline model | Logistic Regression, `class_weight="balanced"`, standardised inputs |
| Primary model | Gradient Boosting Classifier (`n_estimators=300`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.9`) |
| Train/test split | 75% / 25%, stratified on target, fixed seed |
| Primary metric | ROC-AUC on held-out test set (target ≥ 0.85; achieved 0.88) |
| Operating threshold selection | Threshold with maximum precision among all thresholds achieving ≥ 80% recall on the test set |
| Explainability method | Native Gradient Boosting feature importances, ranked and mapped to business narrative |

## 9. Acceptance Criteria

- [x] ROC-AUC on held-out test set ≥ 0.85 (achieved: 0.88).
- [x] Operating threshold achieves ≥ 80% recall on held-out test set.
- [x] Top 10 feature importances documented with business interpretation.
- [x] Full pipeline (data generation → feature engineering → training → evaluation)
      runs end-to-end from independent, documented scripts.
- [x] BRD and FRS documented with full requirement traceability.

## 10. Future-State Considerations (Out of Scope for v1)

- Production batch scheduling and integration with a loan management system.
- Model monitoring for feature/label drift and scheduled retraining cadence.
- Formal model risk management (MRM) validation and challenger model process.
- Downstream collections treatment/decisioning workflow triggered by EWS flags.
