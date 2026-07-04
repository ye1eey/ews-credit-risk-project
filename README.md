# Predictive Modelling of an Early Warning Signal (EWS) System for Credit Risk

**Personal project — June 2026**

An end-to-end, requirements-driven build of a credit risk Early Warning System: a model
that predicts loan default probability *before* a borrower becomes delinquent, using
underwriting attributes and behavioural repayment data — with the decision threshold
explicitly tuned to prioritise recall (catching defaults) over raw accuracy.

## Highlights

- Authored a full **BRD → FRS documentation chain** ([`docs/BRD.md`](docs/BRD.md),
  [`docs/FRS.md`](docs/FRS.md)) defining the business case, requirements, data
  specification, model specification, and requirement traceability for an AI-driven EWS
  solution.
- Built a **Python (NumPy, Pandas, scikit-learn) pipeline** that predicts loan default
  probability, achieving **0.88 ROC-AUC** on held-out data, with the operating threshold
  tuned to guarantee **≥80% recall** — minimising missed defaults at an acceptable cost
  in manual review volume.
- **Engineered features from raw repayment data** — trend, volatility, and
  deterioration-vs-baseline signals derived from a 12-month monthly repayment panel —
  and applied data processing techniques (imputation, outlier capping, skew correction,
  encoding) to improve model performance beyond static underwriting attributes alone.
- **Analysed model outputs** to identify and explain the key indicators of default risk
  in business terms (see [`outputs/reports/model_evaluation_report.md`](outputs/reports/model_evaluation_report.md)).

## Repository Structure

```
docs/
  BRD.md                        Business Requirements Document
  FRS.md                        Functional Requirements Specification (traces to BRD)
src/
  generate_data.py              Synthetic raw data generator (static + monthly panel)
  feature_engineering.py        Data cleaning + behavioural feature engineering
  train_model.py                Model training, threshold selection, evaluation plots
  evaluate.py                   Business-facing evaluation report generator
notebooks/
  EWS_Credit_Risk_Modeling.ipynb  End-to-end narrative walkthrough with inline EDA/plots
data/
  loan_static_raw.csv           Generated: loan-level underwriting data
  loan_monthly_panel_raw.csv    Generated: 12-month repayment behaviour panel
  processed_dataset.csv         Generated: model-ready feature table
outputs/
  figures/                      ROC curve, confusion matrix, feature importance chart
  reports/                      metrics.json, model_evaluation_report.md, saved model
```

## Why Synthetic Data

This is a personal project built without access to a production lending dataset. Rather
than using a generic public dataset, `src/generate_data.py` simulates two realistic raw
sources — an underwriting table and a monthly repayment behaviour panel — with injected
missing values, outliers, and a latent risk process that mixes underwriting attributes
with *behavioural deterioration* over time. This mirrors the actual shape of data an EWS
system consumes in practice (not just a clean, pre-aggregated table), so the feature
engineering and modeling steps reflect a realistic build rather than a toy example.

## Approach

1. **Requirements** — Business problem, objectives, and requirements defined in the BRD;
   translated into data/functional/model specifications with full traceability in the FRS.
2. **Data generation** — Simulates loan-level underwriting data and a 12-month monthly
   repayment panel with realistic data quality issues (missing values, outliers, skew).
3. **Feature engineering** — Cleans the static table and aggregates the repayment panel
   into behavioural indicators: average/volatility of payment ratio, days-past-due
   severity, and recent-vs-early trend deltas that capture deterioration ahead of an
   actual default.
4. **Modeling** — Logistic Regression baseline + Gradient Boosting primary model,
   evaluated on a stratified held-out test set.
5. **Threshold selection** — Rather than optimising for accuracy/F1, the operating
   threshold is chosen to guarantee a minimum recall (defaults caught), then maximise
   precision subject to that floor — reflecting that a missed default is costlier to the
   business than an unnecessary manual review.
6. **Analysis** — Feature importances are extracted and mapped to a business narrative
   identifying the leading indicators of default risk.

## Results

| Metric | Value |
|---|---|
| ROC-AUC (Gradient Boosting, test set) | **0.88** |
| ROC-AUC (Logistic Regression baseline) | 0.88 |
| Recall at operating threshold | 80% |
| Precision at operating threshold | 37% |
| Base default rate (test set) | 13.9% |

**Top indicators of default risk:** average payment ratio over the observation window,
early-window payment ratio, and the recent-vs-early days-past-due trend delta —
confirming that *behavioural deterioration* in repayment patterns is a stronger EWS
signal than static underwriting attributes (credit score, DTI) alone. Full detail in
[`outputs/reports/model_evaluation_report.md`](outputs/reports/model_evaluation_report.md).

![ROC Curve](outputs/figures/roc_curve.png)

## Running It

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/generate_data.py          # generate raw synthetic data
python src/feature_engineering.py    # clean + engineer features
python src/train_model.py            # train, select threshold, save plots/metrics
python src/evaluate.py               # generate business-facing evaluation report
```

Or open [`notebooks/EWS_Credit_Risk_Modeling.ipynb`](notebooks/EWS_Credit_Risk_Modeling.ipynb)
for the full narrative walkthrough with inline exploratory analysis and visuals.
