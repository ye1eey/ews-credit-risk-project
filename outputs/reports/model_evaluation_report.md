# Model Evaluation Report — Credit Risk EWS

## Headline Performance

- **Gradient Boosting ROC-AUC (test set): 0.88**
- Logistic Regression baseline ROC-AUC: 0.88
- Test set size: 5000 loans (15000 used for training)
- Base default rate in test set: 13.9%

## Operating Point (Recall-Prioritised)

Because a missed default (false negative) is far costlier to the business than an unnecessary manual review (false positive), the decision threshold was selected to guarantee at least **80% recall** on held-out data, then chosen to maximise precision subject to that constraint — rather than optimising for accuracy or F1 in isolation.

| Metric | Value |
|---|---|
| Operating threshold | 0.122 |
| Recall (defaults caught) | 80.1% |
| Precision | 37.3% |
| F1 | 0.509 |
| Accuracy | 78.5% |

## Key Indicators of Default Risk

Feature importances from the Gradient Boosting model were used to identify the leading drivers of predicted default risk. Behavioural, trend-based features engineered from the raw monthly repayment panel dominate the ranking — confirming that early-warning signal comes primarily from *how repayment behaviour is changing*, not just static application-time attributes.

| Rank | Feature | Importance | Interpretation |
|---|---|---|---|
| 1 | `avg_payment_ratio` | 0.585 | Average share of the required installment actually paid over the 12-month observation window. The single strongest signal — borrowers consistently paying less than what is due are on a trajectory to default well before they show up on a traditional delinquency report. |
| 2 | `early_avg_payment_ratio` | 0.099 | Payment ratio in the first 3 months of the observation window. Captures whether repayment stress is present from early on, independent of any later trend. |
| 3 | `dpd_delta_recent_vs_early` | 0.090 | Change in average days-past-due between the most recent 3 months and the first 3 months. A rising value is a leading (early-warning) signal of deteriorating repayment behaviour, ahead of an actual default. |
| 4 | `credit_score` | 0.028 | Bureau credit score at origination. Traditional but still highly predictive underwriting-time signal. |
| 5 | `recent_avg_dpd` | 0.020 | Average days-past-due in the most recent 3 months — captures current-state severity of delinquency. |
| 6 | `dti_ratio` | 0.018 | Debt-to-income ratio at origination. Structural affordability indicator. |
| 7 | `loan_to_income` | 0.015 | Loan amount relative to annual income. Higher leverage relative to income increases vulnerability to income shocks. |
| 8 | `recent_avg_payment_ratio` | 0.013 | Payment ratio in the most recent 3 months — current-state repayment capacity. |
| 9 | `std_payment_ratio` | 0.012 | Volatility of the payment ratio across the observation window. Erratic repayment behaviour (even with an acceptable average) signals financial instability. |
| 10 | `early_avg_dpd` | 0.011 | Average days-past-due in the first 3 months — baseline delinquency severity. |

## Business Interpretation

- **Behavioural deterioration outweighs static underwriting attributes.** `avg_payment_ratio`, `early_avg_payment_ratio`, and `dpd_delta_recent_vs_early` together account for the large majority of model signal, ahead of credit score and DTI.
- **The EWS adds value beyond origination-time scoring.** Because the top predictors are derived from post-origination repayment behaviour, the model can flag at-risk accounts that looked acceptable at underwriting but have since started to deteriorate — the core purpose of an early warning system.
- **Recall-first threshold is a deliberate business trade-off.** At the chosen threshold the model catches 80% of true defaults at 37% precision, i.e. roughly 2.7 accounts are flagged for manual review per true default caught — an acceptable cost given the relative size of a missed default versus a review.
