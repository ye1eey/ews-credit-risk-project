"""
Produces a human-readable model evaluation report by combining the metrics
computed in train_model.py with business interpretation of the key default
risk indicators. Run after train_model.py.
"""

import json

INDICATOR_NARRATIVE = {
    "avg_payment_ratio": "Average share of the required installment actually paid over the "
    "12-month observation window. The single strongest signal — borrowers "
    "consistently paying less than what is due are on a trajectory to default "
    "well before they show up on a traditional delinquency report.",
    "early_avg_payment_ratio": "Payment ratio in the first 3 months of the observation window. "
    "Captures whether repayment stress is present from early on, "
    "independent of any later trend.",
    "dpd_delta_recent_vs_early": "Change in average days-past-due between the most recent 3 months "
    "and the first 3 months. A rising value is a leading (early-warning) "
    "signal of deteriorating repayment behaviour, ahead of an actual default.",
    "credit_score": "Bureau credit score at origination. Traditional but still highly "
    "predictive underwriting-time signal.",
    "recent_avg_dpd": "Average days-past-due in the most recent 3 months — captures current-state "
    "severity of delinquency.",
    "dti_ratio": "Debt-to-income ratio at origination. Structural affordability indicator.",
    "loan_to_income": "Loan amount relative to annual income. Higher leverage relative to income "
    "increases vulnerability to income shocks.",
    "recent_avg_payment_ratio": "Payment ratio in the most recent 3 months — current-state repayment "
    "capacity.",
    "std_payment_ratio": "Volatility of the payment ratio across the observation window. Erratic "
    "repayment behaviour (even with an acceptable average) signals financial "
    "instability.",
    "early_avg_dpd": "Average days-past-due in the first 3 months — baseline delinquency severity.",
}


def main():
    with open("outputs/reports/metrics.json") as f:
        metrics = json.load(f)

    lines = []
    lines.append("# Model Evaluation Report — Credit Risk EWS\n")
    lines.append("## Headline Performance\n")
    lines.append(f"- **Gradient Boosting ROC-AUC (test set): {metrics['gradient_boosting_roc_auc']:.2f}**")
    lines.append(f"- Logistic Regression baseline ROC-AUC: {metrics['logistic_regression_roc_auc']:.2f}")
    lines.append(f"- Test set size: {metrics['n_test']} loans ({metrics['n_train']} used for training)")
    lines.append(f"- Base default rate in test set: {metrics['base_default_rate_test']:.1%}\n")

    lines.append("## Operating Point (Recall-Prioritised)\n")
    lines.append(
        "Because a missed default (false negative) is far costlier to the business than an "
        "unnecessary manual review (false positive), the decision threshold was selected to "
        f"guarantee at least **{metrics['recall_target']:.0%} recall** on held-out data, then "
        "chosen to maximise precision subject to that constraint — rather than optimising for "
        "accuracy or F1 in isolation.\n"
    )
    lines.append(f"| Metric | Value |\n|---|---|")
    lines.append(f"| Operating threshold | {metrics['operating_threshold']:.3f} |")
    lines.append(f"| Recall (defaults caught) | {metrics['recall_at_threshold']:.1%} |")
    lines.append(f"| Precision | {metrics['precision_at_threshold']:.1%} |")
    lines.append(f"| F1 | {metrics['f1_at_threshold']:.3f} |")
    lines.append(f"| Accuracy | {metrics['accuracy_at_threshold']:.1%} |\n")

    lines.append("## Key Indicators of Default Risk\n")
    lines.append(
        "Feature importances from the Gradient Boosting model were used to identify the "
        "leading drivers of predicted default risk. Behavioural, trend-based features "
        "engineered from the raw monthly repayment panel dominate the ranking — confirming "
        "that early-warning signal comes primarily from *how repayment behaviour is changing*, "
        "not just static application-time attributes.\n"
    )
    lines.append("| Rank | Feature | Importance | Interpretation |")
    lines.append("|---|---|---|---|")
    for i, item in enumerate(metrics["top_10_predictors"], start=1):
        feat = item["feature"]
        narrative = INDICATOR_NARRATIVE.get(feat, "")
        lines.append(f"| {i} | `{feat}` | {item['importance']:.3f} | {narrative} |")

    lines.append("\n## Business Interpretation\n")
    lines.append(
        "- **Behavioural deterioration outweighs static underwriting attributes.** "
        "`avg_payment_ratio`, `early_avg_payment_ratio`, and `dpd_delta_recent_vs_early` "
        "together account for the large majority of model signal, ahead of credit score and DTI.\n"
        "- **The EWS adds value beyond origination-time scoring.** Because the top predictors "
        "are derived from post-origination repayment behaviour, the model can flag "
        "at-risk accounts that looked acceptable at underwriting but have since started "
        "to deteriorate — the core purpose of an early warning system.\n"
        "- **Recall-first threshold is a deliberate business trade-off.** At the chosen "
        f"threshold the model catches {metrics['recall_at_threshold']:.0%} of true defaults "
        f"at {metrics['precision_at_threshold']:.0%} precision, i.e. roughly "
        f"{(1/metrics['precision_at_threshold']):.1f} accounts are flagged for manual review "
        "per true default caught — an acceptable cost given the relative size of a missed "
        "default versus a review.\n"
    )

    report = "\n".join(lines)
    with open("outputs/reports/model_evaluation_report.md", "w") as f:
        f.write(report)

    print(report)


if __name__ == "__main__":
    main()
