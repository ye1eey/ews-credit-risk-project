# Business Requirements Document (BRD)
## Predictive Early Warning Signal (EWS) System for Credit Risk

| | |
|---|---|
| **Document Owner** | Business Analyst / Project Lead |
| **Status** | Approved for Design |
| **Version** | 1.0 |
| **Date** | June 2026 |
| **Related Document** | [Functional Requirements Specification (FRS)](./FRS.md) |

---

## 1. Executive Summary

Retail credit portfolios are currently monitored primarily through lagging indicators —
delinquency buckets (30/60/90 DPD) and default status — which by definition only surface
risk after a borrower has already missed payments. This project defines the business
case and requirements for an **Early Warning Signal (EWS) system**: a predictive model
that scores every active loan on the probability of default before it occurs, using
behavioural repayment patterns and underwriting attributes, so that Collections and Risk
teams can intervene proactively rather than reactively.

This document (BRD) captures the business problem, objectives, and requirements from a
stakeholder perspective. It is the upstream input to the [Functional Requirements
Specification (FRS)](./FRS.md), which translates these requirements into system and data
specifications.

## 2. Business Context & Problem Statement

- The current monitoring framework identifies risk only once a loan is already
  delinquent, leaving a narrow window for Collections to act and limiting recovery
  options to hardship or restructuring rather than earlier, lower-cost interventions.
- Risk managers lack a systematic, quantified view of *which* performing loans are most
  likely to deteriorate, and rely on manual, judgment-based portfolio reviews.
- There is no consolidated view that combines application-time underwriting data with
  post-origination repayment behaviour to detect deterioration trends.
- Missed defaults (false negatives) carry a materially higher cost — write-offs, recovery
  costs, capital provisioning — than the cost of an unnecessary manual review (false
  positive) triggered by an incorrect flag. Any solution must reflect this asymmetry.

## 3. Business Objectives

| ID | Objective |
|---|---|
| BO-01 | Predict loan-level probability of default ahead of delinquency, using data already collected by the business. |
| BO-02 | Prioritise **recall** (minimising missed defaults) over overall accuracy, reflecting the asymmetric cost of a missed default versus a false alarm. |
| BO-03 | Surface the key indicators driving default risk in a way that is interpretable to Risk and Collections stakeholders, not just a black-box score. |
| BO-04 | Establish a repeatable, documented requirements trail (BRD → FRS) so the model can be reviewed, validated, and extended by future analysts or model risk/governance functions. |

## 4. Success Metrics

| Metric | Target | Rationale |
|---|---|---|
| ROC-AUC (test/holdout set) | ≥ 0.85 | Industry-acceptable discriminatory power for a behavioural credit risk score. |
| Recall at operating threshold | ≥ 80% | Business tolerance for missed defaults is low; threshold is explicitly tuned for recall over precision. |
| Explainability | Top drivers of risk documented and traceable to raw data fields | Required for adoption by Risk stakeholders and for any future model governance review. |

## 5. Stakeholders

| Stakeholder | Interest |
|---|---|
| Head of Credit Risk | Portfolio-level default rate, capital provisioning accuracy |
| Collections Team | Actionable, ranked list of at-risk accounts to prioritise outreach |
| Model Risk / Governance (future state) | Documentation trail, explainability, validation evidence |
| Data/Analytics team | Feasibility of data sourcing, feature availability, pipeline maintainability |

## 6. Scope

**In scope**
- Development of a loan-level default prediction model using existing underwriting data
  (application/bureau attributes at origination) and post-origination repayment
  behaviour (monthly payment history).
- Feature engineering to convert raw repayment history into behavioural indicators
  (trend, volatility, deterioration signals).
- Model evaluation with a business-appropriate metric framework (ROC-AUC, recall-prioritised
  threshold selection).
- Identification and documentation of the key indicators of default risk for business
  interpretation.
- Full requirements documentation chain (BRD → FRS) to support governance and future
  handover.

**Out of scope**
- Real-time/streaming scoring infrastructure (batch scoring is assumed for v1).
- Automated collections treatment / decisioning workflows (the EWS produces a
  risk flag and ranked list; treatment strategy is a separate downstream process).
- Integration with production core banking or loan management systems.
- Regulatory model validation / independent model risk sign-off (noted as a future-state
  dependency, not delivered as part of this project).

## 7. Business Requirements

| ID | Requirement | Priority |
|---|---|---|
| BR-01 | The system shall estimate a probability of default for each loan in the portfolio, based on available underwriting and repayment data. | Must |
| BR-02 | The system shall be evaluated primarily on its ability to correctly identify loans that go on to default (recall), even at the cost of additional false positives. | Must |
| BR-03 | The system shall use behavioural repayment data (not only static application data) so that it can detect deterioration in loans that were acceptable at origination. | Must |
| BR-04 | The system shall produce a ranked/interpretable list of the key factors driving predicted default risk, to support business trust and adoption. | Must |
| BR-05 | The system shall document a clear operating threshold and the business rationale for it (recall target vs. resulting review workload). | Must |
| BR-06 | The underlying data processing and feature engineering logic shall be reproducible and documented, to support future retraining or handover. | Should |
| BR-07 | The solution shall be structured so it could plausibly be extended to a production batch-scoring pipeline in a future phase. | Could |

## 8. Assumptions

- Loan-level monthly repayment history (payment amount vs. due, days past due) is
  available for at least a 12-month observation window per loan.
- "Default" is defined as failure to cure within the outcome window following the
  observation window (see FRS §4 for the precise definition used in this build).
- A synthetic dataset with realistic statistical properties is used for this personal/
  portfolio project in place of a live institutional dataset, given no production data
  access; the requirements and pipeline are designed to generalise to a real dataset with
  the same schema.

## 9. Constraints

- No real production data or systems access; solution built and validated on a
  synthetic dataset engineered to reflect realistic credit risk relationships.
- Single-analyst project delivered outside a formal engineering environment — the
  documentation chain (BRD/FRS) substitutes for a broader review process.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Optimising purely for accuracy could hide poor recall on the minority (default) class. | Explicit recall-prioritised threshold selection (BR-02, BR-05) and reporting of precision/recall trade-off, not just accuracy. |
| Behavioural features could leak future information into the observation window. | Feature engineering strictly uses only the pre-outcome observation window (see FRS §5). |
| Business stakeholders distrust an unexplained model score. | Feature importance and business narrative delivered alongside the score (BR-04). |

## 11. Glossary

| Term | Definition |
|---|---|
| EWS | Early Warning Signal — a system that flags likely future credit deterioration before it is visible through standard delinquency reporting. |
| ROC-AUC | Area under the Receiver Operating Characteristic curve; measures a model's ability to rank defaulters above non-defaulters across all thresholds. |
| Recall | Of all loans that actually defaulted, the share the model correctly flagged. |
| DPD | Days Past Due. |
| DTI | Debt-to-Income ratio. |
