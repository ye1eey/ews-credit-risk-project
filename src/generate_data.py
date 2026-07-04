"""
Synthetic data generator for the Credit Risk Early Warning System (EWS) project.

Simulates two raw sources that a retail credit risk team would typically have:
  1. loan_static_raw.csv      - one row per loan at origination (application/bureau data)
  2. loan_monthly_panel_raw.csv - one row per loan per observation month (12 months of
                                   repayment behaviour prior to the outcome window)

The default outcome is generated from a latent risk score that mixes static
underwriting attributes with behavioural deterioration in the repayment panel,
plus noise. This is intentionally NOT a clean, model-ready table -- feature
engineering (see src/feature_engineering.py) is required to turn the raw panel
into usable predictors, mirroring a real EWS build.
"""

import numpy as np
import pandas as pd

RNG_SEED = 42
N_LOANS = 20000
N_MONTHS = 12


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate_static_table(rng: np.random.Generator, n: int) -> pd.DataFrame:
    annual_income = np.round(np.exp(rng.normal(10.9, 0.45, n)), 2)  # ~ $30k-$150k
    employment_length_yrs = np.round(np.clip(rng.exponential(4.5, n), 0, 35), 1)
    credit_score = np.clip(rng.normal(680, 65, n), 300, 850)

    dti_ratio = np.clip(rng.beta(2.2, 5.5, n) * 65, 1, 65)  # percent
    credit_utilization = np.clip(rng.beta(2.0, 3.0, n), 0, 1)
    num_delinquencies_2yr = rng.poisson(0.35 + (700 - credit_score).clip(0) / 200, n)
    num_credit_inquiries_6mo = rng.poisson(0.8, n)
    months_since_last_delinquency = np.where(
        num_delinquencies_2yr > 0,
        np.clip(rng.exponential(10, n), 0, 24),
        99,  # sentinel: no delinquency on record (raw/messy value, needs cleaning)
    )

    loan_amount = np.round(np.exp(rng.normal(9.4, 0.55, n)), 2)  # ~ $5k-$40k
    loan_term_months = rng.choice([36, 60], size=n, p=[0.65, 0.35])
    revolving_balance = np.round(credit_utilization * rng.uniform(5000, 30000, n), 2)

    base_rate = 0.045
    interest_rate = np.round(
        base_rate + (850 - credit_score) / 1000 + rng.normal(0, 0.01, n), 4
    )
    interest_rate = np.clip(interest_rate, 0.045, 0.28)

    macro_unemployment_rate = np.round(np.clip(rng.normal(4.2, 0.6, n), 3.0, 9.0), 2)

    region = rng.choice(["North", "South", "East", "West", "Central"], size=n)
    origination_date = pd.to_datetime("2024-01-01") + pd.to_timedelta(
        rng.integers(0, 540, n), unit="D"
    )

    loan_id = np.array([f"L{100000 + i}" for i in range(n)])

    df = pd.DataFrame(
        {
            "loan_id": loan_id,
            "origination_date": origination_date,
            "region": region,
            "annual_income": annual_income,
            "employment_length_yrs": employment_length_yrs,
            "credit_score": np.round(credit_score, 0),
            "dti_ratio": np.round(dti_ratio, 2),
            "credit_utilization": np.round(credit_utilization, 3),
            "num_delinquencies_2yr": num_delinquencies_2yr,
            "num_credit_inquiries_6mo": num_credit_inquiries_6mo,
            "months_since_last_delinquency": months_since_last_delinquency,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term_months,
            "interest_rate": interest_rate,
            "revolving_balance": revolving_balance,
            "macro_unemployment_rate": macro_unemployment_rate,
        }
    )

    # Inject realistic messiness: missing values + a few outliers to be handled
    # during feature engineering / data processing.
    missing_idx = rng.choice(n, size=int(n * 0.02), replace=False)
    df.loc[missing_idx, "employment_length_yrs"] = np.nan
    missing_idx2 = rng.choice(n, size=int(n * 0.015), replace=False)
    df.loc[missing_idx2, "annual_income"] = np.nan
    outlier_idx = rng.choice(n, size=int(n * 0.005), replace=False)
    df.loc[outlier_idx, "annual_income"] *= 12  # data entry errors (e.g. monthly vs annual)

    return df


def generate_monthly_panel(rng: np.random.Generator, static: pd.DataFrame, n_months: int) -> pd.DataFrame:
    """
    Simulates monthly repayment behaviour for each loan over the observation
    window. A latent 'stress trajectory' drives payment ratio and days-past-due,
    so that deteriorating trends (not just point-in-time snapshots) carry
    predictive signal for the EWS -- this is the behavioural data an EWS system
    is meant to exploit ahead of an actual default.
    """
    n = len(static)
    records = []

    # Latent per-loan stress level combining underwriting risk (drives the
    # eventual default) -- purposefully mixes several weak/noisy signals.
    risk_z = (
        -0.018 * (static["credit_score"].to_numpy() - 680)
        + 0.05 * static["dti_ratio"].to_numpy()
        + 1.8 * static["credit_utilization"].to_numpy()
        + 0.35 * static["num_delinquencies_2yr"].to_numpy()
        + 0.20 * static["num_credit_inquiries_6mo"].to_numpy()
        + 0.35 * static["macro_unemployment_rate"].to_numpy()
        - 0.00002 * static["annual_income"].fillna(static["annual_income"].median()).to_numpy()
        + rng.normal(0, 0.35, n)
    )

    # Whether the loan is on a deteriorating trajectory (rising DPD, falling
    # payment ratio) toward the end of the panel -- the actual EWS signal.
    stress_onset_month = rng.integers(4, n_months + 3, n)  # some never onset within window

    for i in range(n):
        base_ratio = np.clip(1.0 - _sigmoid(risk_z[i] - 3.0) * 0.5, 0.5, 1.05)
        for m in range(1, n_months + 1):
            onset_progress = max(0, m - stress_onset_month[i])
            stress = _sigmoid(risk_z[i] + 0.28 * onset_progress - 3.2)

            payment_ratio = np.clip(
                base_ratio - stress * rng.uniform(0.15, 0.9) + rng.normal(0, 0.05), 0, 1.15
            )
            dpd = 0
            if payment_ratio < 0.98:
                dpd = int(np.clip(rng.exponential(8 + 25 * stress), 0, 120))

            records.append((static["loan_id"].iat[i], m, round(float(payment_ratio), 3), dpd))

    panel = pd.DataFrame(records, columns=["loan_id", "month_index", "payment_ratio", "days_past_due"])
    return panel, risk_z, stress_onset_month


def generate_target(rng: np.random.Generator, static: pd.DataFrame, panel: pd.DataFrame, risk_z: np.ndarray) -> pd.Series:
    """
    Default in the 6-month outcome window following the 12-month observation
    panel. Driven by underwriting risk + realised behavioural deterioration
    (recent DPD trend), plus noise, so the panel-derived features materially
    add signal beyond the static application data alone.
    """
    last3 = panel[panel["month_index"] > 9].groupby("loan_id")["days_past_due"].mean()
    first3 = panel[panel["month_index"] <= 3].groupby("loan_id")["days_past_due"].mean()
    dpd_trend = (last3.reindex(static["loan_id"]).to_numpy() - first3.reindex(static["loan_id"]).to_numpy())
    dpd_trend = np.nan_to_num(dpd_trend, nan=0.0)

    logit = -6.0 + 1.3 * risk_z + 0.03 * dpd_trend + rng.normal(0, 0.2, len(static))
    p_default = _sigmoid(logit)
    default_flag = rng.binomial(1, p_default)
    return pd.Series(default_flag, index=static.index, name="default_flag")


def main():
    rng = np.random.default_rng(RNG_SEED)

    static = generate_static_table(rng, N_LOANS)
    panel, risk_z, _ = generate_monthly_panel(rng, static, N_MONTHS)
    target = generate_target(rng, static, panel, risk_z)

    static_out = static.copy()
    static_out["default_flag"] = target.to_numpy()

    static_out.to_csv("data/loan_static_raw.csv", index=False)
    panel.to_csv("data/loan_monthly_panel_raw.csv", index=False)

    print(f"Generated {len(static_out)} loans, {len(panel)} panel rows.")
    print(f"Base default rate: {static_out['default_flag'].mean():.3%}")


if __name__ == "__main__":
    main()
