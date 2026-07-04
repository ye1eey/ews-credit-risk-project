"""
Feature engineering & data processing pipeline for the Credit Risk EWS model.

Takes the two raw sources produced by generate_data.py and turns them into a
single model-ready table:

  1. Cleans the static loan-level table (missing values, outlier capping,
     skew correction).
  2. Aggregates the raw monthly repayment panel into behavioural features
     that capture trend/deterioration, not just point-in-time snapshots --
     this is the core "early warning" signal (e.g. a borrower whose payment
     ratio is falling and DPD is rising over the last 3 months, even if not
     yet delinquent, is a leading indicator of default).
  3. Joins everything into data/processed_dataset.csv for modeling.
"""

import numpy as np
import pandas as pd


def clean_static_table(static: pd.DataFrame) -> pd.DataFrame:
    df = static.copy()

    # Fix an obvious data entry error: annual_income outliers > 99.5th pct
    # that are implausible (e.g. monthly income mistakenly entered as annual).
    income_cap = df["annual_income"].quantile(0.995)
    df["annual_income"] = df["annual_income"].clip(upper=income_cap)

    # Impute missing employment length / income with median (robust to skew).
    df["employment_length_yrs"] = df["employment_length_yrs"].fillna(
        df["employment_length_yrs"].median()
    )
    df["annual_income"] = df["annual_income"].fillna(df["annual_income"].median())

    # Sentinel 99 ("no delinquency on record") is not a real recency value --
    # replace with a large constant that preserves ordering without
    # distorting the distribution, and add an explicit flag.
    df["has_delinquency_history"] = (df["months_since_last_delinquency"] < 99).astype(int)
    df["months_since_last_delinquency"] = df["months_since_last_delinquency"].clip(upper=24)

    # Log-transform right-skewed monetary variables.
    for col in ["annual_income", "loan_amount", "revolving_balance"]:
        df[f"log_{col}"] = np.log1p(df[col])

    # Derived underwriting ratios.
    df["loan_to_income"] = df["loan_amount"] / df["annual_income"].replace(0, np.nan)
    df["installment_to_income"] = (
        df["loan_amount"] / df["loan_term_months"]
    ) / (df["annual_income"] / 12).replace(0, np.nan)
    df["loan_to_income"] = df["loan_to_income"].fillna(df["loan_to_income"].median())
    df["installment_to_income"] = df["installment_to_income"].fillna(
        df["installment_to_income"].median()
    )

    df = pd.get_dummies(df, columns=["region"], prefix="region", drop_first=True)

    return df


def engineer_panel_features(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates the 12-month raw repayment panel into loan-level behavioural
    features. This is where most of the true EWS signal lives: trajectory
    and volatility matter more than any single month's value.
    """
    panel = panel.sort_values(["loan_id", "month_index"])

    grp = panel.groupby("loan_id")

    feats = grp.agg(
        avg_payment_ratio=("payment_ratio", "mean"),
        min_payment_ratio=("payment_ratio", "min"),
        std_payment_ratio=("payment_ratio", "std"),
        avg_dpd=("days_past_due", "mean"),
        max_dpd=("days_past_due", "max"),
        num_months_delinquent=("days_past_due", lambda x: (x > 0).sum()),
    ).reset_index()

    # Recent vs. early window comparison -> deterioration/acceleration signal.
    recent = panel[panel["month_index"] > 9].groupby("loan_id").agg(
        recent_avg_payment_ratio=("payment_ratio", "mean"),
        recent_avg_dpd=("days_past_due", "mean"),
    )
    early = panel[panel["month_index"] <= 3].groupby("loan_id").agg(
        early_avg_payment_ratio=("payment_ratio", "mean"),
        early_avg_dpd=("days_past_due", "mean"),
    )
    trend = recent.join(early, how="outer")

    def slope(sub: pd.DataFrame) -> float:
        x = sub["month_index"].to_numpy()
        y = sub["payment_ratio"].to_numpy()
        if len(x) < 2 or np.std(x) == 0:
            return 0.0
        return float(np.polyfit(x, y, 1)[0])

    slopes = grp.apply(slope, include_groups=False).rename("payment_ratio_trend_slope")

    feats = feats.merge(trend, on="loan_id", how="left").merge(
        slopes, on="loan_id", how="left"
    )

    feats["dpd_delta_recent_vs_early"] = (
        feats["recent_avg_dpd"] - feats["early_avg_dpd"]
    ).fillna(0)
    feats["payment_ratio_delta_recent_vs_early"] = (
        feats["recent_avg_payment_ratio"] - feats["early_avg_payment_ratio"]
    ).fillna(0)
    feats["std_payment_ratio"] = feats["std_payment_ratio"].fillna(0)
    feats["payment_ratio_trend_slope"] = feats["payment_ratio_trend_slope"].fillna(0)

    return feats


def build_processed_dataset(
    static_path: str = "data/loan_static_raw.csv",
    panel_path: str = "data/loan_monthly_panel_raw.csv",
    out_path: str = "data/processed_dataset.csv",
) -> pd.DataFrame:
    static = pd.read_csv(static_path, parse_dates=["origination_date"])
    panel = pd.read_csv(panel_path)

    static_clean = clean_static_table(static)
    panel_feats = engineer_panel_features(panel)

    df = static_clean.merge(panel_feats, on="loan_id", how="left")

    # Drop raw/leaky or non-predictive identifier columns before modeling.
    drop_cols = ["origination_date"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    df.to_csv(out_path, index=False)
    print(f"Processed dataset written to {out_path}: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    build_processed_dataset()
