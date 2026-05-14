"""
ChurnShield AI — Customer Lifetime Value Engine
Computes CLV per customer and aggregates Revenue-at-Risk.
"""

import numpy as np
import pandas as pd


AVG_MONTHLY_REVENUE_MULTIPLIER = 1.0   # can be tuned per business
DISCOUNT_RATE_ANNUAL           = 0.10  # WACC proxy
GROSS_MARGIN                   = 0.65  # telecom industry average


def compute_clv(df: pd.DataFrame, avg_customer_lifespan_months: int = 36) -> pd.Series:
    """
    Simple CLV formula:
        CLV = Monthly Revenue × Gross Margin × Expected Remaining Lifetime

    Expected remaining lifetime = max(1, avg_lifespan - tenure_so_far)
    Discounted to present value using monthly discount rate.
    """
    monthly_rate   = (1 + DISCOUNT_RATE_ANNUAL) ** (1 / 12) - 1
    remaining_life = (avg_customer_lifespan_months - df['tenure']).clip(lower=1)

    # Sum of discounted monthly cash flows
    clv = df['MonthlyCharges'] * GROSS_MARGIN * remaining_life / (1 + monthly_rate)
    return clv.round(2)


def revenue_at_risk(df: pd.DataFrame, churn_proba: np.ndarray) -> pd.DataFrame:
    """
    Returns a DataFrame with each customer's:
      - churn_probability
      - clv
      - revenue_at_risk  = CLV × churn_probability
    """
    clv = compute_clv(df)
    rar = (clv * churn_proba).round(2)

    result = df[['customerID', 'MonthlyCharges', 'tenure', 'Contract']].copy()
    result['CLV']              = clv.values
    result['Churn_Probability'] = (churn_proba * 100).round(1)
    result['Revenue_at_Risk']  = rar.values
    return result.sort_values('Revenue_at_Risk', ascending=False)


def cohort_revenue_summary(rar_df: pd.DataFrame) -> dict:
    """Summary stats for the executive dashboard."""
    total_rar      = rar_df['Revenue_at_Risk'].sum()
    high_risk      = rar_df[rar_df['Churn_Probability'] >= 70]
    medium_risk    = rar_df[(rar_df['Churn_Probability'] >= 40) & (rar_df['Churn_Probability'] < 70)]
    low_risk       = rar_df[rar_df['Churn_Probability'] < 40]

    return {
        'total_revenue_at_risk':    round(total_rar, 0),
        'high_risk_customers':      len(high_risk),
        'high_risk_revenue':        round(high_risk['Revenue_at_Risk'].sum(), 0),
        'medium_risk_customers':    len(medium_risk),
        'medium_risk_revenue':      round(medium_risk['Revenue_at_Risk'].sum(), 0),
        'low_risk_customers':       len(low_risk),
        'low_risk_revenue':         round(low_risk['Revenue_at_Risk'].sum(), 0),
        'avg_clv':                  round(rar_df['CLV'].mean(), 0),
        'top10_rar_customers':      rar_df.head(10),
    }


def retention_roi(
    n_customers: int,
    avg_rar_per_customer: float,
    campaign_cost_per_customer: float = 500,
    success_rate: float = 0.30,
) -> dict:
    """
    What-If ROI Calculator:
    If we run a retention campaign on n_customers...
    """
    total_cost        = n_customers * campaign_cost_per_customer
    saved_customers   = int(n_customers * success_rate)
    revenue_saved     = saved_customers * avg_rar_per_customer
    net_roi           = revenue_saved - total_cost
    roi_pct           = (net_roi / total_cost * 100) if total_cost > 0 else 0

    return {
        'total_campaign_cost':  round(total_cost, 0),
        'customers_targeted':   n_customers,
        'customers_retained':   saved_customers,
        'revenue_saved':        round(revenue_saved, 0),
        'net_roi':              round(net_roi, 0),
        'roi_percentage':       round(roi_pct, 1),
    }
