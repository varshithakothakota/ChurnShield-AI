"""
ChurnShield AI — AI Retention Advisor
Uses Claude API to generate personalised, human-readable retention strategies.
"""

import os
import json
import anthropic


def _build_prompt(customer: dict, churn_prob: float, shap_drivers: list[dict]) -> str:
    drivers_text = "\n".join(
        f"  • {d['feature']}: {d['direction']} (impact: {d['impact']:.2f})"
        for d in shap_drivers[:5]
    )

    return f"""You are a senior customer retention strategist at a telecom company.

A predictive model has flagged the following customer as HIGH CHURN RISK.

═══ CUSTOMER PROFILE ═══
• Customer ID:        {customer.get('customerID', 'N/A')}
• Tenure:             {customer.get('tenure', '?')} months
• Contract:           {customer.get('Contract', '?')}
• Monthly Charges:    ₹{customer.get('MonthlyCharges', '?')}
• Internet Service:   {customer.get('InternetService', '?')}
• Payment Method:     {customer.get('PaymentMethod', '?')}
• Senior Citizen:     {'Yes' if customer.get('SeniorCitizen', 0) == 1 else 'No'}
• Services Bundle:    {customer.get('Service_Bundle_Score', '?')} add-ons active

═══ CHURN RISK SCORE ═══
Probability of churning within 3 months: {churn_prob:.1f}%

═══ TOP CHURN DRIVERS (from SHAP analysis) ═══
{drivers_text}

═══ YOUR TASK ═══
Generate a specific, actionable retention strategy for this customer. Structure your response as:

1. **Risk Summary** (2 sentences: why this customer is at risk)
2. **Immediate Action** (what to do THIS WEEK — be very specific)
3. **Retention Offer** (what exact offer/discount to make and why it fits this customer)
4. **Long-Term Strategy** (what to change to build loyalty over 6 months)
5. **Estimated Save Probability** (your expert estimate as a percentage, with reasoning)

Be specific, empathetic, and business-focused. Use rupees (₹) for Indian telecom context. Keep each section concise (2-3 sentences max). Sound like a real business advisor, not a chatbot."""


def get_retention_advice(
    customer: dict,
    churn_prob: float,
    shap_drivers: list[dict],
    api_key: str | None = None,
) -> str:
    """
    Returns AI-generated retention strategy as markdown text.
    
    Parameters
    ----------
    customer     : dict of customer attributes
    churn_prob   : float 0-100
    shap_drivers : list of dicts with keys 'feature', 'direction', 'impact'
    api_key      : Anthropic API key (uses ANTHROPIC_API_KEY env var if None)
    """
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        return _demo_advice(customer, churn_prob, shap_drivers)

    try:
        client  = anthropic.Anthropic(api_key=key)
        message = client.messages.create(
            model      = "claude-opus-4-5",
            max_tokens = 700,
            messages   = [{"role": "user", "content": _build_prompt(customer, churn_prob, shap_drivers)}],
        )
        return message.content[0].text
    except Exception as e:
        return f"⚠️ Could not connect to Claude API: {e}\n\n{_demo_advice(customer, churn_prob, shap_drivers)}"


def _demo_advice(customer: dict, churn_prob: float, shap_drivers: list[dict]) -> str:
    """Deterministic demo advice when no API key is provided."""
    contract    = customer.get('Contract', 'Month-to-month')
    charges     = customer.get('MonthlyCharges', 70)
    tenure      = customer.get('tenure', 6)
    internet    = customer.get('InternetService', 'Fiber optic')

    offer = "20% discount on upgrade to a 1-year contract" if contract == 'Month-to-month' else "free add-on service bundle for 3 months"

    return f"""**1. Risk Summary**
This customer has been with you for only {tenure} months on a {contract} plan at ₹{charges}/month — the combination of short tenure, flexible contract, and high charges creates significant flight risk. The {internet} internet service, while premium, is also a common pain point for price-sensitive customers.

**2. Immediate Action**
Call or SMS this customer within 48 hours. Ask: *"Are you happy with your current plan?"* — this human touch alone reduces churn probability by 15–20% according to industry benchmarks. Log the outcome in CRM for follow-up.

**3. Retention Offer**
Offer a **{offer}** — this directly addresses the top churn driver. Frame it as a loyalty reward, not a desperate plea: *"As one of our valued customers, we're offering you exclusive pricing available only this week."*

**4. Long-Term Strategy**
Enroll this customer in an auto-escalating loyalty program: small rewards at 12, 24, and 36 months create psychological switching costs. Proactively offer TechSupport and OnlineSecurity add-ons (these cut churn risk by ~30% per our model). Consider moving them to auto-pay to reduce payment friction.

**5. Estimated Save Probability**
**40–55%** — With immediate outreach + a targeted financial offer, customers at this risk level are recoverable in roughly half of cases. The key is speed: acting within 7 days doubles the success rate vs. acting after 30 days.

---
*🤖 Demo mode — Enter your Anthropic API key in the sidebar for live Claude-powered advice.*"""
