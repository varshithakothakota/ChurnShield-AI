"""
ChurnShield AI — Training Pipeline
Run this script ONCE before launching the dashboard.

    python train.py

This will:
  1. Download the Telco Customer Churn dataset
  2. Preprocess + engineer features
  3. Discover customer personas (K-Means)
  4. Train 4 ML models with SMOTE balancing
  5. Generate SHAP values
  6. Fit survival analysis models
  7. Print a performance summary
"""

import time
import numpy as np
import pandas as pd

print("=" * 60)
print("  ChurnShield AI — Training Pipeline")
print("=" * 60)

from src.pipeline import (
    load_data, preprocess, assign_personas,
    train_models, build_shap_explainer, PERSONA_NAMES,
)
from src.clv import compute_clv, revenue_at_risk, cohort_revenue_summary
from src.survival import fit_cox_model

# ── 1. Data ──────────────────────────────────────────────────────
print("\n[1/6] Loading data…")
t0 = time.time()
df_raw = load_data()
print(f"      ✓ {len(df_raw):,} customers loaded in {time.time()-t0:.1f}s")
print(f"      Churn rate: {(df_raw['Churn']=='Yes').mean()*100:.1f}%")

# ── 2. Preprocess ────────────────────────────────────────────────
print("\n[2/6] Preprocessing & feature engineering…")
t0 = time.time()
X, y, df_clean, le_dict, feature_cols = preprocess(df_raw)
print(f"      ✓ {len(feature_cols)} features engineered in {time.time()-t0:.1f}s")

# ── 3. Personas ──────────────────────────────────────────────────
print("\n[3/6] Discovering customer personas…")
t0 = time.time()
labels, km, km_scaler = assign_personas(df_clean)
df_clean['Persona'] = labels
df_raw['Persona']   = labels
print(f"      ✓ 5 personas discovered in {time.time()-t0:.1f}s")
for pid, (pname, _) in PERSONA_NAMES.items():
    n = (labels == pid).sum()
    churn = (df_raw[labels == pid]['Churn'] == 'Yes').mean() * 100
    print(f"        Persona {pid}: {pname} | {n:,} customers | {churn:.1f}% churn")

# ── 4. Train models ──────────────────────────────────────────────
print("\n[4/6] Training ML models (this may take 2-4 minutes)…")
t0 = time.time()
trained, results, best_name, scaler, X_tr, X_te, y_tr, y_te = train_models(X, y)
print(f"      ✓ All models trained in {time.time()-t0:.1f}s")

print("\n      ─── Model Performance ───")
header = f"  {'Model':<22} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}"
print(header)
print("  " + "─" * 56)
for mname, mresult in sorted(results.items(), key=lambda x: -x[1]['ROC-AUC']):
    star = " ★" if mname == best_name else ""
    print(f"  {mname:<22} {mresult['Accuracy %']:>6.1f}% {mresult['Precision %']:>6.1f}% "
          f"{mresult['Recall %']:>6.1f}% {mresult['F1 %']:>6.1f}% {mresult['ROC-AUC %']:>6.1f}%{star}")
print(f"\n      Best model: {best_name}")

# ── 5. SHAP ──────────────────────────────────────────────────────
print("\n[5/6] Building SHAP explainer…")
t0 = time.time()
best_model = trained[best_name]
X_sample   = X.sample(min(500, len(X)), random_state=42)
explainer, shap_vals = build_shap_explainer(best_model, X_sample, best_name)
print(f"      ✓ SHAP explainer ready in {time.time()-t0:.1f}s")

importance = pd.DataFrame({
    'Feature': feature_cols,
    'Mean |SHAP|': np.abs(shap_vals.values).mean(axis=0),
}).sort_values('Mean |SHAP|', ascending=False).head(8)
print("\n      Top 8 Features by Global SHAP Importance:")
for _, row in importance.iterrows():
    print(f"        {row['Feature']:<35} {row['Mean |SHAP|']:.4f}")

# ── 6. Survival Analysis ─────────────────────────────────────────
print("\n[6/6] Fitting survival models…")
t0 = time.time()
cox_result = fit_cox_model(df_raw)
print(f"      ✓ Cox PH model fitted in {time.time()-t0:.1f}s")
print("\n      Cox Hazard Ratios (key factors):")
cox_df = cox_result['summary']
for _, row in cox_df.iterrows():
    direction = "↑ increases" if row['Hazard Ratio'] > 1 else "↓ reduces"
    print(f"        {row['Feature']:<35} HR={row['Hazard Ratio']:.2f}x  ({direction} churn risk)")

# ── CLV Summary ──────────────────────────────────────────────────
print("\n─── Revenue Impact Summary ───")
if model_name_best := best_name:
    if best_name == 'Logistic Regression':
        proba_all = best_model.predict_proba(scaler.transform(X))[:, 1]
    else:
        proba_all = best_model.predict_proba(X)[:, 1]

    rar_df  = revenue_at_risk(df_clean, proba_all)
    summary = cohort_revenue_summary(rar_df)

    def fmt(n):
        return f"₹{n/1e5:.1f}L" if n >= 1e5 else f"₹{n:.0f}"

    print(f"  Total Revenue at Risk:  {fmt(summary['total_revenue_at_risk'])}")
    print(f"  High-Risk Customers:    {summary['high_risk_customers']:,}  ({fmt(summary['high_risk_revenue'])})")
    print(f"  Medium-Risk:            {summary['medium_risk_customers']:,}  ({fmt(summary['medium_risk_revenue'])})")
    print(f"  Average CLV:            {fmt(summary['avg_clv'])}")

print("\n" + "=" * 60)
print("  ✅ Training complete! Launch dashboard with:")
print("     streamlit run dashboard/app.py")
print("=" * 60 + "\n")
