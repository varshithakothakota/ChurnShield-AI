"""
╔══════════════════════════════════════════════════════════════╗
║          ChurnShield AI  —  Streamlit Dashboard              ║
║   Customer Retention Intelligence System | Telecom Edition   ║
╚══════════════════════════════════════════════════════════════╝

Run:  streamlit run dashboard/app.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
import warnings
warnings.filterwarnings("ignore")

from src.pipeline  import (load_data, preprocess, assign_personas,
                            train_models, build_shap_explainer,
                            predict_customer, PERSONA_NAMES)
from src.clv       import compute_clv, revenue_at_risk, cohort_revenue_summary, retention_roi
from src.survival  import (plot_km_by_contract, plot_km_by_internet,
                            fit_cox_model, plot_hazard_ratios)
from src.advisor   import get_retention_advice

# ────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    border-right: 1px solid #30363d;
}
section[data-testid="stSidebar"] * { color: #c9d1d9 !important; }

/* Main background */
.stApp { background: #0d1117; color: #c9d1d9; }

/* Cards */
.metric-card {
    background: linear-gradient(135deg, #161b22 0%, #1c2128 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-2px); border-color: #58a6ff; }
.metric-card .label { font-size: 0.78rem; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; }
.metric-card .value { font-size: 2rem; font-weight: 700; color: #f0f6fc; margin: 6px 0 2px; }
.metric-card .delta { font-size: 0.82rem; }

/* Risk badges */
.risk-high   { background:#ff000025; border:1px solid #ff4444; color:#ff6666; border-radius:8px; padding:4px 12px; font-weight:600; }
.risk-medium { background:#ff990025; border:1px solid #ff9900; color:#ffaa33; border-radius:8px; padding:4px 12px; font-weight:600; }
.risk-low    { background:#00ff0025; border:1px solid #00cc44; color:#33dd66; border-radius:8px; padding:4px 12px; font-weight:600; }

/* Section headers */
.section-header {
    font-size: 1.4rem; font-weight: 700; color: #f0f6fc;
    border-left: 4px solid #58a6ff;
    padding-left: 14px; margin: 28px 0 16px;
}

/* Insight box */
.insight-box {
    background: #1c2128; border: 1px solid #30363d;
    border-left: 4px solid #58a6ff;
    border-radius: 8px; padding: 14px 18px; margin: 8px 0;
    font-size: 0.9rem; color: #c9d1d9;
}
.insight-box strong { color: #79c0ff; }

/* AI advice box */
.ai-box {
    background: linear-gradient(135deg, #1a1f35, #1c1a2e);
    border: 1px solid #6e40c9;
    border-radius: 12px; padding: 20px 24px; margin-top: 16px;
    font-size: 0.9rem; color: #c9d1d9; line-height: 1.7;
}

/* Table styling */
.stDataFrame { border-radius: 10px; overflow: hidden; }

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg, #1f6feb, #388bfd);
    color: white; border: none; border-radius: 8px;
    padding: 0.5rem 1.5rem; font-weight: 600;
    transition: all 0.2s;
}
.stButton>button:hover { transform: translateY(-1px); box-shadow: 0 4px 12px #1f6feb44; }

/* Streamlit elements dark override */
.stSlider [data-baseweb="slider"] { background: #30363d; }
div[data-testid="metric-container"] {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 10px; padding: 16px;
}
</style>
""", unsafe_allow_html=True)


# ────────────────────────────────────────────────────────────────
# DATA & MODEL LOADING  (cached)
# ────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="📦 Loading dataset…")
def get_data():
    return load_data()

@st.cache_data(show_spinner="⚙️ Preprocessing & engineering features…")
def get_processed(_df):
    return preprocess(_df)

@st.cache_data(show_spinner="🔍 Discovering customer personas…")
def get_personas(_df_clean):
    return assign_personas(_df_clean)

@st.cache_resource(show_spinner="🤖 Training ML models (XGBoost, LightGBM, RF, LR)…")
def get_models(_X, _y):
    return train_models(_X, _y)

@st.cache_resource(show_spinner="🧠 Building SHAP explainer…")
def get_explainer(_model, _X_sample, name):
    return build_shap_explainer(_model, _X_sample, name)

@st.cache_data(show_spinner="💰 Computing Customer Lifetime Values…")
def get_rar(_df_clean, _proba):
    return revenue_at_risk(_df_clean, _proba)

@st.cache_data(show_spinner="📈 Running survival analysis…")
def get_survival(_df_raw):
    km_contract = plot_km_by_contract(_df_raw)
    km_internet = plot_km_by_internet(_df_raw)
    cox         = fit_cox_model(_df_raw)
    return km_contract, km_internet, cox


# ────────────────────────────────────────────────────────────────
# SIDEBAR
# ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("# 🛡️ ChurnShield AI")
    st.markdown("*Customer Retention Intelligence System*")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🏠 Executive Overview",
         "🔍 Customer Intelligence",
         "🎯 Persona Analysis",
         "⚙️ What-If Simulator",
         "📈 Survival Analysis",
         "🤖 AI Retention Advisor",
         "💰 ROI Calculator"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**⚙️ Settings**")
    best_model_override = st.selectbox(
        "Active Model",
        ["Auto (Best)", "XGBoost", "LightGBM", "Random Forest", "Logistic Regression"],
    )
    churn_threshold = st.slider("Churn Threshold (%)", 30, 70, 50, 5)

    st.markdown("---")
    st.markdown("**🤖 Claude AI Advisor**")
    api_key_input = st.text_input("Anthropic API Key", type="password",
                                   placeholder="sk-ant-…  (optional)")
    if not api_key_input:
        st.caption("💡 Leave blank for demo mode")

    st.markdown("---")
    st.markdown("**Built by ChurnShield AI**")
    st.caption("Powered by XGBoost · SHAP · Lifelines · Claude")


# ────────────────────────────────────────────────────────────────
# LOAD EVERYTHING
# ────────────────────────────────────────────────────────────────

df_raw     = get_data()
X, y, df_clean, le_dict, feature_cols = get_processed(df_raw)
persona_labels, km_model, km_scaler   = get_personas(df_clean)
df_clean['Persona']                   = persona_labels
df_raw['Persona']                     = persona_labels

trained, results, best_name, scaler, X_tr, X_te, y_tr, y_te = get_models(X, y)

# Pick active model
model_name = (best_name if best_model_override == "Auto (Best)"
              else best_model_override)
model = trained[model_name]

# Predictions on full dataset
X_full = df_clean[feature_cols]
if model_name == 'Logistic Regression':
    proba_all = model.predict_proba(scaler.transform(X_full))[:, 1]
else:
    proba_all = model.predict_proba(X_full)[:, 1]

df_clean['Churn_Proba']   = proba_all
df_clean['Churn_Pred']    = (proba_all >= churn_threshold / 100).astype(int)
df_raw['Churn_Proba']     = proba_all
df_raw['Churn_Pred']      = df_clean['Churn_Pred']

# Revenue at risk
rar_df     = get_rar(df_clean, proba_all)
rar_summary = cohort_revenue_summary(rar_df)

# SHAP (sample 500 for speed)
shap_sample  = X_full.sample(min(500, len(X_full)), random_state=42)
explainer, shap_vals = get_explainer(model, shap_sample, model_name)

# ────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ────────────────────────────────────────────────────────────────

def risk_badge(prob):
    if prob >= 70:
        return f'<span class="risk-high">🔴 HIGH {prob:.1f}%</span>'
    if prob >= 40:
        return f'<span class="risk-medium">🟡 MEDIUM {prob:.1f}%</span>'
    return f'<span class="risk-low">🟢 LOW {prob:.1f}%</span>'

def fmt_inr(n):
    if n >= 1e7:  return f"₹{n/1e7:.1f}Cr"
    if n >= 1e5:  return f"₹{n/1e5:.1f}L"
    if n >= 1e3:  return f"₹{n/1e3:.0f}K"
    return f"₹{n:.0f}"

def card(label, value, delta="", color="#58a6ff"):
    return f"""<div class="metric-card">
        <div class="label">{label}</div>
        <div class="value" style="color:{color}">{value}</div>
        <div class="delta" style="color:#8b949e">{delta}</div>
    </div>"""


# ════════════════════════════════════════════════════════════════
# PAGE 1 — EXECUTIVE OVERVIEW
# ════════════════════════════════════════════════════════════════

if page == "🏠 Executive Overview":
    st.markdown("""
    <h1 style='color:#f0f6fc; font-size:2rem; font-weight:700; margin-bottom:4px;'>
        🛡️ ChurnShield AI — Executive Overview
    </h1>
    <p style='color:#8b949e; margin-bottom:28px; font-size:0.95rem;'>
        Real-time customer retention intelligence • {n} customers monitored • Model: <b style='color:#79c0ff;'>{m}</b>
    </p>
    """.format(n=f"{len(df_raw):,}", m=model_name), unsafe_allow_html=True)

    # ── KPI Row ──────────────────────────────────────────────────
    actual_churn  = (df_raw['Churn'] == 'Yes').mean() * 100
    pred_churn    = df_clean['Churn_Pred'].mean() * 100
    high_risk_n   = rar_summary['high_risk_customers']
    total_rar     = rar_summary['total_revenue_at_risk']
    best_auc      = results[model_name]['ROC-AUC']

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.markdown(card("Actual Churn Rate", f"{actual_churn:.1f}%", "Historical", "#e74c3c"), unsafe_allow_html=True)
    with c2: st.markdown(card("Predicted At-Risk", f"{pred_churn:.1f}%", f"≥{churn_threshold}% threshold", "#f39c12"), unsafe_allow_html=True)
    with c3: st.markdown(card("High-Risk Customers", f"{high_risk_n:,}", "Churn prob ≥70%", "#e74c3c"), unsafe_allow_html=True)
    with c4: st.markdown(card("Total Revenue at Risk", fmt_inr(total_rar), "CLV-weighted", "#ff6b6b"), unsafe_allow_html=True)
    with c5: st.markdown(card("Model ROC-AUC", f"{best_auc}%", model_name, "#2ecc71"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 2: Charts ─────────────────────────────────────────────
    col_left, col_right = st.columns([1.4, 1])

    with col_left:
        st.markdown('<div class="section-header">Revenue at Risk by Risk Tier</div>', unsafe_allow_html=True)
        tiers = ['High Risk (≥70%)', 'Medium Risk (40-70%)', 'Low Risk (<40%)']
        rev   = [rar_summary['high_risk_revenue'], rar_summary['medium_risk_revenue'], rar_summary['low_risk_revenue']]
        cnt   = [rar_summary['high_risk_customers'], rar_summary['medium_risk_customers'], rar_summary['low_risk_customers']]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=tiers, y=rev,
            marker_color=['#e74c3c', '#f39c12', '#2ecc71'],
            text=[fmt_inr(r) for r in rev],
            textposition='outside',
            customdata=cnt,
            hovertemplate='%{x}<br>Revenue at Risk: %{text}<br>Customers: %{customdata}<extra></extra>',
        ))
        fig.update_layout(
            template='plotly_dark', height=320,
            margin=dict(t=20, b=10),
            yaxis_title="Revenue at Risk (₹)",
            font=dict(family='Inter'),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">Churn Distribution</div>', unsafe_allow_html=True)
        churn_dist = df_raw['Churn'].value_counts()
        fig2 = go.Figure(go.Pie(
            labels=['Retained', 'Churned'],
            values=[churn_dist.get('No', 0), churn_dist.get('Yes', 0)],
            hole=0.55,
            marker_colors=['#2ecc71', '#e74c3c'],
            textinfo='percent+label',
        ))
        fig2.update_layout(
            template='plotly_dark', height=320,
            margin=dict(t=20, b=10),
            font=dict(family='Inter'),
            paper_bgcolor='rgba(0,0,0,0)',
            showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Model Leaderboard ─────────────────────────────────────────
    st.markdown('<div class="section-header">🏆 Model Performance Leaderboard</div>', unsafe_allow_html=True)
    results_df = pd.DataFrame(results).T.reset_index()
    results_df.columns = ['Model', 'Accuracy %', 'Precision %', 'Recall %', 'F1 %', 'ROC-AUC %']
    results_df = results_df.sort_values('ROC-AUC %', ascending=False)
    results_df.insert(0, '', ['🥇', '🥈', '🥉', '4️⃣'][:len(results_df)])

    st.dataframe(
        results_df.style
            .background_gradient(cmap='Blues', subset=['ROC-AUC %'])
            .format({'Accuracy %': '{:.2f}', 'Precision %': '{:.2f}',
                     'Recall %': '{:.2f}', 'F1 %': '{:.2f}', 'ROC-AUC %': '{:.2f}'}),
        use_container_width=True, hide_index=True,
    )

    # ── ROC Curve ─────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 ROC Curves — All Models</div>', unsafe_allow_html=True)
    from sklearn.metrics import roc_curve as skroc

    if model_name == 'Logistic Regression':
        X_te_eval = scaler.transform(X_te)
    else:
        X_te_eval = X_te

    fig_roc = go.Figure()
    colors_roc = {'XGBoost': '#e74c3c', 'LightGBM': '#3498db',
                  'Random Forest': '#2ecc71', 'Logistic Regression': '#f39c12'}

    for mname, mdl in trained.items():
        Xt = scaler.transform(X_te) if mname == 'Logistic Regression' else X_te
        yp = mdl.predict_proba(Xt)[:, 1]
        fpr, tpr, _ = skroc(y_te, yp)
        auc = results[mname]['ROC-AUC']
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr, mode='lines', name=f"{mname} (AUC={auc}%)",
            line=dict(color=colors_roc.get(mname, '#888'), width=2),
        ))

    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                  line=dict(dash='dash', color='#555'), showlegend=False))
    fig_roc.update_layout(
        template='plotly_dark', height=380,
        xaxis_title='False Positive Rate', yaxis_title='True Positive Rate',
        font=dict(family='Inter'),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(bgcolor='rgba(0,0,0,0.4)'),
    )
    st.plotly_chart(fig_roc, use_container_width=True)

    # ── Top 10 Revenue at Risk ─────────────────────────────────────
    st.markdown('<div class="section-header">🔥 Top 10 Customers by Revenue at Risk</div>', unsafe_allow_html=True)
    top10 = rar_summary['top10_rar_customers'].copy()
    top10['Churn_Probability'] = top10['Churn_Probability'].apply(lambda x: f"{x:.1f}%")
    top10['Revenue_at_Risk']   = top10['Revenue_at_Risk'].apply(fmt_inr)
    top10['CLV']               = top10['CLV'].apply(fmt_inr)
    top10['MonthlyCharges']    = top10['MonthlyCharges'].apply(lambda x: f"₹{x:.0f}")
    st.dataframe(top10, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════
# PAGE 2 — CUSTOMER INTELLIGENCE
# ════════════════════════════════════════════════════════════════

elif page == "🔍 Customer Intelligence":
    st.markdown("## 🔍 Customer Intelligence")
    st.markdown("Look up any customer to see their churn risk, SHAP explanation, and profile.")

    # Search
    col_s, col_btn = st.columns([3, 1])
    with col_s:
        cust_id = st.text_input("Customer ID", placeholder="e.g. CUST-000042  or  7590-VHVEG")
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        search = st.button("🔍 Analyse Customer")

    if not search:
        st.info("💡 Enter a Customer ID above and click Analyse, or pick one from the table below.")
        # Show searchable table
        display_cols = ['customerID', 'Contract', 'tenure', 'MonthlyCharges', 'InternetService', 'Churn']
        display_df = df_raw[display_cols].copy()
        display_df['Churn Probability'] = (proba_all * 100).round(1).astype(str) + '%'
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        # Find customer
        mask = df_raw['customerID'].astype(str).str.strip() == cust_id.strip()
        if not mask.any():
            st.error(f"❌ Customer '{cust_id}' not found. Check the table for valid IDs.")
            st.stop()

        idx = mask.idxmax()
        cust_raw   = df_raw.loc[idx]
        cust_clean = df_clean.loc[idx]
        prob       = cust_clean['Churn_Proba'] * 100

        # Header
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            st.markdown(f"### Customer: `{cust_id}`")
            st.markdown(risk_badge(prob), unsafe_allow_html=True)
        with c2:
            st.metric("Tenure", f"{int(cust_raw['tenure'])} months")
        with c3:
            st.metric("Monthly Charges", f"₹{cust_raw['MonthlyCharges']:.0f}")

        # Profile cards
        st.markdown('<div class="section-header">Customer Profile</div>', unsafe_allow_html=True)
        p1, p2, p3, p4, p5, p6 = st.columns(6)
        with p1: st.markdown(card("Contract",      cust_raw['Contract'].replace('-', '-<br>'), color="#79c0ff"), unsafe_allow_html=True)
        with p2: st.markdown(card("Internet",      cust_raw['InternetService'], color="#79c0ff"), unsafe_allow_html=True)
        with p3: st.markdown(card("Payment",       cust_raw['PaymentMethod'].split('(')[0].strip(), color="#79c0ff"), unsafe_allow_html=True)
        with p4: st.markdown(card("Senior",        "Yes" if cust_raw['SeniorCitizen'] == 1 else "No", color="#79c0ff"), unsafe_allow_html=True)
        with p5: st.markdown(card("Services",      f"{int(cust_clean.get('Service_Bundle_Score', 0))} add-ons", color="#79c0ff"), unsafe_allow_html=True)
        with p6: st.markdown(card("Actual Churn",  cust_raw['Churn'], color="#e74c3c" if cust_raw['Churn'] == 'Yes' else "#2ecc71"), unsafe_allow_html=True)

        # Gauge
        st.markdown('<div class="section-header">Churn Risk Gauge</div>', unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Churn Probability (%)", 'font': {'size': 18, 'color': '#c9d1d9'}},
            delta={'reference': 50, 'increasing': {'color': '#e74c3c'}, 'decreasing': {'color': '#2ecc71'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#c9d1d9'},
                'bar':  {'color': '#e74c3c' if prob >= 70 else '#f39c12' if prob >= 40 else '#2ecc71'},
                'bgcolor': '#1c2128',
                'steps': [
                    {'range': [0, 40],  'color': '#12261a'},
                    {'range': [40, 70], 'color': '#2d2412'},
                    {'range': [70, 100],'color': '#2d1212'},
                ],
                'threshold': {'line': {'color': 'white', 'width': 3}, 'thickness': 0.8, 'value': churn_threshold},
            }
        ))
        fig_gauge.update_layout(
            height=280, template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Inter', color='#c9d1d9'),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # SHAP Waterfall
        st.markdown('<div class="section-header">🧠 Why Is This Customer At Risk? (SHAP Explanation)</div>', unsafe_allow_html=True)
        try:
            cust_df_for_shap = df_clean.loc[[idx], feature_cols]
            sv_single        = explainer(cust_df_for_shap)
            sv               = sv_single[0]

            shap_df = pd.DataFrame({
                'Feature': feature_cols,
                'SHAP Value': sv.values,
                'Feature Value': cust_df_for_shap.values[0],
            }).sort_values('SHAP Value', key=abs, ascending=False).head(12)

            colors_shap = ['#e74c3c' if v > 0 else '#2ecc71' for v in shap_df['SHAP Value']]
            fig_shap = go.Figure(go.Bar(
                x=shap_df['SHAP Value'],
                y=shap_df['Feature'],
                orientation='h',
                marker_color=colors_shap,
                text=[f"{v:.3f}" for v in shap_df['SHAP Value']],
                textposition='outside',
            ))
            fig_shap.add_vline(x=0, line_color='white', line_width=1)
            fig_shap.update_layout(
                title='Feature Contributions (Red = Increases Churn Risk, Green = Reduces It)',
                template='plotly_dark', height=380,
                xaxis_title='SHAP Value (impact on churn probability)',
                font=dict(family='Inter'),
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=160),
            )
            st.plotly_chart(fig_shap, use_container_width=True)

            # Key insight boxes
            top_risk    = shap_df[shap_df['SHAP Value'] > 0].head(3)
            top_protect = shap_df[shap_df['SHAP Value'] < 0].head(2)
            if len(top_risk):
                st.markdown("**🔴 Top Churn Risk Drivers:**")
                for _, row in top_risk.iterrows():
                    st.markdown(f'<div class="insight-box">⬆️ <strong>{row["Feature"]}</strong> — pushing churn probability higher (SHAP: +{row["SHAP Value"]:.3f})</div>', unsafe_allow_html=True)
            if len(top_protect):
                st.markdown("**🟢 Protective Factors:**")
                for _, row in top_protect.iterrows():
                    st.markdown(f'<div class="insight-box">⬇️ <strong>{row["Feature"]}</strong> — reducing churn risk (SHAP: {row["SHAP Value"]:.3f})</div>', unsafe_allow_html=True)

        except Exception as e:
            st.warning(f"SHAP explanation unavailable: {e}")


# ════════════════════════════════════════════════════════════════
# PAGE 3 — PERSONA ANALYSIS
# ════════════════════════════════════════════════════════════════

elif page == "🎯 Persona Analysis":
    st.markdown("## 🎯 Customer Persona Analysis")
    st.markdown("K-Means clustering reveals 5 natural customer segments with distinct churn dynamics.")

    # Persona summary table
    persona_rows = []
    for pid, (pname, pcolor) in PERSONA_NAMES.items():
        mask = df_clean['Persona'] == pid
        grp  = df_clean[mask]
        raw  = df_raw[mask]
        persona_rows.append({
            'Persona': pname,
            'Customers':     f"{mask.sum():,}",
            'Avg Monthly ₹': f"₹{grp['MonthlyCharges'].mean():.0f}",
            'Avg Tenure':    f"{grp['tenure'].mean():.0f} mo",
            'Avg Services':  f"{grp['Service_Bundle_Score'].mean():.1f}",
            'Churn Rate':    f"{(raw['Churn'] == 'Yes').mean() * 100:.1f}%",
            'Avg CLV':       fmt_inr(compute_clv(grp).mean()),
            'Risk %':        f"{grp['Churn_Proba'].mean() * 100:.1f}%",
        })

    persona_df = pd.DataFrame(persona_rows)
    st.dataframe(persona_df, use_container_width=True, hide_index=True)

    # Scatter: Monthly Charges vs Tenure coloured by persona
    st.markdown('<div class="section-header">Customer Landscape Map</div>', unsafe_allow_html=True)
    plot_df = df_clean.copy()
    plot_df['Persona_Name'] = plot_df['Persona'].map(lambda p: PERSONA_NAMES[p][0])

    fig_scatter = px.scatter(
        plot_df.sample(min(2000, len(plot_df)), random_state=42),
        x='tenure', y='MonthlyCharges',
        color='Persona_Name',
        size='Service_Bundle_Score',
        opacity=0.6,
        size_max=12,
        color_discrete_sequence=px.colors.qualitative.Bold,
        hover_data=['customerID'] if 'customerID' in plot_df else [],
        labels={'tenure': 'Tenure (Months)', 'MonthlyCharges': 'Monthly Charges (₹)'},
        title='Customer Segments: Tenure vs Monthly Charges (bubble size = services)',
    )
    fig_scatter.update_layout(
        template='plotly_dark', height=420,
        font=dict(family='Inter'),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0.3)',
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Churn rate by persona bar
    st.markdown('<div class="section-header">Churn Rate by Persona</div>', unsafe_allow_html=True)
    churn_by_persona = []
    for pid, (pname, pcolor) in PERSONA_NAMES.items():
        mask = df_raw['Persona'] == pid
        churn_by_persona.append({
            'Persona': pname,
            'Churn Rate': (df_raw[mask]['Churn'] == 'Yes').mean() * 100,
            'Color': pcolor,
        })
    cpdf = pd.DataFrame(churn_by_persona).sort_values('Churn Rate', ascending=True)

    fig_cp = go.Figure(go.Bar(
        y=cpdf['Persona'], x=cpdf['Churn Rate'],
        orientation='h',
        marker_color=cpdf['Color'].tolist(),
        text=[f"{v:.1f}%" for v in cpdf['Churn Rate']],
        textposition='outside',
    ))
    fig_cp.update_layout(
        template='plotly_dark', height=300,
        xaxis_title='Churn Rate (%)',
        font=dict(family='Inter'),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    )
    st.plotly_chart(fig_cp, use_container_width=True)

    # SHAP by persona (global feature importance)
    st.markdown('<div class="section-header">🧠 Global SHAP Feature Importance</div>', unsafe_allow_html=True)
    shap_importance = pd.DataFrame({
        'Feature':    feature_cols,
        'Importance': np.abs(shap_vals.values).mean(axis=0),
    }).sort_values('Importance', ascending=True).tail(15)

    fig_imp = go.Figure(go.Bar(
        x=shap_importance['Importance'],
        y=shap_importance['Feature'],
        orientation='h',
        marker_color='#58a6ff',
        text=[f"{v:.4f}" for v in shap_importance['Importance']],
        textposition='outside',
    ))
    fig_imp.update_layout(
        title='Mean |SHAP| — Average Impact on Churn Prediction',
        template='plotly_dark', height=450,
        xaxis_title='Mean |SHAP Value|',
        font=dict(family='Inter'),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=170),
    )
    st.plotly_chart(fig_imp, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 4 — WHAT-IF SIMULATOR
# ════════════════════════════════════════════════════════════════

elif page == "⚙️ What-If Simulator":
    st.markdown("## ⚙️ What-If Churn Simulator")
    st.markdown("Adjust a customer's attributes in real time and watch the churn risk update instantly.")

    col_controls, col_result = st.columns([1, 1.2])

    with col_controls:
        st.markdown("### Customer Attributes")
        tenure_wi         = st.slider("Tenure (months)", 1, 72, 12)
        monthly_charges   = st.slider("Monthly Charges (₹)", 18, 120, 70)
        contract_wi       = st.selectbox("Contract Type", ['Month-to-month', 'One year', 'Two year'])
        internet_wi       = st.selectbox("Internet Service", ['Fiber optic', 'DSL', 'No'])
        payment_wi        = st.selectbox("Payment Method", ['Electronic check', 'Mailed check',
                                                              'Bank transfer (automatic)', 'Credit card (automatic)'])
        senior_wi         = st.checkbox("Senior Citizen")
        online_sec_wi     = st.checkbox("Online Security Add-on")
        tech_sup_wi       = st.checkbox("Tech Support Add-on")
        paperless_wi      = st.checkbox("Paperless Billing")
        n_services        = st.slider("Additional Services (TV, Backup, etc.)", 0, 6, 2)

    # Build synthetic customer row for prediction
    contract_map   = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
    internet_cats  = {'No': 0, 'DSL': 1, 'Fiber optic': 2}
    payment_cats   = {'Bank transfer (automatic)': 0, 'Credit card (automatic)': 1,
                       'Electronic check': 2, 'Mailed check': 3}

    total_charges_wi = monthly_charges * tenure_wi

    wi_row = {col: 0 for col in feature_cols}
    wi_row['tenure']           = tenure_wi
    wi_row['MonthlyCharges']   = monthly_charges
    wi_row['TotalCharges']     = total_charges_wi
    wi_row['Contract']         = contract_map[contract_wi]
    wi_row['InternetService']  = internet_cats[internet_wi]
    wi_row['PaymentMethod']    = payment_cats[payment_wi]
    wi_row['SeniorCitizen']    = int(senior_wi)
    wi_row['OnlineSecurity']   = int(online_sec_wi)
    wi_row['TechSupport']      = int(tech_sup_wi)
    wi_row['PaperlessBilling'] = int(paperless_wi)
    wi_row['Service_Bundle_Score']     = n_services
    wi_row['Contract_Loyalty_Score']   = tenure_wi * contract_map[contract_wi]
    wi_row['Avg_Monthly_Spend']        = monthly_charges
    wi_row['Revenue_per_Month_per_Service'] = monthly_charges / (n_services + 1)
    wi_row['High_Value_Customer']      = int(monthly_charges > df_clean['MonthlyCharges'].quantile(0.75))
    wi_row['Long_Tenure']              = int(tenure_wi > 24)
    wi_row['New_Customer']             = int(tenure_wi <= 6)

    wi_df = pd.DataFrame([wi_row])[feature_cols]
    if model_name == 'Logistic Regression':
        wi_prob = model.predict_proba(scaler.transform(wi_df))[0, 1] * 100
    else:
        wi_prob = model.predict_proba(wi_df)[0, 1] * 100

    with col_result:
        st.markdown("### Live Churn Risk")

        # Big risk display
        risk_color = '#e74c3c' if wi_prob >= 70 else '#f39c12' if wi_prob >= 40 else '#2ecc71'
        risk_label = 'HIGH RISK' if wi_prob >= 70 else 'MEDIUM RISK' if wi_prob >= 40 else 'LOW RISK'

        st.markdown(f"""
        <div style='text-align:center; padding:30px; background:linear-gradient(135deg,#161b22,#1c2128);
                    border:2px solid {risk_color}; border-radius:16px; margin-bottom:20px;'>
            <div style='font-size:1rem; color:#8b949e; text-transform:uppercase; letter-spacing:2px;'>Churn Probability</div>
            <div style='font-size:4.5rem; font-weight:800; color:{risk_color}; line-height:1.1;'>{wi_prob:.1f}%</div>
            <div style='font-size:1.1rem; color:{risk_color}; font-weight:600;'>● {risk_label}</div>
        </div>
        """, unsafe_allow_html=True)

        # CLV & RAR
        wi_clv = monthly_charges * 0.65 * max(1, 36 - tenure_wi) / 1.008
        wi_rar = wi_clv * wi_prob / 100

        m1, m2 = st.columns(2)
        m1.metric("Customer Lifetime Value", fmt_inr(wi_clv))
        m2.metric("Revenue at Risk", fmt_inr(wi_rar))

        # Probability speedometer
        fig_wi = go.Figure(go.Indicator(
            mode="gauge+number",
            value=wi_prob,
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': risk_color},
                'steps': [
                    {'range': [0, 40],   'color': '#0d2818'},
                    {'range': [40, 70],  'color': '#2d2010'},
                    {'range': [70, 100], 'color': '#2d0808'},
                ],
                'threshold': {'line': {'color': 'white', 'width': 3},
                               'thickness': 0.8, 'value': churn_threshold},
            }
        ))
        fig_wi.update_layout(
            height=220, template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(t=30, b=0),
        )
        st.plotly_chart(fig_wi, use_container_width=True)

    # Sensitivity Analysis
    st.markdown('<div class="section-header">📊 Sensitivity Analysis — How Each Factor Affects Risk</div>', unsafe_allow_html=True)
    st.caption("Shows how churn probability changes as you vary each key attribute (holding others at current value).")

    sens_col1, sens_col2 = st.columns(2)

    with sens_col1:
        # Tenure sensitivity
        tenure_range = list(range(1, 73, 3))
        probs_t = []
        for t in tenure_range:
            row_t = wi_row.copy()
            row_t['tenure']             = t
            row_t['TotalCharges']       = monthly_charges * t
            row_t['Contract_Loyalty_Score'] = t * contract_map[contract_wi]
            row_t['Long_Tenure']        = int(t > 24)
            row_t['New_Customer']       = int(t <= 6)
            df_t = pd.DataFrame([row_t])[feature_cols]
            if model_name == 'Logistic Regression':
                df_t = scaler.transform(df_t)
            probs_t.append(model.predict_proba(df_t)[0, 1] * 100)

        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=tenure_range, y=probs_t, mode='lines+markers',
                                    line=dict(color='#58a6ff', width=2.5),
                                    marker=dict(size=4)))
        fig_t.add_vline(x=tenure_wi, line_dash='dash', line_color='white', line_width=1.5)
        fig_t.update_layout(title='Churn Risk vs Tenure', xaxis_title='Tenure (months)',
                             yaxis_title='Churn %', template='plotly_dark', height=280,
                             paper_bgcolor='rgba(0,0,0,0)', font=dict(family='Inter'))
        st.plotly_chart(fig_t, use_container_width=True)

    with sens_col2:
        # Monthly charges sensitivity
        charge_range = list(range(20, 121, 5))
        probs_c = []
        for c in charge_range:
            row_c = wi_row.copy()
            row_c['MonthlyCharges'] = c
            row_c['TotalCharges']   = c * tenure_wi
            row_c['Revenue_per_Month_per_Service'] = c / (n_services + 1)
            row_c['Avg_Monthly_Spend'] = c
            row_c['High_Value_Customer'] = int(c > df_clean['MonthlyCharges'].quantile(0.75))
            df_c = pd.DataFrame([row_c])[feature_cols]
            if model_name == 'Logistic Regression':
                df_c = scaler.transform(df_c)
            probs_c.append(model.predict_proba(df_c)[0, 1] * 100)

        fig_c = go.Figure()
        fig_c.add_trace(go.Scatter(x=charge_range, y=probs_c, mode='lines+markers',
                                    line=dict(color='#f39c12', width=2.5),
                                    marker=dict(size=4)))
        fig_c.add_vline(x=monthly_charges, line_dash='dash', line_color='white', line_width=1.5)
        fig_c.update_layout(title='Churn Risk vs Monthly Charges', xaxis_title='Monthly Charges (₹)',
                             yaxis_title='Churn %', template='plotly_dark', height=280,
                             paper_bgcolor='rgba(0,0,0,0)', font=dict(family='Inter'))
        st.plotly_chart(fig_c, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 5 — SURVIVAL ANALYSIS
# ════════════════════════════════════════════════════════════════

elif page == "📈 Survival Analysis":
    st.markdown("## 📈 Survival Analysis")
    st.markdown("Medical-grade **time-to-event** analysis applied to telecom churn. Tells us *when* customers leave, not just *if*.")

    st.markdown("""
    <div class="insight-box">
        <strong>What is Survival Analysis?</strong> Originally developed for patient survival studies, 
        this technique models <em>time until an event</em> (churn). The Kaplan-Meier curve shows the 
        probability a customer is still with you at each month. Cox Proportional Hazards identifies 
        which factors multiply churn risk.
    </div>
    """, unsafe_allow_html=True)

    km_contract, km_internet, cox_result = get_survival(df_raw)

    st.plotly_chart(km_contract, use_container_width=True)
    st.markdown("""
    <div class="insight-box">
        📊 <strong>Key Insight:</strong> Month-to-month customers show dramatically steeper survival curve decline. 
        By month 12, two-year contract customers have a ~90% retention rate vs ~55% for month-to-month customers.
    </div>
    """, unsafe_allow_html=True)

    st.plotly_chart(km_internet, use_container_width=True)
    st.markdown("""
    <div class="insight-box">
        📡 <strong>Key Insight:</strong> Despite being a premium product, Fiber optic customers churn 
        at higher rates — likely due to price sensitivity and more competitive alternatives in this segment.
    </div>
    """, unsafe_allow_html=True)

    # Cox PH
    st.markdown('<div class="section-header">⚠️ Cox Proportional Hazards — Churn Risk Multipliers</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="insight-box">
        <strong>How to read Hazard Ratios:</strong> A hazard ratio of <strong>2.1×</strong> means that factor 
        <em>doubles</em> the rate of churn at any given time. Values &lt;1 are protective factors that 
        <em>reduce</em> churn risk. All values are statistically significant (p&lt;0.05).
    </div>
    """, unsafe_allow_html=True)

    cox_summary = cox_result['summary']
    st.dataframe(
        cox_summary.style
            .background_gradient(cmap='RdYlGn_r', subset=['Hazard Ratio'])
            .format({'Hazard Ratio': '{:.3f}', 'Lower 95% CI': '{:.3f}',
                     'Upper 95% CI': '{:.3f}', 'p-value': '{:.4f}'}),
        use_container_width=True, hide_index=True,
    )

    st.plotly_chart(plot_hazard_ratios(cox_summary), use_container_width=True)

    # Median survival by contract
    st.markdown('<div class="section-header">📊 Median Churn Month by Segment</div>', unsafe_allow_html=True)
    seg_data = []
    for col, vals in [('Contract', df_raw['Contract'].unique()),
                       ('PaymentMethod', df_raw['PaymentMethod'].unique())]:
        for v in vals:
            grp = df_raw[df_raw[col] == v]
            churn_months = grp[grp['Churn'] == 'Yes']['tenure']
            seg_data.append({'Segment': col, 'Value': v,
                              'Median Churn Month': churn_months.median(),
                              'Churn Rate %': (grp['Churn'] == 'Yes').mean() * 100})

    seg_df = pd.DataFrame(seg_data)
    fig_seg = px.bar(
        seg_df, x='Value', y='Median Churn Month',
        color='Segment', text='Median Churn Month',
        color_discrete_sequence=['#3498db', '#e74c3c'],
        barmode='group',
        title='Median Month When Churners Leave (by Segment)',
    )
    fig_seg.update_layout(template='plotly_dark', height=350,
                          font=dict(family='Inter'),
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_seg, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 6 — AI RETENTION ADVISOR
# ════════════════════════════════════════════════════════════════

elif page == "🤖 AI Retention Advisor":
    st.markdown("## 🤖 AI Retention Advisor")
    st.markdown("Powered by Claude. Enter a high-risk customer ID to generate a personalised, actionable retention strategy.")

    cust_id_ai = st.text_input("High-Risk Customer ID", placeholder="e.g. CUST-000042")

    if st.button("🤖 Generate AI Retention Strategy"):
        if not cust_id_ai:
            st.warning("Please enter a Customer ID.")
        else:
            mask = df_raw['customerID'].astype(str).str.strip() == cust_id_ai.strip()
            if not mask.any():
                st.error(f"Customer '{cust_id_ai}' not found.")
            else:
                idx        = mask.idxmax()
                cust_raw   = df_raw.loc[idx]
                cust_clean = df_clean.loc[idx]
                prob       = cust_clean['Churn_Proba'] * 100

                # Customer summary
                c1, c2, c3 = st.columns(3)
                c1.metric("Churn Risk", f"{prob:.1f}%")
                c2.metric("Contract", cust_raw['Contract'])
                c3.metric("Monthly Charges", f"₹{cust_raw['MonthlyCharges']:.0f}")

                # SHAP drivers for this customer
                try:
                    cust_for_shap = df_clean.loc[[idx], feature_cols]
                    sv_ai         = explainer(cust_for_shap)[0]
                    shap_drivers  = [
                        {'feature': feature_cols[i],
                         'direction': 'increases risk' if sv_ai.values[i] > 0 else 'reduces risk',
                         'impact': abs(sv_ai.values[i])}
                        for i in np.argsort(np.abs(sv_ai.values))[::-1][:6]
                    ]
                except Exception:
                    shap_drivers = [{'feature': 'Contract', 'direction': 'increases risk', 'impact': 0.3}]

                customer_dict = cust_raw.to_dict()
                customer_dict.update({
                    'Service_Bundle_Score': int(cust_clean.get('Service_Bundle_Score', 0))
                })

                with st.spinner("🤖 Claude is analysing this customer and crafting a retention strategy…"):
                    advice = get_retention_advice(
                        customer=customer_dict,
                        churn_prob=prob,
                        shap_drivers=shap_drivers,
                        api_key=api_key_input if api_key_input else None,
                    )

                st.markdown('<div class="ai-box">', unsafe_allow_html=True)
                st.markdown(advice)
                st.markdown('</div>', unsafe_allow_html=True)

    # Batch high-risk view
    st.markdown('<div class="section-header">🔥 Top High-Risk Customers for AI Review</div>', unsafe_allow_html=True)
    high_risk_df = df_raw[df_clean['Churn_Proba'] >= 0.70].copy()
    high_risk_df['Risk %'] = (df_clean.loc[high_risk_df.index, 'Churn_Proba'] * 100).round(1)
    display_hr = high_risk_df[['customerID', 'Contract', 'tenure', 'MonthlyCharges',
                                'InternetService', 'PaymentMethod', 'Risk %']].sort_values('Risk %', ascending=False)
    st.dataframe(display_hr.head(30), use_container_width=True, hide_index=True)
    st.caption(f"Showing top 30 of {len(display_hr):,} high-risk customers. Use any Customer ID above to generate AI advice.")


# ════════════════════════════════════════════════════════════════
# PAGE 7 — ROI CALCULATOR
# ════════════════════════════════════════════════════════════════

elif page == "💰 ROI Calculator":
    st.markdown("## 💰 Retention Campaign ROI Calculator")
    st.markdown("Model the financial return of a proactive retention campaign before you launch it.")

    col_in, col_out = st.columns([1, 1.3])

    with col_in:
        st.markdown("### Campaign Parameters")
        target_tier = st.selectbox("Target Customer Tier",
                                    ['High Risk (≥70%)', 'Medium Risk (40-70%)', 'All At-Risk (≥40%)'])
        campaign_cost = st.slider("Cost per Customer Outreach (₹)", 100, 5000, 500, 100)
        success_rate  = st.slider("Expected Retention Success Rate (%)", 5, 60, 30, 5)
        discount_offered = st.slider("Discount / Offer Value (₹/month)", 0, 500, 100, 10)

    if target_tier == 'High Risk (≥70%)':
        target_df = rar_df[rar_df['Churn_Probability'] >= 70]
    elif target_tier == 'Medium Risk (40-70%)':
        target_df = rar_df[(rar_df['Churn_Probability'] >= 40) & (rar_df['Churn_Probability'] < 70)]
    else:
        target_df = rar_df[rar_df['Churn_Probability'] >= 40]

    n_target      = len(target_df)
    avg_rar       = target_df['Revenue_at_Risk'].mean()
    roi_result    = retention_roi(
        n_customers=n_target,
        avg_rar_per_customer=avg_rar,
        campaign_cost_per_customer=campaign_cost,
        success_rate=success_rate / 100,
    )
    total_offer_cost = discount_offered * 12 * roi_result['customers_retained']
    net_after_offer  = roi_result['revenue_saved'] - roi_result['total_campaign_cost'] - total_offer_cost

    with col_out:
        st.markdown("### Campaign Results")

        r1, r2 = st.columns(2)
        r1.metric("Customers Targeted",  f"{roi_result['customers_targeted']:,}")
        r2.metric("Customers Retained",  f"{roi_result['customers_retained']:,}")

        r3, r4 = st.columns(2)
        r3.metric("Revenue Saved",       fmt_inr(roi_result['revenue_saved']))
        r4.metric("Campaign Cost",       fmt_inr(roi_result['total_campaign_cost']))

        r5, r6 = st.columns(2)
        r5.metric("Offer/Discount Cost", fmt_inr(total_offer_cost))
        r6.metric("Net ROI",             fmt_inr(net_after_offer),
                   delta=f"{roi_result['roi_percentage']:.0f}% return")

    # Visual ROI breakdown
    st.markdown('<div class="section-header">ROI Breakdown</div>', unsafe_allow_html=True)
    fig_roi = go.Figure(go.Waterfall(
        name='ROI Analysis', orientation='v',
        measure=['absolute', 'relative', 'relative', 'total'],
        x=['Revenue Saved', '- Campaign Cost', '- Offer Cost', 'Net Profit'],
        y=[roi_result['revenue_saved'], -roi_result['total_campaign_cost'],
           -total_offer_cost, net_after_offer],
        connector={'line': {'color': '#30363d'}},
        decreasing={'marker': {'color': '#e74c3c'}},
        increasing={'marker': {'color': '#2ecc71'}},
        totals={'marker':   {'color': '#58a6ff'}},
        text=[fmt_inr(v) for v in [roi_result['revenue_saved'], roi_result['total_campaign_cost'],
                                    total_offer_cost, net_after_offer]],
        textposition='outside',
    ))
    fig_roi.update_layout(
        template='plotly_dark', height=380,
        yaxis_title='Amount (₹)',
        font=dict(family='Inter'),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    )
    st.plotly_chart(fig_roi, use_container_width=True)

    # Sensitivity grid
    st.markdown('<div class="section-header">📊 ROI Sensitivity — Success Rate × Campaign Cost</div>', unsafe_allow_html=True)
    st.caption("How net ROI changes across different assumptions (₹ in Lakhs)")

    success_rates = [0.10, 0.20, 0.30, 0.40, 0.50]
    costs         = [200, 500, 1000, 2000, 3000]
    grid = []
    for sr in success_rates:
        row = []
        for c in costs:
            r = retention_roi(n_target, avg_rar, c, sr)
            row.append(round((r['net_roi']) / 100000, 1))
        grid.append(row)

    grid_df = pd.DataFrame(grid,
                            index=[f"{int(s*100)}% success" for s in success_rates],
                            columns=[f"₹{c}/cust" for c in costs])

    st.dataframe(
        grid_df.style
            .background_gradient(cmap='RdYlGn', axis=None)
            .format("{:.1f}L"),
        use_container_width=True,
    )
