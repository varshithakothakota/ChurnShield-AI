"""
ChurnShield AI — Core ML Pipeline
Handles data loading, preprocessing, clustering, model training, and SHAP explainability.
"""

import pandas as pd
import numpy as np
import requests
import os
import warnings
from io import StringIO
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, classification_report,
    confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
import shap
import joblib

# ─────────────────────────────────────────────
# 1.  DATA LOADING
# ─────────────────────────────────────────────
TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d"
    "/master/data/Telco-Customer-Churn.csv"
)

def load_data(cache_path="data/raw/telco_churn.csv"):
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    try:
        resp = requests.get(TELCO_URL, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))
        df.to_csv(cache_path, index=False)
        return df
    except Exception:
        df = _generate_synthetic(seed=42)
        df.to_csv(cache_path, index=False)
        return df


def _generate_synthetic(n=7043, seed=42):
    """Realistic Telco-like dataset as fallback."""
    rng = np.random.default_rng(seed)

    gender          = rng.choice(['Male', 'Female'], n)
    senior          = rng.choice([0, 1], n, p=[0.84, 0.16])
    partner         = rng.choice(['Yes', 'No'], n, p=[0.48, 0.52])
    dependents      = rng.choice(['Yes', 'No'], n, p=[0.30, 0.70])

    # Bimodal tenure: churners leave early, loyalists stay long
    t1 = rng.exponential(5, n // 2).clip(1, 12).astype(int)
    t2 = rng.normal(50, 15, n - n // 2).clip(13, 72).astype(int)
    tenure = np.concatenate([t1, t2])
    rng.shuffle(tenure)

    phone          = rng.choice(['Yes', 'No'], n, p=[0.90, 0.10])
    multi_lines    = np.where(phone == 'No', 'No phone service',
                               rng.choice(['Yes', 'No'], n, p=[0.42, 0.58]))
    internet       = rng.choice(['DSL', 'Fiber optic', 'No'], n, p=[0.34, 0.44, 0.22])

    def inet_feat(p=0.35):
        return np.where(internet == 'No', 'No internet service',
                        rng.choice(['Yes', 'No'], n, p=[p, 1 - p]))

    contract       = rng.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.55, 0.21, 0.24])
    paperless      = rng.choice(['Yes', 'No'], n, p=[0.59, 0.41])
    payment        = rng.choice(
        ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
        n, p=[0.34, 0.23, 0.22, 0.21])

    base = 20 + (internet == 'Fiber optic') * 30 + (internet == 'DSL') * 15
    online_sec  = inet_feat(0.29)
    online_bak  = inet_feat(0.34)
    dev_prot    = inet_feat(0.34)
    tech_sup    = inet_feat(0.29)
    stream_tv   = inet_feat(0.38)
    stream_mov  = inet_feat(0.39)

    extras = (
        (multi_lines == 'Yes') * 10 + (online_sec == 'Yes') * 6 +
        (online_bak == 'Yes') * 6 + (dev_prot == 'Yes') * 6 +
        (tech_sup == 'Yes') * 6 + (stream_tv == 'Yes') * 8 +
        (stream_mov == 'Yes') * 8
    )
    monthly = (base + extras + rng.normal(0, 3, n)).clip(18, 120).round(2)
    total   = (monthly * tenure + rng.normal(0, 50, n)).clip(18).round(2)

    logit = (
        -2.5
        + (contract == 'Month-to-month') * 1.9
        + (contract == 'One year') * 0.6
        - tenure * 0.045
        + (internet == 'Fiber optic') * 0.65
        + (payment == 'Electronic check') * 0.55
        + monthly * 0.018
        - (online_sec == 'Yes') * 0.55
        - (tech_sup == 'Yes') * 0.45
        + senior * 0.35
        + rng.normal(0, 0.5, n)
    )
    prob  = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n) < prob).astype(int)

    return pd.DataFrame({
        'customerID':       [f'CUST-{i:06d}' for i in range(1, n + 1)],
        'gender':           gender, 'SeniorCitizen': senior,
        'Partner':          partner, 'Dependents': dependents,
        'tenure':           tenure, 'PhoneService': phone,
        'MultipleLines':    multi_lines, 'InternetService': internet,
        'OnlineSecurity':   online_sec, 'OnlineBackup': online_bak,
        'DeviceProtection': dev_prot, 'TechSupport': tech_sup,
        'StreamingTV':      stream_tv, 'StreamingMovies': stream_mov,
        'Contract':         contract, 'PaperlessBilling': paperless,
        'PaymentMethod':    payment, 'MonthlyCharges': monthly,
        'TotalCharges':     total, 'Churn': np.where(churn == 1, 'Yes', 'No'),
    })


# ─────────────────────────────────────────────
# 2.  PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """Clean, encode, and engineer features. Returns (X, y, df_clean, encoders)."""
    df = df.copy()

    # Fix TotalCharges
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    # Target
    df['Churn_Binary'] = (df['Churn'] == 'Yes').astype(int)

    # ── Feature Engineering ──────────────────
    df['Revenue_per_Month_per_Service'] = (
        df['MonthlyCharges'] /
        (df[['PhoneService', 'OnlineSecurity', 'OnlineBackup',
              'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']]
           .apply(lambda c: (c == 'Yes').astype(int)).sum(axis=1) + 1)
    )

    contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
    df['Contract_Loyalty_Score'] = df['tenure'] * df['Contract'].map(contract_map)

    service_cols = ['PhoneService', 'MultipleLines', 'OnlineSecurity',
                    'OnlineBackup', 'DeviceProtection', 'TechSupport',
                    'StreamingTV', 'StreamingMovies']
    df['Service_Bundle_Score'] = df[service_cols].apply(
        lambda r: (r == 'Yes').sum(), axis=1
    )

    df['Avg_Monthly_Spend']    = df['TotalCharges'] / (df['tenure'] + 1)
    df['High_Value_Customer']  = (df['MonthlyCharges'] > df['MonthlyCharges'].quantile(0.75)).astype(int)
    df['Long_Tenure']          = (df['tenure'] > 24).astype(int)
    df['New_Customer']         = (df['tenure'] <= 6).astype(int)

    # ── Encoding ─────────────────────────────
    binary_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
    for col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
        df[col] = df[col].map(binary_map)

    # Multi-category encoding
    le_dict = {}
    cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                'Contract', 'PaymentMethod']
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    feature_cols = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
        'MonthlyCharges', 'TotalCharges',
        'Revenue_per_Month_per_Service', 'Contract_Loyalty_Score',
        'Service_Bundle_Score', 'Avg_Monthly_Spend',
        'High_Value_Customer', 'Long_Tenure', 'New_Customer',
    ]

    X = df[feature_cols]
    y = df['Churn_Binary']
    return X, y, df, le_dict, feature_cols


# ─────────────────────────────────────────────
# 3.  CUSTOMER PERSONA CLUSTERING
# ─────────────────────────────────────────────

PERSONA_NAMES = {
    0: ('💰 High-Value Power Users',     '#e74c3c'),
    1: ('📱 Budget-Conscious Basics',    '#3498db'),
    2: ('🏆 Loyal Long-Termers',         '#2ecc71'),
    3: ('🆕 New & Exploring',            '#f39c12'),
    4: ('⚡ Digital-First Millennials',  '#9b59b6'),
}

def assign_personas(df_clean: pd.DataFrame, n_clusters=5, seed=42):
    cluster_feats = ['MonthlyCharges', 'tenure', 'Service_Bundle_Score',
                     'TotalCharges', 'SeniorCitizen']
    X_c = df_clean[cluster_feats].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_c)

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(X_scaled)

    # Re-order clusters by MonthlyCharges (deterministic labelling)
    centers = km.cluster_centers_
    order   = np.argsort(centers[:, 0])[::-1]          # desc monthly charges
    remap   = {old: new for new, old in enumerate(order)}
    labels  = np.array([remap[l] for l in labels])

    return labels, km, scaler


# ─────────────────────────────────────────────
# 4.  MODEL TRAINING
# ─────────────────────────────────────────────

def train_models(X, y, seed=42):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    # Handle class imbalance
    sm = SMOTE(random_state=seed)
    X_res, y_res = sm.fit_resample(X_tr, y_tr)

    scaler = StandardScaler()
    X_res_s = scaler.fit_transform(X_res)
    X_te_s  = scaler.transform(X_te)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=seed, C=0.5),
        'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=10, random_state=seed),
        'XGBoost':             xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                                  use_label_encoder=False, eval_metric='logloss',
                                                  random_state=seed),
        'LightGBM':            lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                                   random_state=seed, verbose=-1),
    }

    results = {}
    trained = {}

    for name, mdl in models.items():
        if name == 'Logistic Regression':
            mdl.fit(X_res_s, y_res)
            y_pred  = mdl.predict(X_te_s)
            y_proba = mdl.predict_proba(X_te_s)[:, 1]
        else:
            mdl.fit(X_res, y_res)
            y_pred  = mdl.predict(X_te)
            y_proba = mdl.predict_proba(X_te)[:, 1]

        results[name] = {
            'Accuracy':  round(accuracy_score(y_te, y_pred) * 100, 2),
            'Precision': round(precision_score(y_te, y_pred) * 100, 2),
            'Recall':    round(recall_score(y_te, y_pred) * 100, 2),
            'F1 Score':  round(f1_score(y_te, y_pred) * 100, 2),
            'ROC-AUC':   round(roc_auc_score(y_te, y_proba) * 100, 2),
        }
        trained[name] = mdl

    best_name = max(results, key=lambda k: results[k]['ROC-AUC'])
    return trained, results, best_name, scaler, X_tr, X_te, y_tr, y_te


# ─────────────────────────────────────────────
# 5.  SHAP EXPLAINABILITY
# ─────────────────────────────────────────────

def build_shap_explainer(model, X_sample, model_name='XGBoost'):
    if model_name in ('XGBoost', 'LightGBM', 'Random Forest'):
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_sample)
    shap_values = explainer(X_sample)
    return explainer, shap_values


def get_customer_shap(explainer, customer_row_df, model_name='XGBoost'):
    sv = explainer(customer_row_df)
    return sv


# ─────────────────────────────────────────────
# 6.  PREDICT SINGLE CUSTOMER
# ─────────────────────────────────────────────

def predict_customer(model, scaler, customer_df, model_name, feature_cols):
    """Returns churn probability for one customer."""
    X = customer_df[feature_cols]
    if model_name == 'Logistic Regression':
        X = scaler.transform(X)
    prob = model.predict_proba(X)[0, 1]
    return round(prob * 100, 1)
