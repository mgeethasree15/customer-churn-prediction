"""
Customer Churn Prediction - Streamlit Dashboard
Author: Geethasree Manikonda
Description: Interactive dashboard visualizing churn probability by customer
             segment in real time, with retention strategy recommendations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide"
)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

@st.cache_data
def generate_data(n=1000, seed=42):
    np.random.seed(seed)
    df = pd.DataFrame({
        "customer_id":      np.arange(1, n + 1),
        "tenure_months":    np.random.randint(1, 72, n),
        "monthly_charges":  np.round(np.random.uniform(20, 120, n), 2),
        "total_charges":    np.round(np.random.uniform(100, 8000, n), 2),
        "num_products":     np.random.randint(1, 6, n),
        "support_calls":    np.random.randint(0, 10, n),
        "login_frequency":  np.random.randint(1, 30, n),
        "avg_session_mins": np.round(np.random.uniform(5, 60, n), 1),
        "payment_delays":   np.random.randint(0, 5, n),
        "contract_type":    np.random.choice(["Month-to-Month", "One Year", "Two Year"], n),
        "internet_service": np.random.choice(["DSL", "Fiber", "No"], n),
        "gender":           np.random.choice(["Male", "Female"], n),
        "senior_citizen":   np.random.choice([0, 1], n, p=[0.85, 0.15]),
    })
    churn_prob = (
        0.3 * (df["tenure_months"] < 12).astype(int)
        + 0.2 * (df["payment_delays"] > 2).astype(int)
        + 0.2 * (df["contract_type"] == "Month-to-Month").astype(int)
        + 0.1 * (df["support_calls"] > 5).astype(int)
        + 0.1 * (df["monthly_charges"] > 80).astype(int)
        + np.random.uniform(0, 0.1, n)
    )
    df["churn"] = (churn_prob > 0.4).astype(int)
    return df


@st.cache_resource
def train_model(df):
    dfc = df.copy()
    le = LabelEncoder()
    for col in ["contract_type", "internet_service", "gender"]:
        dfc[col] = le.fit_transform(dfc[col].astype(str))
    dfc["charge_per_month_ratio"] = dfc["total_charges"] / (dfc["tenure_months"] + 1)
    dfc["support_per_tenure"]     = dfc["support_calls"] / (dfc["tenure_months"] + 1)
    dfc["engagement_score"]       = dfc["login_frequency"] * dfc["avg_session_mins"]
    dfc["high_payment_risk"]      = (dfc["payment_delays"] > 2).astype(int)
    dfc["short_tenure"]           = (dfc["tenure_months"] < 12).astype(int)

    X = dfc.drop(columns=["customer_id", "churn"])
    y = dfc["churn"]
    model = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                               use_label_encoder=False, eval_metric="auc",
                               random_state=42, n_jobs=-1)
    model.fit(X, y, verbose=False)
    return model, X.columns.tolist()


def predict_churn(df, model, feature_cols):
    dfc = df.copy()
    le = LabelEncoder()
    for col in ["contract_type", "internet_service", "gender"]:
        dfc[col] = le.fit_transform(dfc[col].astype(str))
    dfc["charge_per_month_ratio"] = dfc["total_charges"] / (dfc["tenure_months"] + 1)
    dfc["support_per_tenure"]     = dfc["support_calls"] / (dfc["tenure_months"] + 1)
    dfc["engagement_score"]       = dfc["login_frequency"] * dfc["avg_session_mins"]
    dfc["high_payment_risk"]      = (dfc["payment_delays"] > 2).astype(int)
    dfc["short_tenure"]           = (dfc["tenure_months"] < 12).astype(int)
    probs = model.predict_proba(dfc[feature_cols])[:, 1]
    return probs


def get_retention_strategy(prob):
    if prob >= 0.6:
        return ("🔴 High Risk", [
            "Offer a loyalty discount or upgrade incentive immediately",
            "Assign dedicated customer success manager",
            "Proactively reach out within 24 hours",
            "Offer contract upgrade with reduced rate",
        ])
    elif prob >= 0.3:
        return ("🟡 Medium Risk", [
            "Send personalised engagement email with product tips",
            "Offer a mid-cycle check-in call",
            "Highlight underused features to increase engagement",
        ])
    else:
        return ("🟢 Low Risk", [
            "Continue standard engagement cadence",
            "Enroll in referral or rewards programme",
            "Monitor for any sudden usage drops",
        ])


# ─────────────────────────────────────────────
# DASHBOARD LAYOUT
# ─────────────────────────────────────────────

st.title("📉 Customer Churn Prediction Dashboard")
st.markdown("Predicting at-risk customers using XGBoost · Scikit-learn · Feature Engineering")

df = generate_data()
model, feature_cols = train_model(df)
df["churn_probability"] = predict_churn(df, model, feature_cols)
df["risk_segment"] = pd.cut(
    df["churn_probability"],
    bins=[0, 0.3, 0.6, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)

# ── KPI Row ──
st.markdown("### 📊 Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers",  f"{len(df):,}")
col2.metric("High Risk",        f"{(df['risk_segment'] == 'High Risk').sum():,}",
            delta=f"{(df['risk_segment'] == 'High Risk').mean():.1%} of base")
col3.metric("Medium Risk",      f"{(df['risk_segment'] == 'Medium Risk').sum():,}")
col4.metric("Avg Churn Prob",   f"{df['churn_probability'].mean():.2%}")

st.divider()

# ── Charts Row ──
col_a, col_b = st.columns(2)

with col_a:
    st.markdown("#### Churn Probability by Segment")
    seg_counts = df["risk_segment"].value_counts().reindex(["High Risk", "Medium Risk", "Low Risk"])
    colors = ["#E24B4A", "#EF9F27", "#2d9e75"]
    fig, ax = plt.subplots(figsize=(5, 3))
    bars = ax.barh(seg_counts.index, seg_counts.values, color=colors)
    ax.set_xlabel("Number of Customers")
    for bar, val in zip(bars, seg_counts.values):
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col_b:
    st.markdown("#### Churn Probability Distribution")
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(df["churn_probability"], bins=30, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(0.3, color="#EF9F27", linestyle="--", label="Medium threshold (0.3)")
    ax.axvline(0.6, color="#E24B4A", linestyle="--", label="High threshold (0.6)")
    ax.set_xlabel("Churn Probability")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

st.divider()

# ── Individual Customer Predictor ──
st.markdown("### 🔍 Individual Customer Risk Predictor")
st.markdown("Adjust the sliders to assess any customer's churn risk in real time.")

c1, c2, c3 = st.columns(3)
with c1:
    tenure         = st.slider("Tenure (months)",     1, 72, 12)
    monthly        = st.slider("Monthly Charges ($)",  20, 120, 65)
    num_products   = st.slider("Number of Products",   1, 5, 2)
with c2:
    support_calls  = st.slider("Support Calls",        0, 10, 2)
    login_freq     = st.slider("Login Frequency/mo",   1, 30, 10)
    session_mins   = st.slider("Avg Session (mins)",   5, 60, 20)
with c3:
    payment_delays = st.slider("Payment Delays",       0, 5, 0)
    contract       = st.selectbox("Contract Type",     ["Month-to-Month", "One Year", "Two Year"])
    internet       = st.selectbox("Internet Service",  ["DSL", "Fiber", "No"])

sample = pd.DataFrame([{
    "customer_id": 0, "tenure_months": tenure, "monthly_charges": monthly,
    "total_charges": monthly * tenure, "num_products": num_products,
    "support_calls": support_calls, "login_frequency": login_freq,
    "avg_session_mins": session_mins, "payment_delays": payment_delays,
    "contract_type": contract, "internet_service": internet,
    "gender": "Male", "senior_citizen": 0,
}])
prob = predict_churn(sample, model, feature_cols)[0]
segment, strategies = get_retention_strategy(prob)

res1, res2 = st.columns([1, 2])
with res1:
    st.metric("Churn Probability", f"{prob:.1%}", delta=segment)
    fig, ax = plt.subplots(figsize=(3, 1.5))
    ax.barh(["Risk"], [prob], color="#E24B4A" if prob >= 0.6 else "#EF9F27" if prob >= 0.3 else "#2d9e75")
    ax.barh(["Risk"], [1 - prob], left=[prob], color="#e8e8e8")
    ax.set_xlim(0, 1)
    ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with res2:
    st.markdown("**Retention Strategy Recommendations**")
    for s in strategies:
        st.markdown(f"- {s}")

st.divider()

# ── High Risk Table ──
st.markdown("### 🚨 High Risk Customers")
high_risk = df[df["risk_segment"] == "High Risk"].sort_values("churn_probability", ascending=False)
st.dataframe(
    high_risk[["customer_id", "tenure_months", "monthly_charges",
               "support_calls", "payment_delays", "churn_probability", "risk_segment"]]
    .head(20)
    .style.format({"churn_probability": "{:.1%}"}),
    use_container_width=True
)
