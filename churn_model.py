"""
Customer Churn Prediction Model
Author: Geethasree Manikonda
Description: End-to-end ML pipeline using XGBoost and Scikit-learn to predict
             at-risk customers from behavioural and transactional data.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_recall_curve, roc_curve
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset from CSV."""
    df = pd.read_csv(filepath)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def generate_sample_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic customer churn dataset for demonstration."""
    np.random.seed(seed)
    df = pd.DataFrame({
        "customer_id":        np.arange(1, n + 1),
        "tenure_months":      np.random.randint(1, 72, n),
        "monthly_charges":    np.round(np.random.uniform(20, 120, n), 2),
        "total_charges":      np.round(np.random.uniform(100, 8000, n), 2),
        "num_products":       np.random.randint(1, 6, n),
        "support_calls":      np.random.randint(0, 10, n),
        "login_frequency":    np.random.randint(1, 30, n),
        "avg_session_mins":   np.round(np.random.uniform(5, 60, n), 1),
        "payment_delays":     np.random.randint(0, 5, n),
        "contract_type":      np.random.choice(["Month-to-Month", "One Year", "Two Year"], n),
        "internet_service":   np.random.choice(["DSL", "Fiber", "No"], n),
        "gender":             np.random.choice(["Male", "Female"], n),
        "senior_citizen":     np.random.choice([0, 1], n, p=[0.85, 0.15]),
    })
    # Simulate churn based on risk factors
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


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Create meaningful features from raw customer data."""
    df = df.copy()

    # Interaction features
    df["charge_per_month_ratio"] = df["total_charges"] / (df["tenure_months"] + 1)
    df["support_per_tenure"]     = df["support_calls"] / (df["tenure_months"] + 1)
    df["engagement_score"]       = df["login_frequency"] * df["avg_session_mins"]
    df["products_per_tenure"]    = df["num_products"] / (df["tenure_months"] + 1)

    # Risk flags
    df["high_payment_risk"]  = (df["payment_delays"] > 2).astype(int)
    df["low_engagement"]     = (df["login_frequency"] < 5).astype(int)
    df["short_tenure"]       = (df["tenure_months"] < 12).astype(int)
    df["high_support_usage"] = (df["support_calls"] > 5).astype(int)

    # Encode categoricals
    le = LabelEncoder()
    for col in ["contract_type", "internet_service", "gender"]:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    print(f"Feature engineering complete. Total features: {df.shape[1]}")
    return df


# ─────────────────────────────────────────────
# 3. MODEL TRAINING
# ─────────────────────────────────────────────

def train_model(X_train, y_train):
    """Train XGBoost classifier with optimised hyperparameters."""
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        use_label_encoder=False,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        verbose=False,
    )
    return model


# ─────────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(model, X_test, y_test):
    """Evaluate model across AUC, Precision, and Recall metrics."""
    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_pred_prob)
    print("\n" + "=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)
    print(f"ROC-AUC Score : {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))

    return y_pred, y_pred_prob


def plot_results(model, X_test, y_test, y_pred_prob, feature_names):
    """Generate evaluation plots."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    auc = roc_auc_score(y_test, y_pred_prob)
    axes[0].plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
    axes[1].plot(recall, precision, color="coral", lw=2)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")

    # Feature Importance
    importance = pd.Series(model.feature_importances_, index=feature_names)
    importance.nlargest(15).plot(kind="barh", ax=axes[2], color="steelblue")
    axes[2].set_title("Top 15 Feature Importances")
    axes[2].invert_yaxis()

    plt.tight_layout()
    plt.savefig("churn_model_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved: churn_model_results.png")


# ─────────────────────────────────────────────
# 5. CHURN RISK SEGMENTATION
# ─────────────────────────────────────────────

def segment_customers(df, churn_probs):
    """Segment customers into risk tiers based on predicted churn probability."""
    df = df.copy()
    df["churn_probability"] = churn_probs
    df["risk_segment"] = pd.cut(
        df["churn_probability"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )
    summary = df.groupby("risk_segment", observed=True).agg(
        customer_count=("customer_id", "count"),
        avg_churn_prob=("churn_probability", "mean"),
        avg_monthly_charges=("monthly_charges", "mean"),
    ).reset_index()
    print("\nCustomer Risk Segmentation:")
    print(summary.to_string(index=False))
    return df


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    print("=" * 50)
    print("CUSTOMER CHURN PREDICTION PIPELINE")
    print("=" * 50)

    # Load data (use generate_sample_data() if no CSV available)
    df = generate_sample_data(n=5000)

    # Feature engineering
    df = feature_engineering(df)

    # Prepare features
    drop_cols = ["customer_id", "churn"]
    X = df.drop(columns=drop_cols)
    y = df["churn"]
    feature_names = X.columns.tolist()

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    print(f"Churn rate (train): {y_train.mean():.2%}")

    # Cross-validation
    model = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                               use_label_encoder=False, eval_metric="auc",
                               random_state=42, n_jobs=-1)
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    print(f"\nCross-Validation AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Train final model
    model = train_model(X_train, y_train)

    # Evaluate
    y_pred, y_pred_prob = evaluate_model(model, X_test, y_test)

    # Plot results
    plot_results(model, X_test, y_test, y_pred_prob, feature_names)

    # Segment customers
    segment_customers(df, model.predict_proba(X)[:, 1])

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
