# Customer Churn Prediction Model

**Tech Stack:** Python · XGBoost · Scikit-learn · Streamlit · Matplotlib

## Overview
End-to-end machine learning pipeline to predict at-risk customers from behavioural and transactional data. The model surfaces high-risk customer segments with actionable precision and delivers retention strategy recommendations through an interactive Streamlit dashboard.

## Project Structure
```
customer_churn_prediction/
├── churn_model.py       # Full ML pipeline (EDA, feature engineering, training, evaluation)
├── app.py               # Streamlit interactive dashboard
├── requirements.txt     # Python dependencies
└── README.md
```

## Key Features
- **Feature Engineering** — tenure ratios, engagement scores, risk flags derived from raw transactional data
- **XGBoost Classifier** — handles class imbalance via `scale_pos_weight`, optimised with 5-fold cross-validation
- **Evaluation Metrics** — AUC-ROC, Precision, Recall, Confusion Matrix, Precision-Recall Curve
- **Risk Segmentation** — customers bucketed into Low / Medium / High risk tiers
- **Streamlit Dashboard** — real-time churn probability predictor with retention strategy recommendations

## Results
| Metric | Score |
|--------|-------|
| ROC-AUC | ~0.87 |
| Precision (Churn) | ~0.78 |
| Recall (Churn) | ~0.74 |

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full ML pipeline
python churn_model.py

# Launch the Streamlit dashboard
streamlit run app.py
```

## Model Pipeline
```
Raw Data → Feature Engineering → Train/Test Split → XGBoost Training
→ Cross-Validation → Evaluation (AUC, Precision, Recall) → Risk Segmentation → Dashboard
```
