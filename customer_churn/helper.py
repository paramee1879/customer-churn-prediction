"""
helper.py — Utility functions for the Customer Churn Predictor
"""
import numpy as np
import pandas as pd

ENCODINGS = {
    'gender':           {'Female': 0, 'Male': 1},
    'Partner':          {'No': 0, 'Yes': 1},
    'Dependents':       {'No': 0, 'Yes': 1},
    'PhoneService':     {'No': 0, 'Yes': 1},
    'MultipleLines':    {'No': 0, 'No phone service': 1, 'Yes': 2},
    'InternetService':  {'DSL': 0, 'Fiber optic': 1, 'No': 2},
    'OnlineSecurity':   {'No': 0, 'No internet service': 1, 'Yes': 2},
    'TechSupport':      {'No': 0, 'No internet service': 1, 'Yes': 2},
    'Contract':         {'Month-to-month': 0, 'One year': 1, 'Two year': 2},
    'PaperlessBilling': {'No': 0, 'Yes': 1},
    'PaymentMethod':    {'Bank transfer': 0, 'Credit card': 1,
                         'Electronic check': 2, 'Mailed check': 3},
}

def encode_input(data: dict, feature_names: list) -> np.ndarray:
    """Encode a raw input dict into a numpy feature vector."""
    row = []
    for feat in feature_names:
        val = data.get(feat, 0)
        if feat in ENCODINGS:
            val = ENCODINGS[feat].get(str(val), 0)
        row.append(float(val))
    return np.array([row])


def get_risk_factors(data: dict) -> list:
    """Return human-readable churn risk factors for the input."""
    factors = []
    if data.get('Contract') == 'Month-to-month':
        factors.append('Month-to-month contract — highest churn risk')
    if float(data.get('tenure', 99)) < 12:
        factors.append('Tenure under 12 months — customer is relatively new')
    if float(data.get('MonthlyCharges', 0)) > 80:
        factors.append('High monthly charges (> $80)')
    if data.get('TechSupport') == 'No':
        factors.append('No tech support subscription')
    if data.get('OnlineSecurity') == 'No':
        factors.append('No online security subscription')
    if data.get('InternetService') == 'Fiber optic':
        factors.append('Fiber optic users have higher average churn')
    if data.get('PaymentMethod') == 'Electronic check':
        factors.append('Electronic check payers churn more often')
    if not factors:
        factors.append('No major risk factors detected — low churn risk')
    return factors


def risk_level(prob: float) -> str:
    """Map churn probability (0-100) to a risk label."""
    if prob >= 70:
        return 'High'
    elif prob >= 40:
        return 'Medium'
    return 'Low'


def summarize_dataset(path: str = 'data/customer_data.csv') -> dict:
    """Return basic dataset statistics."""
    df = pd.read_csv(path)
    return {
        'total':      len(df),
        'churned':    int(df['Churn'].sum()),
        'retained':   int((df['Churn'] == 0).sum()),
        'churn_rate': round(df['Churn'].mean() * 100, 1),
        'avg_tenure': round(df['tenure'].mean(), 1),
        'avg_monthly': round(df['MonthlyCharges'].mean(), 2),
    }
