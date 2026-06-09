import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

# ─── Generate Synthetic Telecom Dataset ──────────────────────────────────────
np.random.seed(42)
n = 1000

data = {
    'gender':            np.random.choice(['Male', 'Female'], n),
    'SeniorCitizen':     np.random.choice([0, 1], n, p=[0.84, 0.16]),
    'Partner':           np.random.choice(['Yes', 'No'], n),
    'Dependents':        np.random.choice(['Yes', 'No'], n, p=[0.3, 0.7]),
    'tenure':            np.random.randint(0, 72, n),
    'PhoneService':      np.random.choice(['Yes', 'No'], n, p=[0.9, 0.1]),
    'MultipleLines':     np.random.choice(['Yes', 'No', 'No phone service'], n),
    'InternetService':   np.random.choice(['DSL', 'Fiber optic', 'No'], n),
    'OnlineSecurity':    np.random.choice(['Yes', 'No', 'No internet service'], n),
    'TechSupport':       np.random.choice(['Yes', 'No', 'No internet service'], n),
    'Contract':          np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.55, 0.25, 0.20]),
    'PaperlessBilling':  np.random.choice(['Yes', 'No'], n, p=[0.6, 0.4]),
    'PaymentMethod':     np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n),
    'MonthlyCharges':    np.round(np.random.uniform(20, 120, n), 2),
    'TotalCharges':      np.round(np.random.uniform(20, 8000, n), 2),
}

# Build churn label with realistic logic
churn_prob = (
    0.05
    + (data['Contract'] == 'Month-to-month').astype(float) * 0.25
    + (data['InternetService'] == 'Fiber optic').astype(float) * 0.15
    + (np.array(data['tenure']) < 12).astype(float) * 0.20
    + (np.array(data['MonthlyCharges']) > 80).astype(float) * 0.10
    + (data['TechSupport'] == 'No').astype(float) * 0.08
    + (data['OnlineSecurity'] == 'No').astype(float) * 0.08
)
churn_prob = np.clip(churn_prob, 0, 1)
data['Churn'] = (np.random.rand(n) < churn_prob).astype(int)

df = pd.DataFrame(data)
df.to_csv('data/customer_data.csv', index=False)
print(f"Dataset created: {len(df)} rows | Churn rate: {df['Churn'].mean()*100:.1f}%")

# ─── Preprocessing ────────────────────────────────────────────────────────────
le = LabelEncoder()
cat_cols = ['gender','Partner','Dependents','PhoneService','MultipleLines',
            'InternetService','OnlineSecurity','TechSupport','Contract',
            'PaperlessBilling','PaymentMethod']

df_enc = df.copy()
for col in cat_cols:
    df_enc[col] = le.fit_transform(df_enc[col])

X = df_enc.drop('Churn', axis=1)
y = df_enc['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─── Train Models ─────────────────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM':                 SVC(probability=True, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}
best_acc = 0
best_model_name = ''

print("\n── Model Results ──────────────────────────────────")
for name, model in models.items():
    X_tr = X_train_sc if name in ['Logistic Regression', 'SVM'] else X_train
    X_te = X_test_sc  if name in ['Logistic Regression', 'SVM'] else X_test
    model.fit(X_tr, y_train)
    preds = model.predict(X_te)
    acc   = accuracy_score(y_test, preds)
    results[name] = {'accuracy': round(acc * 100, 2), 'model': model}
    print(f"  {name:<25} Accuracy: {acc*100:.2f}%")
    if acc > best_acc:
        best_acc = acc
        best_model_name = name

print(f"\n  Best model: {best_model_name} ({best_acc*100:.2f}%)")

# ─── Save Artifacts ───────────────────────────────────────────────────────────
os.makedirs('models', exist_ok=True)

best_model = results[best_model_name]['model']
with open('models/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('models/feature_names.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

# Save all models
all_models = {name: res['model'] for name, res in results.items()}
with open('models/all_models.pkl', 'wb') as f:
    pickle.dump(all_models, f)

# Save accuracy results
acc_results = {name: res['accuracy'] for name, res in results.items()}
with open('models/results.pkl', 'wb') as f:
    pickle.dump({'accuracies': acc_results, 'best': best_model_name}, f)

print("\nAll models saved to /models/")
print("Training complete!")
