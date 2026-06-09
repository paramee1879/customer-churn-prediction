from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# ─── Load Artifacts ───────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE, 'models/best_model.pkl'), 'rb') as f:
    best_model = pickle.load(f)
with open(os.path.join(BASE, 'models/scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)
with open(os.path.join(BASE, 'models/feature_names.pkl'), 'rb') as f:
    feature_names = pickle.load(f)
with open(os.path.join(BASE, 'models/all_models.pkl'), 'rb') as f:
    all_models = pickle.load(f)
with open(os.path.join(BASE, 'models/results.pkl'), 'rb') as f:
    model_results = pickle.load(f)

# Encoding maps (must match train_model.py LabelEncoder order)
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
    'PaymentMethod':    {'Bank transfer': 0, 'Credit card': 1, 'Electronic check': 2, 'Mailed check': 3},
}

NEEDS_SCALING = {'Logistic Regression', 'SVM'}

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html',
                           model_accuracies=model_results['accuracies'],
                           best_model=model_results['best'])

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data      = request.json
        model_key = data.get('model', model_results['best'])

        # Build feature vector in correct order
        row = []
        for feat in feature_names:
            val = data.get(feat)
            if val is None:
                return jsonify({'error': f'Missing field: {feat}'}), 400
            if feat in ENCODINGS:
                val = ENCODINGS[feat].get(str(val), 0)
            row.append(float(val))

        X = np.array([row])

        model = all_models.get(model_key, best_model)
        if model_key in NEEDS_SCALING:
            X = scaler.transform(X)

        pred       = model.predict(X)[0]
        prob       = model.predict_proba(X)[0]
        churn_prob = round(float(prob[1]) * 100, 1)

        # Risk level
        if churn_prob >= 70:
            risk = 'High'
        elif churn_prob >= 40:
            risk = 'Medium'
        else:
            risk = 'Low'

        # Key risk factors (simple rule-based for explainability)
        factors = []
        raw = data
        if raw.get('Contract') == 'Month-to-month':
            factors.append('Month-to-month contract increases churn risk')
        if float(raw.get('tenure', 99)) < 12:
            factors.append('Low tenure (< 12 months) — customer is new')
        if float(raw.get('MonthlyCharges', 0)) > 80:
            factors.append('High monthly charges may cause dissatisfaction')
        if raw.get('TechSupport') == 'No':
            factors.append('No tech support subscription')
        if raw.get('OnlineSecurity') == 'No':
            factors.append('No online security subscription')
        if raw.get('InternetService') == 'Fiber optic':
            factors.append('Fiber optic users churn more often')
        if not factors:
            factors.append('No major risk factors detected')

        return jsonify({
            'prediction':  int(pred),
            'label':       'Will Churn' if pred == 1 else 'Will Stay',
            'churn_prob':  churn_prob,
            'stay_prob':   round(100 - churn_prob, 1),
            'risk_level':  risk,
            'factors':     factors,
            'model_used':  model_key,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info')
def model_info():
    return jsonify({
        'accuracies': model_results['accuracies'],
        'best':       model_results['best'],
        'models':     list(all_models.keys()),
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
