# 🔮 Customer Churn Prediction System

A real-time **Machine Learning web application** that predicts whether a telecom customer will churn (leave) or stay, using multiple ML algorithms with a clean Flask + HTML/CSS/JS frontend.

---

## 🚀 Live Demo

Fill in a customer profile → get instant churn prediction with probability score, risk level, and key risk factors.

---

## 📁 Project Structure

```
customer_churn/
├── notebooks/
│   ├── 01.data_exploration.ipynb
│   ├── 02.model_building.ipynb
│   └── 03.prediction_pipeline.ipynb
├── data/
│   └── customer_data.csv
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── all_models.pkl
│   └── results.pkl
├── static/
│   ├── css/style.css
│   └── js/main.js
├── templates/
│   └── index.html
├── app.py              ← Flask backend
├── train_model.py      ← Model training script
├── helper.py           ← Utility functions
├── logger.py           ← Logging module
├── requirements.txt
└── README.md
```

---

## 🧠 ML Models Used

| Model | Description |
|---|---|
| Logistic Regression | Baseline linear classifier |
| Random Forest | Ensemble of decision trees |
| SVM | Support Vector Machine |
| Gradient Boosting | Boosted ensemble (best performer) |

---

## 📊 Features Used (15 Total)

- **Demographics**: Gender, Senior Citizen, Partner, Dependents  
- **Services**: Phone, Multiple Lines, Internet, Online Security, Tech Support  
- **Contract**: Contract type, Paperless Billing, Payment Method  
- **Charges**: Monthly Charges, Total Charges, Tenure  

---

## ⚙️ Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction
cd customer-churn-prediction

# 2. Create virtual environment
python -m venv env
source env/bin/activate      # Windows: env\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the models
python train_model.py

# 5. Run the Flask app
python app.py

# 6. Open browser
# http://localhost:5000
```

---

## 🛠️ Tech Stack

- **Language**: Python 3.10+
- **ML**: scikit-learn
- **Backend**: Flask
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **Data**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn

---

## 📸 Features

- ✅ Real-time churn prediction with probability score
- ✅ 4 ML models compared — best model auto-selected
- ✅ Churn gauge meter visualization
- ✅ Key risk factors explanation
- ✅ Live prediction history tracker
- ✅ Switchable ML model selector in UI
- ✅ Logging system (logs.log)

---

## 👤 Author

**Your Name**  
Machine Learning Developer | Built with Python & scikit-learn

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/YOUR_PROFILE)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/YOUR_USERNAME)

---

## 📌 Tags

`#MachineLearning` `#Python` `#Flask` `#DataScience` `#ChurnPrediction` `#NLP` `#sklearn`
