# 💳 Credit Scoring Dashboard using Machine Learning

## Overview

A machine learning-powered Credit Scoring Dashboard that predicts customer creditworthiness using the German Credit Dataset and a Random Forest Classifier.

The application provides an interactive Streamlit dashboard for evaluating credit risk, generating credit scores, and visualizing prediction confidence.

---

## Features

* Creditworthiness Prediction
* Credit Score Generation (300–900 Scale)
* Approval Probability Estimation
* Risk Classification (Low / Medium / High)
* Interactive Streamlit Dashboard
* Demo Customer Profiles
* Random Customer Generation
* Feature Importance Visualization

---

## Tech Stack

* Python
* Pandas
* Scikit-Learn
* Random Forest Classifier
* Streamlit
* Joblib

---

## Dataset

German Credit Dataset

Features:

* Credit Amount
* Loan Duration
* Age
* Savings Status
* Employment Duration
* Credit History
* Property Information
* Existing Credits
* And more...

Target Variable:

* Good Credit (1)
* Bad Credit (0)

---

## Model Performance

| Metric    | Score |
| --------- | ----- |
| Accuracy  | 81.5% |
| Precision | 81.2% |
| Recall    | 95.7% |
| F1 Score  | 87.9% |
| ROC-AUC   | 83.5% |

---

## Top Important Features

1. Credit Amount (hoehe)
2. Checking Account Status (laufkont)
3. Loan Duration (laufzeit)
4. Age (alter)
5. Credit History (moral)

---

## Installation

```bash
git clone https://github.com/aavati-sivasankar/Credit-Scoring-Dashboard.git

cd Credit-Scoring-Dashboard

pip install -r requirements.txt
```

Run:

```bash
streamlit run app.py
```

---

## Dashboard Preview

Add screenshots in the screenshots folder and reference them here.

---

## Author

Sivasankar Aavati

B.Tech Computer Science & Engineering

SASTRA University
