import streamlit as st
import pandas as pd
import joblib
import random

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Credit Scoring Dashboard",
    page_icon="💳",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("models/credit_model.pkl")

# -----------------------------
# Feature Names
# -----------------------------
FEATURES = [
    'laufkont','laufzeit','moral','verw','hoehe',
    'sparkont','beszeit','rate','famges','buerge',
    'wohnzeit','verm','alter','weitkred','wohn',
    'bishkred','beruf','pers','telef','gastarb'
]

# -----------------------------
# Demo Profiles
# -----------------------------
LOW_RISK = {
    "laufkont": 4,
    "laufzeit": 12,
    "moral": 4,
    "verw": 1,
    "hoehe": 1000,
    "sparkont": 5,
    "beszeit": 5,
    "rate": 2,
    "famges": 2,
    "buerge": 1,
    "wohnzeit": 4,
    "verm": 4,
    "alter": 45,
    "weitkred": 1,
    "wohn": 3,
    "bishkred": 1,
    "beruf": 4,
    "pers": 1,
    "telef": 2,
    "gastarb": 1
}

MEDIUM_RISK = {
    "laufkont": 2,
    "laufzeit": 24,
    "moral": 2,
    "verw": 3,
    "hoehe": 5000,
    "sparkont": 2,
    "beszeit": 3,
    "rate": 3,
    "famges": 2,
    "buerge": 1,
    "wohnzeit": 2,
    "verm": 2,
    "alter": 30,
    "weitkred": 2,
    "wohn": 2,
    "bishkred": 2,
    "beruf": 2,
    "pers": 1,
    "telef": 1,
    "gastarb": 1
}

HIGH_RISK = {
    "laufkont": 1,
    "laufzeit": 60,
    "moral": 0,
    "verw": 9,
    "hoehe": 15000,
    "sparkont": 1,
    "beszeit": 1,
    "rate": 4,
    "famges": 1,
    "buerge": 3,
    "wohnzeit": 1,
    "verm": 1,
    "alter": 21,
    "weitkred": 3,
    "wohn": 1,
    "bishkred": 4,
    "beruf": 1,
    "pers": 2,
    "telef": 1,
    "gastarb": 2
}


def generate_random():
    return {
        "laufkont": random.randint(1, 4),
        "laufzeit": random.randint(6, 72),
        "moral": random.randint(0, 4),
        "verw": random.randint(0, 10),
        "hoehe": random.randint(500, 20000),
        "sparkont": random.randint(1, 5),
        "beszeit": random.randint(1, 5),
        "rate": random.randint(1, 4),
        "famges": random.randint(1, 4),
        "buerge": random.randint(1, 3),
        "wohnzeit": random.randint(1, 4),
        "verm": random.randint(1, 4),
        "alter": random.randint(18, 70),
        "weitkred": random.randint(1, 3),
        "wohn": random.randint(1, 3),
        "bishkred": random.randint(1, 4),
        "beruf": random.randint(1, 4),
        "pers": random.randint(1, 2),
        "telef": random.randint(1, 2),
        "gastarb": random.randint(1, 2)
    }


# -----------------------------
# Session State
# -----------------------------
if "profile" not in st.session_state:
    st.session_state.profile = LOW_RISK

# -----------------------------
# Header
# -----------------------------
st.title("💳 Credit Scoring Dashboard")
st.markdown(
    "Machine Learning-based Creditworthiness Prediction using Random Forest"
)

st.divider()

# -----------------------------
# Demo Buttons
# -----------------------------
st.subheader("🚀 Demo Profiles")

c1, c2, c3, c4 = st.columns(4)

if c1.button("🟢 Low Risk Customer", use_container_width=True):
    st.session_state.profile = LOW_RISK

if c2.button("🟡 Medium Risk Customer", use_container_width=True):
    st.session_state.profile = MEDIUM_RISK

if c3.button("🔴 High Risk Customer", use_container_width=True):
    st.session_state.profile = HIGH_RISK

if c4.button("🎲 Random Customer", use_container_width=True):
    st.session_state.profile = generate_random()

profile = st.session_state.profile

st.divider()

# -----------------------------
# Profile Summary
# -----------------------------
left, right = st.columns([1, 1])

with left:
    st.subheader("👤 Customer Profile")

    st.info(
        f"""
Age: {profile['alter']} years

Credit Amount: {profile['hoehe']}

Loan Duration: {profile['laufzeit']} months
"""
    )

with right:
    st.subheader("📋 Quick Summary")

    st.success(
        """
Select a demo profile and click Predict.

The system evaluates creditworthiness using a
Random Forest machine learning model.
"""
    )

# -----------------------------
# Predict Button
# -----------------------------
st.divider()

if st.button("🔍 Predict Creditworthiness", use_container_width=True):

    input_df = pd.DataFrame(
        [[profile[f] for f in FEATURES]],
        columns=FEATURES
    )

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    credit_score = int(300 + probability * 600)

    st.divider()

    st.subheader("📊 Prediction Results")

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric("Credit Score", credit_score)

    with m2:
        st.metric(
            "Approval Probability",
            f"{probability*100:.2f}%"
        )

    with m3:
        if prediction == 1:
            st.metric("Decision", "APPROVED")
        else:
            st.metric("Decision", "REJECTED")

    st.progress(float(probability))

    # Risk Level
    if probability >= 0.80:
        risk = "🟢 LOW RISK"
        recommendation = "Loan can be approved with confidence."
        st.success(risk)

    elif probability >= 0.60:
        risk = "🟡 MEDIUM RISK"
        recommendation = "Manual review recommended."
        st.warning(risk)

    else:
        risk = "🔴 HIGH RISK"
        recommendation = "Loan approval not recommended."
        st.error(risk)

    st.subheader("🏦 Recommendation")
    st.write(recommendation)

    # Feature Importance
    if hasattr(model, "feature_importances_"):
        st.subheader("📈 Feature Importance")

        importance_df = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        st.bar_chart(
            importance_df.set_index("Feature")
        )

# -----------------------------
# Advanced Details
# -----------------------------
with st.expander("⚙️ Advanced Dataset Values"):

    advanced_df = pd.DataFrame(
        profile.items(),
        columns=["Feature", "Value"]
    )

    st.dataframe(
        advanced_df,
        use_container_width=True
    )