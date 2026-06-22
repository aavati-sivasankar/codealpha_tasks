import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# Load Dataset
# =========================

print("Loading Diabetes Dataset...")

df = pd.read_csv("datasets/diabetes.csv")

print(f"Dataset Shape: {df.shape}")

# =========================
# Features & Target
# =========================

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

print("\nNumber of Features:", X.shape[1])

# =========================
# Train Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =========================
# Model
# =========================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

print("\nTraining Model...")

model.fit(X_train, y_train)

# =========================
# Evaluation
# =========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("DIABETES MODEL RESULTS")
print("=" * 50)

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================
# Save Model
# =========================

os.makedirs("models", exist_ok=True)

model_data = {
    "model": model,
    "features": X.columns.tolist()
}

joblib.dump(
    model_data,
    "models/diabetes_model.pkl"
)

print("\nModel Saved Successfully!")
print("Path: models/diabetes_model.pkl")

# =========================
# Feature Importance
# =========================

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop Features:")
print(feature_importance)