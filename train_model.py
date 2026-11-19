import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("credit_risk_dataset.csv")

print(df.shape)

# Handle missing values
df["person_emp_length"] = df["person_emp_length"].fillna(
    df["person_emp_length"].median()
)

df["loan_int_rate"] = df["loan_int_rate"].fillna(
    df["loan_int_rate"].median()
)

# Features and Target
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# One-hot encoding
X = pd.get_dummies(X)

# Save feature names
feature_columns = X.columns.tolist()

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Gradient Boosting Model
model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall:", recall_score(y_test, pred))
print("F1 Score:", f1_score(y_test, pred))
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, pred))

# Save Model
joblib.dump(model, "credit_model.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")

print("\nModel Saved Successfully!")