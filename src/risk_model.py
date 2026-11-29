import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

import joblib
import os

# Column Names
NUMERIC_COLS = [
    "Age",
    "Biomarker_Level",
    "Vaccine_Dose_mcg"
]

CATEGORICAL_COL = "Prior_Reaction_History"
TARGET_COL = "Reaction_Score"


# Load and Clean Dataset
def load_and_clean(path):

    df = pd.read_csv(path)

    print("Missing Values Before Cleaning:")
    print(df.isnull().sum())

    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(df[col].median())

    df[CATEGORICAL_COL] = df[CATEGORICAL_COL].fillna(df[CATEGORICAL_COL].mode()[0])

    return df


# Prepare Features
def prepare_features(df):

    scaler = StandardScaler()
    encoder = LabelEncoder()

    df[NUMERIC_COLS] = scaler.fit_transform(df[NUMERIC_COLS])

    df[CATEGORICAL_COL] = encoder.fit_transform(df[CATEGORICAL_COL])

    X = df[NUMERIC_COLS + ["Pre_Existing_Conditions",CATEGORICAL_COL]]

    y = df[TARGET_COL]

    return X, y


# Train and Evaluate Models
def train_and_evaluate(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Logistic Regression
    logistic_model = LogisticRegression(max_iter=1000)
    logistic_model.fit(X_train, y_train)

    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    rf_model.fit(X_train, y_train)

    models = {
        "Logistic Regression": logistic_model,
        "Random Forest": rf_model
    }

    for name, model in models.items():

        y_pred = model.predict(X_test)

        print("\n", name)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

    return models, X_test, y_test


# Main Execution
if __name__ == "__main__":

    os.makedirs("outputs", exist_ok=True)

    df = load_and_clean("data/patient_records.csv")

    X, y = prepare_features(df)

    models, X_test, y_test = train_and_evaluate(X, y)
    y_scores = models["Random Forest"].predict_proba(X_test)[:, 1]
    np.savez("outputs/risk_metrics.npz", y_test=y_test.to_numpy(), y_scores=y_scores)

    # Save Random Forest Model
    joblib.dump(
        models["Random Forest"],
        "outputs/risk_model.joblib"
    )

    print("\nModel saved successfully!")