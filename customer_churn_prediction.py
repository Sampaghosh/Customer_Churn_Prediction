"""
Customer Churn Prediction - End-to-End Machine Learning Project

Dataset:
    Telco Customer Churn (IBM sample) from Kaggle:
    https://www.kaggle.com/datasets/blastchar/telco-customer-churn

How to run:
    1. Download WA_Fn-UseC_-Telco-Customer-Churn.csv from Kaggle.
    2. Put it in the same folder as this script.
    3. Install dependencies:
       pip install pandas numpy matplotlib seaborn scikit-learn joblib xgboost
    4. Run:
       python customer_churn_prediction.py

The script:
    - Loads and explores the data
    - Creates EDA charts
    - Cleans and preprocesses data without leaking test information
    - Trains Logistic Regression, Random Forest, and (if installed) XGBoost
    - Compares models using classification metrics and ROC-AUC
    - Saves the best model and preprocessing pipeline
    - Demonstrates a prediction for a sample customer
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
DATA_FILE = Path("WA_Fn-UseC_-Telco-Customer-Churn.csv")
OUTPUT_DIR = Path("churn_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data():
    """Read the CSV file and perform basic initial cleanup."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_FILE.resolve()}. Download the Kaggle CSV "
            "and place it in the same folder as this script."
        )

    df = pd.read_csv(DATA_FILE)
    print("\n--- First five rows ---")
    print(df.head())
    print("\n--- Dataset shape ---")
    print(df.shape)
    print("\n--- Data types and non-null counts ---")
    print(df.info())
    print("\n--- Missing values ---")
    print(df.isna().sum())
    print("\n--- Duplicate rows ---")
    print(df.duplicated().sum())
    print("\n--- Churn distribution ---")
    print(df["Churn"].value_counts(dropna=False))
    return df


def clean_data(df):
    """Clean obvious data-quality issues."""
    df = df.copy()

    # TotalCharges is sometimes read as text because blank entries exist.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Remove duplicate records if any.
    df = df.drop_duplicates()

    # The customer ID identifies a row; it is not a useful predictive feature.
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Convert target labels to 0 and 1.
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    df = df.dropna(subset=["Churn"])
    df["Churn"] = df["Churn"].astype(int)

    return df


def perform_eda(df):
    """Create useful exploratory data analysis charts."""
    print("\n--- Numeric summary ---")
    print(df.describe(include="all").T)

    sns.set_theme(style="whitegrid")

    # 1. Churn class balance
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Churn")
    plt.title("Customer Churn Distribution (0 = No, 1 = Yes)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_churn_distribution.png", dpi=150)
    plt.show()

    # 2. Churn by contract type
    if "Contract" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.countplot(data=df, x="Contract", hue="Churn")
        plt.title("Churn by Contract Type")
        plt.xticks(rotation=15)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "02_churn_by_contract.png", dpi=150)
        plt.show()

    # 3. Tenure distribution by churn
    if "tenure" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(
            data=df, x="tenure", hue="Churn",
            bins=25, kde=True, element="step"
        )
        plt.title("Customer Tenure by Churn")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "03_tenure_by_churn.png", dpi=150)
        plt.show()

    # 4. Monthly charges by churn
    if "MonthlyCharges" in df.columns:
        plt.figure(figsize=(7, 5))
        sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
        plt.title("Monthly Charges by Churn")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "04_monthly_charges_by_churn.png", dpi=150)
        plt.show()

    # 5. Churn rate by contract (proportion, not raw count)
    if "Contract" in df.columns:
        churn_rate = df.groupby("Contract", observed=False)["Churn"].mean()
        plt.figure(figsize=(7, 4))
        churn_rate.plot(kind="bar")
        plt.ylabel("Churn rate")
        plt.title("Churn Rate by Contract Type")
        plt.xticks(rotation=15)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "05_churn_rate_by_contract.png", dpi=150)
        plt.show()

    print(
        "\nEDA tip: Look for patterns such as higher churn among "
        "month-to-month customers or customers with shorter tenure. "
        "Confirm these patterns from the charts rather than assuming them."
    )


def build_preprocessor(X):
    """Build numeric and categorical preprocessing steps."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
    return preprocessor


def get_models():
    """Return the classification models to compare."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    # XGBoost is optional. The project still runs if it is not installed.
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
    except ImportError:
        print("\nXGBoost is not installed; skipping it.")
        print("To include it, run: pip install xgboost")

    return models


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train each model and compare results on the same test set."""
    preprocessor = build_preprocessor(X_train)
    models = get_models()

    results = []
    fitted_pipelines = {}

    plt.figure(figsize=(8, 6))

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("classifier", model),
            ]
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        if hasattr(pipeline, "predict_proba"):
            y_probability = pipeline.predict_proba(X_test)[:, 1]
        else:
            y_probability = pipeline.decision_function(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_probability)

        results.append(
            {
                "Model": model_name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1,
                "ROC-AUC": roc_auc,
            }
        )
        fitted_pipelines[model_name] = pipeline

        print(f"\n========== {model_name} ==========")
        print(classification_report(
            y_test, y_pred, target_names=["No Churn", "Churn"], zero_division=0
        ))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, y_pred))

        RocCurveDisplay.from_predictions(
            y_test, y_probability, name=model_name
        )

    plt.plot([0, 1], [0, 1], "k--", label="Random baseline")
    plt.title("ROC Curves - Model Comparison")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_roc_curves.png", dpi=150)
    plt.show()

    results_df = pd.DataFrame(results).sort_values(
        by="ROC-AUC", ascending=False
    )
    print("\n--- Model comparison ---")
    print(results_df.to_string(index=False))

    # Select by ROC-AUC. In a real business, the best metric depends on
    # the cost of missing a customer who is about to churn.
    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]

    print(f"\nBest model by test ROC-AUC: {best_model_name}")
    return best_model_name, best_pipeline, results_df


def demonstrate_prediction(model):
    """Predict churn for one example customer."""
    example_customer = pd.DataFrame(
        [
            {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 5,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.0,
                "TotalCharges": 425.0,
            }
        ]
    )

    prediction = int(model.predict(example_customer)[0])
    probability = float(model.predict_proba(example_customer)[0, 1])

    print("\n--- Example customer prediction ---")
    print("Predicted class:", "Will Churn" if prediction == 1 else "Will Stay")
    print(f"Estimated churn probability: {probability:.2%}")
    print(
        "Note: This is an illustrative customer profile. "
        "The probability is a model estimate, not a guarantee."
    )


def main():
    df = load_data()
    df = clean_data(df)

    print("\n--- Cleaned dataset shape ---")
    print(df.shape)
    print("\n--- Missing values after type conversion ---")
    print(df.isna().sum())

    perform_eda(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # Stratification keeps the churn/non-churn proportions similar in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nTraining rows:", len(X_train))
    print("Testing rows:", len(X_test))

    best_name, best_model, comparison = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    model_path = OUTPUT_DIR / "best_customer_churn_model.joblib"
    joblib.dump(best_model, model_path)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    print(f"\nSaved best model to: {model_path.resolve()}")
    print(f"Saved model comparison to: {(OUTPUT_DIR / 'model_comparison.csv').resolve()}")

    demonstrate_prediction(best_model)


if __name__ == "__main__":
    main()
