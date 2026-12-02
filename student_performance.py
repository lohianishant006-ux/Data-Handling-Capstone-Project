import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
DATA_FILE = DATA_DIR / "student_performance.csv"


def create_sample_dataset():
    rng = np.random.default_rng(42)
    row_count = 1200

    study_hours = np.clip(rng.normal(2.8, 1.15, row_count), 0.2, 8)
    attendance = np.clip(rng.normal(82, 11, row_count), 40, 100)
    previous_score = np.clip(rng.normal(68, 14, row_count), 20, 100)
    assignment_score = np.clip(
        0.55 * previous_score
        + 0.25 * study_hours * 8
        + 0.20 * attendance
        + rng.normal(0, 8, row_count),
        0,
        100
    )
    sleep_hours = np.clip(rng.normal(7, 1.1, row_count), 3, 10)
    internet_access = rng.choice(["Yes", "No"], row_count, p=[0.82, 0.18])
    parental_education = rng.choice(
        ["High School", "Undergraduate", "Postgraduate"],
        row_count,
        p=[0.42, 0.38, 0.20]
    )
    extracurricular = rng.choice(["Yes", "No"], row_count, p=[0.45, 0.55])
    school_type = rng.choice(["Public", "Private"], row_count, p=[0.62, 0.38])

    noise = rng.normal(0, 7, row_count)
    final_score = (
        0.29 * previous_score
        + 0.23 * assignment_score
        + 2.65 * study_hours
        + 0.17 * (attendance - 60)
        + 1.05 * (sleep_hours - 6)
        + np.where(internet_access == "Yes", 1.4, -1.0)
        + np.select(
            [
                parental_education == "Undergraduate",
                parental_education == "Postgraduate"
            ],
            [1.0, 2.0],
            default=0
        )
        + np.where(extracurricular == "Yes", 1.0, 0)
        + noise
        + 5
    )
    final_score = np.clip(final_score, 0, 100)

    data = pd.DataFrame({
        "student_id": [f"STU{i:04d}" for i in range(1, row_count + 1)],
        "study_hours_per_day": study_hours.round(2),
        "attendance_percentage": attendance.round(1),
        "previous_score": previous_score.round(1),
        "assignment_score": assignment_score.round(1),
        "sleep_hours": sleep_hours.round(1),
        "internet_access": internet_access,
        "parental_education": parental_education,
        "extracurricular_activities": extracurricular,
        "school_type": school_type,
        "final_score": final_score.round(1)
    })

    for column in [
        "study_hours_per_day",
        "attendance_percentage",
        "sleep_hours",
        "parental_education"
    ]:
        missing_rows = rng.choice(row_count, size=int(row_count * 0.025), replace=False)
        data.loc[missing_rows, column] = np.nan

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(DATA_FILE, index=False)
    print("Sample dataset created:", DATA_FILE)


def load_and_validate_data():
    if not DATA_FILE.exists():
        create_sample_dataset()

    data = pd.read_csv(DATA_FILE)

    required_columns = [
        "student_id",
        "study_hours_per_day",
        "attendance_percentage",
        "previous_score",
        "assignment_score",
        "sleep_hours",
        "internet_access",
        "parental_education",
        "extracurricular_activities",
        "school_type",
        "final_score"
    ]

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    if data["student_id"].duplicated().any():
        raise ValueError("Student IDs must be unique.")

    for column in [
        "attendance_percentage",
        "previous_score",
        "assignment_score",
        "final_score"
    ]:
        if not data[column].dropna().between(0, 100).all():
            raise ValueError(f"{column} must contain values from 0 to 100.")

    if (data["study_hours_per_day"].dropna() < 0).any():
        raise ValueError("Study hours cannot be negative.")

    print("Dataset loaded and validated.")
    print("Dataset shape:", data.shape)
    print("Missing values:")
    print(data.isnull().sum())

    return data


def perform_eda(data):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nDataset information")
    print(data.info())

    print("\nStatistical summary")
    print(data.describe(include="all"))

    plt.figure(figsize=(8, 5))
    data["final_score"].hist(bins=20, edgecolor="black")
    plt.title("Distribution of Final Student Scores")
    plt.xlabel("Final Score")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "score_distribution.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(
        data["study_hours_per_day"],
        data["final_score"],
        alpha=0.5
    )
    plt.title("Study Hours vs Final Score")
    plt.xlabel("Study Hours Per Day")
    plt.ylabel("Final Score")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "study_hours_vs_score.png")
    plt.close()

    print("EDA charts saved in the reports folder.")


def build_preprocessor(features):
    numeric_columns = list(features.select_dtypes(include=np.number).columns)
    categorical_columns = list(features.select_dtypes(exclude=np.number).columns)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return preprocessor


def train_models(data):
    model_data = data.drop(columns=["student_id"]).copy()

    model_data["performance_level"] = pd.cut(
        model_data["final_score"],
        bins=[-0.1, 39.9, 59.9, 100],
        labels=["Needs Support", "Satisfactory", "Excellent"]
    )

    features = model_data.drop(columns=["final_score", "performance_level"])
    score_target = model_data["final_score"]
    class_target = model_data["performance_level"].astype(str)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        score_target,
        test_size=0.2,
        random_state=42
    )

    regression_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(features)),
        ("model", RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    regression_pipeline.fit(x_train, y_train)
    score_predictions = regression_pipeline.predict(x_test)

    regression_metrics = {
        "MAE": float(mean_absolute_error(y_test, score_predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, score_predictions))),
        "R2": float(r2_score(y_test, score_predictions))
    }

    x_train_class, x_test_class, y_train_class, y_test_class = train_test_split(
        features,
        class_target,
        test_size=0.2,
        random_state=42,
        stratify=class_target
    )

    classification_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(features)),
        ("model", RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    classification_pipeline.fit(x_train_class, y_train_class)
    class_predictions = classification_pipeline.predict(x_test_class)

    classification_metrics = {
        "Accuracy": float(accuracy_score(y_test_class, class_predictions)),
        "Macro_F1": float(f1_score(
            y_test_class,
            class_predictions,
            average="macro"
        ))
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        regression_pipeline,
        MODEL_DIR / "score_regression_pipeline.joblib"
    )
    joblib.dump(
        classification_pipeline,
        MODEL_DIR / "performance_classifier_pipeline.joblib"
    )

    metrics = {
        "regression": regression_metrics,
        "classification": classification_metrics,
        "training_rows": len(x_train),
        "testing_rows": len(x_test),
        "random_state": 42
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_DIR / "model_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nRegression Results")
    print(regression_metrics)

    print("\nClassification Results")
    print(classification_metrics)

    print("\nModels saved in the models folder.")
    return metrics


def predict_student():
    regression_model_path = MODEL_DIR / "score_regression_pipeline.joblib"
    classification_model_path = MODEL_DIR / "performance_classifier_pipeline.joblib"

    if not regression_model_path.exists() or not classification_model_path.exists():
        print("Train the models before making predictions.")
        return

    regression_model = joblib.load(regression_model_path)
    classification_model = joblib.load(classification_model_path)

    print("\nEnter student details")

    student = {
        "study_hours_per_day": float(input("Study hours per day: ")),
        "attendance_percentage": float(input("Attendance percentage: ")),
        "previous_score": float(input("Previous score: ")),
        "assignment_score": float(input("Assignment score: ")),
        "sleep_hours": float(input("Sleep hours: ")),
        "internet_access": input("Internet access Yes/No: ").strip().title(),
        "parental_education": input(
            "Parental education High School/Undergraduate/Postgraduate: "
        ).strip().title(),
        "extracurricular_activities": input(
            "Extracurricular activities Yes/No: "
        ).strip().title(),
        "school_type": input("School type Public/Private: ").strip().title()
    }

    input_data = pd.DataFrame([student])

    predicted_score = float(regression_model.predict(input_data)[0])
    predicted_level = str(classification_model.predict(input_data)[0])

    print("\nPrediction Result")
    print(f"Estimated final score: {predicted_score:.2f}")
    print(f"Performance level: {predicted_level}")
    print("This is an educational estimate, not an official grade.")


def main():
    data = load_and_validate_data()
    perform_eda(data)
    train_models(data)

    choice = input("\nDo you want to predict a student's performance? (yes/no): ")
    if choice.strip().lower() == "yes":
        predict_student()

    print("\nProject execution completed.")


if __name__ == "__main__":
    main()
