from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
TARGET = "Churn"


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download WA_Fn-UseC_-Telco-Customer-Churn.csv from Kaggle "
            "and place it in the project's data/ folder, or pass --data."
        )
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}'. Found: {list(df.columns)}")
    df = df.copy()
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[TARGET] = df[TARGET].astype(str).str.strip()
    df = df[df[TARGET].isin(["Yes", "No"])].copy()
    if df.empty:
        raise ValueError("No valid Yes/No values found in the Churn target.")
    return df


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ], remainder="drop", verbose_feature_names_out=False)


def positive_class_metrics(model, X_test, y_test, model_name: str) -> dict:
    predictions = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, pos_label="Yes", average="binary", zero_division=0
    )
    return {
        "Model": model_name,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
    }


def main(data_path: Path = DEFAULT_DATA) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    distribution = df[TARGET].value_counts().reindex(["No", "Yes"], fill_value=0)
    distribution_df = distribution.rename_axis("Churn").reset_index(name="Count")
    distribution_df["Percentage"] = (
        distribution_df["Count"] / distribution_df["Count"].sum() * 100
    )
    distribution_df.to_csv(REPORTS / "class_distribution.csv", index=False)

    print("\nOriginal class distribution:")
    print(distribution_df.to_string(index=False))

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = make_preprocessor(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    baseline = RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight=None, n_jobs=-1
    )
    baseline.fit(X_train_processed, y_train)
    baseline_metrics = positive_class_metrics(
        baseline, X_test_processed, y_test, "Before SMOTE (baseline)"
    )

    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(
        X_train_processed, y_train
    )
    print("\nTraining distribution after SMOTE:")
    print(pd.Series(y_train_balanced).value_counts().to_string())

    balanced_model = RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight=None, n_jobs=-1
    )
    balanced_model.fit(X_train_balanced, y_train_balanced)
    smote_metrics = positive_class_metrics(
        balanced_model, X_test_processed, y_test, "After SMOTE"
    )

    results = pd.DataFrame([baseline_metrics, smote_metrics])
    results.to_csv(REPORTS / "before_after_metrics.csv", index=False)

    ax = distribution.plot(kind="bar", rot=0)
    ax.set_title("Telco Customer Churn – Original Class Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(REPORTS / "class_distribution.png", dpi=160)
    plt.close()

    before, after = baseline_metrics, smote_metrics
    lines = [
        "# Before/After SMOTE Evaluation",
        "",
        "## Experimental setup",
        f"- Dataset: IBM Telco Customer Churn (`{data_path.name}`)",
        "- Target: `Churn` (positive class: `Yes`)",
        "- Split: 80% training / 20% test, stratified, random_state=42",
        "- Models: RandomForestClassifier, 300 trees, random_state=42",
        "- SMOTE: applied to the preprocessed training partition only",
        "- Test set: untouched; used only for final evaluation",
        "",
        "## Test-set results (Churn = Yes)",
        "",
        "| Model | Precision | Recall | F1-score |",
        "|---|---:|---:|---:|",
    ]
    for row in [before, after]:
        lines.append(
            f"| {row['Model']} | {row['Precision']:.4f} | "
            f"{row['Recall']:.4f} | {row['F1-score']:.4f} |"
        )

    deltas = {
        metric: after[metric] - before[metric]
        for metric in ["Precision", "Recall", "F1-score"]
    }
    lines += [
        "",
        "## Change after SMOTE",
        *(f"- {metric}: {delta:+.4f} ({delta * 100:+.2f} percentage points)"
          for metric, delta in deltas.items()),
        "",
        "## Conclusion",
        "SMOTE's effect must be judged from the untouched test-set results above. "
        "A recall increase means more actual churners were identified; a precision "
        "decrease means more non-churners may have been flagged. F1 summarizes the "
        "precision-recall trade-off. Report the measured outcome rather than "
        "assuming SMOTE improved every metric.",
        "",
    ]
    (REPORTS / "before_after_report.md").write_text("\n".join(lines), encoding="utf-8")

    joblib.dump(balanced_model, ARTIFACTS / "random_forest_smote.joblib")
    joblib.dump(preprocessor, ARTIFACTS / "preprocessor.joblib")
    feature_names = preprocessor.get_feature_names_out().tolist()
    (ARTIFACTS / "feature_columns.json").write_text(
        json.dumps(feature_names, indent=2), encoding="utf-8"
    )

    print("\nTest-set metrics for churn class (Yes):")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nReports saved in: {REPORTS}")
    print(f"Balanced model saved in: {ARTIFACTS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare baseline and SMOTE churn models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to Telco CSV.")
    args = parser.parse_args()
    main(args.data)
