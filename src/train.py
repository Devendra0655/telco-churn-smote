import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .config import (ARTIFACTS, DEFAULT_DATA, N_ESTIMATORS, REPORTS, SEED,
                     TARGET, TEST_SIZE, setup_logging)
from .data import class_distribution, load_data
from .evaluate import plot_distribution, positive_class_metrics
from .features import make_preprocessor
from .report import write_report


def build_forest(n_estimators: int, seed: int) -> RandomForestClassifier:
    """Random forest with identical settings for both models."""
    return RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1)


def main(data_path: Path, n_estimators: int, seed: int, test_size: float) -> None:
    """Run the baseline vs SMOTE comparison and save reports and artifacts."""
    log = setup_logging()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    dist = class_distribution(df)
    dist.to_csv(REPORTS / "class_distribution.csv", index=False)
    plot_distribution(dist.set_index(TARGET)["Count"])
    log.info("Original class distribution:\n%s", dist.to_string(index=False))

    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    preprocessor = make_preprocessor(X_train)
    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p = preprocessor.transform(X_test)
    del X_train, X_test

    baseline = build_forest(n_estimators, seed).fit(X_train_p, y_train)
    before = positive_class_metrics(baseline, X_test_p, y_test, "Before SMOTE (baseline)")

    X_bal, y_bal = SMOTE(random_state=seed).fit_resample(X_train_p, y_train)
    log.info("Training distribution after SMOTE:\n%s", y_bal.value_counts().to_string())
    balanced = build_forest(n_estimators, seed).fit(X_bal, y_bal)
    after = positive_class_metrics(balanced, X_test_p, y_test, "After SMOTE")

    results = pd.DataFrame([before, after])
    results.to_csv(REPORTS / "before_after_metrics.csv", index=False)
    write_report(REPORTS / "before_after_report.md", data_path.name, before, after, n_estimators)

    joblib.dump(baseline, ARTIFACTS / "random_forest_baseline.joblib")
    joblib.dump(balanced, ARTIFACTS / "random_forest_smote.joblib")
    joblib.dump(preprocessor, ARTIFACTS / "preprocessor.joblib")
    features = preprocessor.get_feature_names_out().tolist()
    (ARTIFACTS / "feature_columns.json").write_text(json.dumps(features, indent=2), encoding="utf-8")

    log.info("Test-set metrics (Churn = Yes):\n%s", results.to_string(index=False, float_format="{:.4f}".format))
    log.info("Reports: %s | Artifacts: %s", REPORTS, ARTIFACTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare baseline and SMOTE churn models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--n-estimators", type=int, default=N_ESTIMATORS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    args = parser.parse_args()
    main(args.data, args.n_estimators, args.seed, args.test_size)
