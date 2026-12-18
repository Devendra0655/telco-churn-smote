# Telco Customer Churn – SMOTE + Random Forest

## Objective
Compare a baseline `RandomForestClassifier` with a second Random Forest trained after applying **SMOTE to the training data only**. Evaluate both models on the same untouched test set using precision, recall and F1-score for the `Yes` (churn) class.

## Dataset
**IBM Telco Customer Churn** (Kaggle dataset commonly named `WA_Fn-UseC_-Telco-Customer-Churn.csv`).

Kaggle source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

1. Download the CSV from Kaggle.
2. Place it at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
3. Do not rename the target column `Churn`.

The script also accepts a CSV path through `--data`.

## Project structure
```text
telco-churn-smote/
├── artifacts/          # Saved models and preprocessing pipeline
├── data/               # Put the downloaded CSV here
├── reports/            # Metrics, class distribution, comparison report, run log
├── src/
│   ├── config.py       # Paths, constants, logging
│   ├── data.py         # Loading, cleaning, class distribution
│   ├── features.py     # Preprocessing pipeline
│   ├── evaluate.py     # Metrics and distribution plot
│   ├── report.py       # Markdown before/after report
│   └── train.py        # CLI entry point
├── tests/
│   └── test_data.py
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## PyCharm setup (Windows)
Recommended: Python **3.11** (a stable compatibility choice for scikit-learn / imbalanced-learn).

1. Extract the project ZIP.
2. Open the extracted `telco-churn-smote` folder in PyCharm.
3. Open **Settings → Project → Python Interpreter**.
4. Add a new virtual environment in the project folder, using Python 3.11.
5. Open PyCharm Terminal and run:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Download the Kaggle CSV and put it in `data/`.
7. Run:
   ```powershell
   python -m src.train
   ```

Optional custom dataset path:
```powershell
python -m src.train --data "C:\path\to\WA_Fn-UseC_-Telco-Customer-Churn.csv"
```

Hyperparameters can be overridden: `--n-estimators 500 --seed 7 --test-size 0.25`.

## Methodology
1. Load the Telco dataset and print/save the original target distribution.
2. Remove `customerID` because it is an identifier, not a predictive feature.
3. Convert `TotalCharges` to numeric and handle any missing values.
4. Split into training and test sets using stratification.
5. Fit preprocessing on training data only.
6. Train the baseline Random Forest on the original training distribution.
7. Apply SMOTE **only to the transformed training features**.
8. Train a second Random Forest on the resampled training data.
9. Evaluate both models on the same untouched test set.

The test set is never oversampled. Preprocessing is fitted on training data only to avoid leakage.

## Outputs
After running, check:
- `reports/class_distribution.csv`
- `reports/before_after_metrics.csv`
- `reports/before_after_report.md`
- `reports/run.log`
- `artifacts/random_forest_baseline.joblib`
- `artifacts/random_forest_smote.joblib`
- `artifacts/preprocessor.joblib`
- `artifacts/feature_columns.json`

The report is generated from the actual run. Do not enter or claim metric improvements until the script has been executed on your downloaded dataset.

## Understanding the metrics
- **Precision:** Of customers predicted to churn, how many actually churned?
- **Recall:** Of actual churners, how many did the model identify?
- **F1-score:** Harmonic mean of precision and recall.

SMOTE often improves minority-class recall, but precision or F1 can decrease. The measured test results—not an assumed improvement—determine whether it helped.

## GitHub push steps
Run these commands from the project root in PyCharm Terminal:

```powershell
git init
git add .
git commit -m "Build telco churn model with SMOTE"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/telco-churn-smote.git
git push -u origin main
```

Create an empty GitHub repository named `telco-churn-smote` first, then replace `YOUR-USERNAME` with your GitHub username. If a remote already exists, check it with `git remote -v` instead of adding it again.

**Important:** The dataset is excluded from Git by `.gitignore`. Follow the dataset provider's terms when downloading or sharing it. Do not commit your `.venv` folder.
