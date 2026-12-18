import pandas as pd

from src.config import TARGET
from src.data import class_distribution, load_data


def test_class_distribution_counts_and_percentages():
    df = pd.DataFrame({TARGET: ["No", "Yes", "No", "No"]})
    out = class_distribution(df).set_index(TARGET)
    assert out.loc["No", "Count"] == 3
    assert out["Percentage"].sum() == 100


def test_load_data_cleans_frame(tmp_path):
    path = tmp_path / "t.csv"
    pd.DataFrame({
        "customerID": ["a", "b"], "TotalCharges": ["10.5", " "], "Churn": ["Yes", "No"],
    }).to_csv(path, index=False)
    df = load_data(path)
    assert "customerID" not in df.columns
    assert df["TotalCharges"].isna().sum() == 1
