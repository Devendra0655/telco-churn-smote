import pandas as pd
from src.train import TARGET


def test_churn_target_has_expected_labels():
    sample = pd.DataFrame({"Churn": ["No", "Yes", "No"]})
    assert set(sample[TARGET].unique()) <= {"Yes", "No"}
