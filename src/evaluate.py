import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from .config import POSITIVE, REPORTS


def positive_class_metrics(model, X_test, y_test, name: str) -> dict:
    """Precision, recall and F1 for the churn class on the test set."""
    p, r, f, _ = precision_recall_fscore_support(
        y_test, model.predict(X_test),
        pos_label=POSITIVE, average="binary", zero_division=0,
    )
    return {"Model": name, "Precision": p, "Recall": r, "F1-score": f}


def plot_distribution(counts: pd.Series) -> None:
    """Save a bar chart of the original class distribution."""
    ax = counts.plot(kind="bar", rot=0)
    ax.set_title("Telco Customer Churn - Original Class Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(REPORTS / "class_distribution.png", dpi=160)
    plt.close()
