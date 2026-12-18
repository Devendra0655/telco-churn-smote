from pathlib import Path

from .config import N_ESTIMATORS, SEED, TEST_SIZE

METRICS = ["Precision", "Recall", "F1-score"]


def write_report(path: Path, data_name: str, before: dict, after: dict, n_estimators: int = N_ESTIMATORS) -> None:
    """Write the concise before/after markdown report."""
    lines = [
        "# Before/After SMOTE Evaluation",
        "",
        "## Experimental setup",
        f"- Dataset: IBM Telco Customer Churn (`{data_name}`)",
        "- Target: `Churn` (positive class: `Yes`)",
        f"- Split: {1 - TEST_SIZE:.0%} train / {TEST_SIZE:.0%} test, stratified, random_state={SEED}",
        f"- Models: RandomForestClassifier, {n_estimators} trees, random_state={SEED}",
        "- SMOTE: applied to the preprocessed training partition only",
        "- Test set: untouched; used only for final evaluation",
        "",
        "## Test-set results (Churn = Yes)",
        "",
        "| Model | Precision | Recall | F1-score |",
        "|---|---:|---:|---:|",
    ]
    for row in (before, after):
        values = " | ".join(f"{row[m]:.4f}" for m in METRICS)
        lines.append(f"| {row['Model']} | {values} |")
    lines += ["", "## Change after SMOTE"]
    for m in METRICS:
        delta = after[m] - before[m]
        lines.append(f"- {m}: {delta:+.4f} ({delta * 100:+.2f} percentage points)")
    lines += [
        "",
        "## Conclusion",
        "Judge SMOTE by the untouched test-set results above. Higher recall means "
        "more actual churners were caught; lower precision means more non-churners "
        "were flagged. F1 summarizes that trade-off.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
