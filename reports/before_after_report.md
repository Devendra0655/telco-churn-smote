# Before/After SMOTE Evaluation

## Experimental setup
- Dataset: IBM Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- Target: `Churn` (positive class: `Yes`)
- Split: 80% training / 20% test, stratified, random_state=42
- Models: RandomForestClassifier, 300 trees, random_state=42
- SMOTE: applied to the preprocessed training partition only
- Test set: untouched; used only for final evaluation

## Test-set results (Churn = Yes)

| Model | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Before SMOTE (baseline) | 0.6062 | 0.4733 | 0.5315 |
| After SMOTE | 0.5769 | 0.5615 | 0.5691 |

## Change after SMOTE
- Precision: -0.0292 (-2.92 percentage points)
- Recall: +0.0882 (+8.82 percentage points)
- F1-score: +0.0376 (+3.76 percentage points)

## Conclusion
SMOTE's effect must be judged from the untouched test-set results above. A recall increase means more actual churners were identified; a precision decrease means more non-churners may have been flagged. F1 summarizes the precision-recall trade-off. Report the measured outcome rather than assuming SMOTE improved every metric.
