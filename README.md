# Credit Scoring Model — CodeAlpha ML Internship Task 1

Predicts whether an individual has **Good** or **Bad** creditworthiness
using past financial data from the German Credit dataset.

## Models Used
- Logistic Regression
- Decision Tree
- Random Forest

## Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC Score
- Confusion Matrix
- Feature Importance Analysis

## Dataset
German Credit Dataset — auto-loaded via Scikit-learn OpenML
(1000 samples, 20 features)

## How to Run

```bash
pip install scikit-learn pandas numpy matplotlib seaborn
python credit_scoring.py
```

## Output
- Terminal: full metrics report for all 3 models
- Saved: `credit_scoring_results.png` (metrics bar chart, confusion matrix,
  ROC curves, top 10 feature importance)
