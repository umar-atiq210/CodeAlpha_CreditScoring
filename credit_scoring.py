import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score, roc_curve,
                              precision_score, recall_score, f1_score)

# ─────────────────────────────────────────
#  Load German Credit Dataset 
# ─────────────────────────────────────────
print("=" * 50)
print("   CREDIT SCORING MODEL")
print("=" * 50)
print("\nLoading German Credit dataset...")

credit = fetch_openml('credit-g', version=1, as_frame=True, parser='auto')
df = credit.frame.copy()

# Target: 'class' → 'good' = 1, 'bad' = 0
df['target'] = (df['class'] == 'good').astype(int)
df = df.drop('class', axis=1)

# Encode all categorical columns to numbers
cat_cols = df.select_dtypes(include=['object', 'category']).columns
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

print(f"\nDataset Shape : {df.shape}")
print(f"Good Credit   : {(df['target'] == 1).sum()} samples")
print(f"Bad Credit    : {(df['target'] == 0).sum()} samples")
print(f"Features      : {df.shape[1] - 1}")

# ─────────────────────────────────────────
#  Preprocessing
# ─────────────────────────────────────────
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ─────────────────────────────────────────
#  Train 3 Models
# ─────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree'      : DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest'      : RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]

    results[name] = {
        'model'    : model,
        'pred'     : y_pred,
        'prob'     : y_prob,
        'acc'      : accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall'   : recall_score(y_test, y_pred),
        'f1'       : f1_score(y_test, y_pred),
        'roc'      : roc_auc_score(y_test, y_prob)
    }

    print(f"\n{'─' * 50}")
    print(f"Model     : {name}")
    print(f"Accuracy  : {results[name]['acc']  * 100:.2f}%")
    print(f"Precision : {results[name]['precision']:.4f}")
    print(f"Recall    : {results[name]['recall']:.4f}")
    print(f"F1-Score  : {results[name]['f1']:.4f}")
    print(f"ROC-AUC   : {results[name]['roc']:.4f}")
    print(classification_report(
        y_test, y_pred,
        target_names=['Bad Credit', 'Good Credit']
    ))

best = max(results, key=lambda x: results[x]['roc'])
print(f"\n✅ Best Model : {best}  (ROC-AUC: {results[best]['roc']:.4f})")

# ─────────────────────────────────────────
#  Plots (2x2 grid)
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Credit Scoring Model — Evaluation', fontsize=14, fontweight='bold')

# 1. Grouped bar: Accuracy, Precision, Recall, F1
names  = list(results.keys())
met    = {
    'Accuracy' : [results[m]['acc']       for m in names],
    'Precision': [results[m]['precision'] for m in names],
    'Recall'   : [results[m]['recall']    for m in names],
    'F1-Score' : [results[m]['f1']        for m in names],
}
x      = np.arange(len(names))
width  = 0.18
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

for i, (metric, vals) in enumerate(met.items()):
    axes[0, 0].bar(x + i * width, vals, width, label=metric, color=colors[i])

axes[0, 0].set_title('Metrics Comparison — All Models')
axes[0, 0].set_xticks(x + width * 1.5)
axes[0, 0].set_xticklabels(names, rotation=10, fontsize=9)
axes[0, 0].set_ylim([0, 1.15])
axes[0, 0].legend(fontsize=8)
axes[0, 0].grid(axis='y', alpha=0.3)

# 2. Confusion matrix (best model)
cm = confusion_matrix(y_test, results[best]['pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
            xticklabels=['Bad Credit', 'Good Credit'],
            yticklabels=['Bad Credit', 'Good Credit'])
axes[0, 1].set_title(f'Confusion Matrix\n({best})')
axes[0, 1].set_xlabel('Predicted Label')
axes[0, 1].set_ylabel('Actual Label')

# 3. ROC curves
for name in names:
    fpr, tpr, _ = roc_curve(y_test, results[name]['prob'])
    axes[1, 0].plot(fpr, tpr, linewidth=2,
                    label=f"{name}  (AUC = {results[name]['roc']:.3f})")
axes[1, 0].plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random')
axes[1, 0].set_title('ROC Curves — All Models')
axes[1, 0].set_xlabel('False Positive Rate')
axes[1, 0].set_ylabel('True Positive Rate')
axes[1, 0].legend(fontsize=8)
axes[1, 0].grid(alpha=0.3)

# 4. Feature Importance (Random Forest — top 10)
rf_model    = results['Random Forest']['model']
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top10       = importances.nlargest(10).sort_values()

axes[1, 1].barh(top10.index, top10.values, color='#185FA5')
axes[1, 1].set_title('Top 10 Important Features\n(Random Forest)')
axes[1, 1].set_xlabel('Importance Score')
axes[1, 1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('credit_scoring_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nPlot saved → credit_scoring_results.png")

