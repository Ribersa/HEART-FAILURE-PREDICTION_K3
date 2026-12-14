"""Uji 4 kandidat model riset pada split yang sama (stratified 80:20, random_state=42)."""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from pathlib import Path

BASE = Path(__file__).resolve().parent
GAMBAR = BASE / '03_Gambar'
TABEL = BASE / '04_Hasil_Tabel'
GAMBAR.mkdir(exist_ok=True)
TABEL.mkdir(exist_ok=True)

X_train = pd.read_csv(BASE / 'X_train.csv')
X_test = pd.read_csv(BASE / 'X_test.csv')
y_train = pd.read_csv(BASE / 'y_train.csv').squeeze('columns')
y_test = pd.read_csv(BASE / 'y_test.csv').squeeze('columns')
print(f"Train {X_train.shape} Test {X_test.shape}")

models = {
    'XGBoost': XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        eval_metric='logloss', random_state=42),
    'LightGBM': LGBMClassifier(n_estimators=200, max_depth=-1, num_leaves=31,
        learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
        reg_lambda=1.0, random_state=42, verbose=-1),
    'MLP': MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu',
        alpha=0.001, max_iter=1000, early_stopping=True, n_iter_no_change=20,
        random_state=42),
    'AdaBoost': AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
        n_estimators=200, learning_rate=0.5, random_state=42),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
fitted = {}
for name, m in models.items():
    cvres = cross_validate(m, X_train, y_train, cv=cv, scoring=['accuracy', 'recall', 'roc_auc'])
    m.fit(X_train, y_train)
    fitted[name] = m
    yp = m.predict(X_test)
    pr = m.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, yp)
    rows.append({
        'Model': name,
        'CV_acc': round(float(cvres['test_accuracy'].mean()), 4),
        'CV_recall': round(float(cvres['test_recall'].mean()), 4),
        'CV_auc': round(float(cvres['test_roc_auc'].mean()), 4),
        'Test_acc': round(float(accuracy_score(y_test, yp)), 4),
        'Test_prec': round(float(precision_score(y_test, yp)), 4),
        'Test_rec': round(float(recall_score(y_test, yp)), 4),
        'Test_f1': round(float(f1_score(y_test, yp)), 4),
        'Test_auc': round(float(roc_auc_score(y_test, pr)), 4),
        'FN': int(cm[1, 0]), 'FP': int(cm[0, 1]),
    })
    print(f"{name}: acc={rows[-1]['Test_acc']:.3f} rec={rows[-1]['Test_rec']:.3f} auc={rows[-1]['Test_auc']:.3f} FN={rows[-1]['FN']} FP={rows[-1]['FP']}")

res = pd.DataFrame(rows).sort_values('Test_rec', ascending=False)
res.to_csv(TABEL / 'tabel_riset_model.csv', index=False)
print(res.to_string(index=False))

# ROC gabungan 4 model riset
fig, ax = plt.subplots(figsize=(7, 5))
for name, m in fitted.items():
    RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], 'k--')
ax.set_title('ROC Curve Model Riset - Test Set (n=184)')
fig.tight_layout()
fig.savefig(GAMBAR / 'riset_roc.png', dpi=150)
print('saved riset_roc.png')

# Bar: recall riset vs baseline terbaik (RF 0.931)
import numpy as np
base = pd.read_csv(BASE / 'tabel_perbandingan_model.csv')
top_base = base.sort_values('Test_rec', ascending=False).head(2)[['Model', 'Test_rec']]
combo = pd.concat([top_base, res[['Model', 'Test_rec']]], ignore_index=True)
fig2, ax2 = plt.subplots(figsize=(7, 4))
ax2.bar(combo['Model'], combo['Test_rec'])
ax2.set_ylim(0.7, 1.0)
ax2.set_ylabel('Recall (test)')
ax2.set_title('Recall: Baseline vs Model Riset (test n=184)')
for i, v in enumerate(combo['Test_rec']):
    ax2.text(i, v + 0.005, f"{v:.3f}", ha='center', fontsize=9)
fig2.tight_layout()
fig2.savefig(GAMBAR / 'riset_recall_vs_baseline.png', dpi=150)
print('saved riset_recall_vs_baseline.png')
