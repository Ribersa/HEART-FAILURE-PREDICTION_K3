"""Modeling baseline - Heart Failure Prediction. Train 6 model, eval di test terkunci."""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay)
import numpy as np

X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv').squeeze('columns')
y_test = pd.read_csv('y_test.csv').squeeze('columns')
print(f"Train {X_train.shape} Test {X_test.shape}")

models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=9),
    'SVM_RBF': SVC(kernel='rbf', C=1.0, probability=True, random_state=42),
    'DecisionTree': DecisionTreeClassifier(max_depth=6, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=2, random_state=42),
    'HistGradientBoosting': HistGradientBoostingClassifier(random_state=42),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, m in models.items():
    cvres = cross_validate(m, X_train, y_train, cv=cv, scoring=['accuracy','recall','roc_auc'])
    m.fit(X_train, y_train)
    yp = m.predict(X_test)
    pr = m.predict_proba(X_test)[:,1] if hasattr(m, 'predict_proba') else m.decision_function(X_test)
    rows.append({
        'Model': name,
        'CV_acc': cvres['test_accuracy'].mean(),
        'CV_recall': cvres['test_recall'].mean(),
        'CV_auc': cvres['test_roc_auc'].mean(),
        'Test_acc': accuracy_score(y_test, yp),
        'Test_prec': precision_score(y_test, yp),
        'Test_rec': recall_score(y_test, yp),
        'Test_f1': f1_score(y_test, yp),
        'Test_auc': roc_auc_score(y_test, pr),
        'FN': int(confusion_matrix(y_test, yp)[1,0]),
        'FP': int(confusion_matrix(y_test, yp)[0,1]),
    })
    print(f"{name}: acc={rows[-1]['Test_acc']:.3f} rec={rows[-1]['Test_rec']:.3f} auc={rows[-1]['Test_auc']:.3f} FN={rows[-1]['FN']}")

res = pd.DataFrame(rows).sort_values('Test_rec', ascending=False)
res.to_csv('tabel_perbandingan_model.csv', index=False)
print(res.round(3).to_string())

# Plot ROC semua model
fig, ax = plt.subplots(figsize=(7,5))
for name, m in models.items():
    # refit sudah dilakukan; pakai ulang
    m2 = m
    if hasattr(m2, 'predict_proba'):
        RocCurveDisplay.from_estimator(m2, X_test, y_test, name=name, ax=ax)
    else:
        RocCurveDisplay.from_estimator(m2, X_test, y_test, name=name, ax=ax)
ax.plot([0,1],[0,1],'k--')
ax.set_title('ROC Curve - Test Set (n=184)')
fig.tight_layout(); fig.savefig('bab4_roc.png', dpi=150)
print('saved bab4_roc.png')

# Confusion matrix model terbaik (recall tertinggi)
best = res.iloc[0]['Model']
bm = models[best]; cm = confusion_matrix(y_test, bm.predict(X_test))
fig2, ax2 = plt.subplots(figsize=(4,4))
ax2.imshow(cm)
ax2.set_title(f'Confusion Matrix Test - {best}')
ax2.set_xlabel('Prediksi'); ax2.set_ylabel('Aktual')
for i in range(2):
    for j in range(2):
        ax2.text(j, i, cm[i,j], ha='center', va='center', fontsize=16, color='white', fontweight='bold')
fig2.tight_layout(); fig2.savefig('bab4_cm_best.png', dpi=150)
print(f'best={best} saved bab4_cm_best.png')

# Feature importance RF
rf = models['RandomForest']
imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
imp.to_csv('feature_importance_rf.csv')
fig3, ax3 = plt.subplots(figsize=(7,5))
imp.head(10).plot.barh(ax=ax3)
ax3.invert_yaxis(); ax3.set_title('Top-10 Feature Importance (RandomForest)')
fig3.tight_layout(); fig3.savefig('bab4_importance.png', dpi=150)
print('saved bab4_importance.png')
print(imp.head(10).round(4).to_string())
