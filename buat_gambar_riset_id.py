"""Regenerasi gambar Subbab 4.5 dengan judul bahasa Indonesia.

Model, hiperparameter, dan split identik dengan riset_model.py, sehingga
angka yang dihasilkan sama dengan tabel_riset_model.csv.
Output: 03_Gambar/gambar_4_4_roc_riset.png, 03_Gambar/gambar_4_5_recall.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import RocCurveDisplay, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent
DS = BASE
GAMBAR = BASE / '03_Gambar'
TABEL = BASE / '04_Hasil_Tabel'
GAMBAR.mkdir(exist_ok=True)

X_train = pd.read_csv(DS / 'X_train.csv')
X_test = pd.read_csv(DS / 'X_test.csv')
y_train = pd.read_csv(DS / 'y_train.csv').squeeze('columns')
y_test = pd.read_csv(DS / 'y_test.csv').squeeze('columns')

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

fitted, recalls = {}, {}
for name, m in models.items():
    m.fit(X_train, y_train)
    fitted[name] = m
    recalls[name] = round(float(recall_score(y_test, m.predict(X_test))), 4)
    print(f'{name}: recall={recalls[name]:.3f}')

# cek agar gambar tidak menyimpang dari tabel hasil
acuan = pd.read_csv(TABEL / 'tabel_riset_model.csv').set_index('Model')['Test_rec']
for name, val in recalls.items():
    assert abs(val - float(acuan[name])) < 1e-3, f'{name} bergeser: {val} vs {acuan[name]}'
print('Cek angka vs tabel_riset_model.csv: cocok')

# ---------- Gambar 4.4 ----------
fig, ax = plt.subplots(figsize=(7, 5))
for name, m in fitted.items():
    RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], 'k--', label='Peluang acak')
ax.set_xlabel('Rasio Positif Palsu (False Positive Rate)')
ax.set_ylabel('Rasio Positif Benar (True Positive Rate)')
ax.set_title('Kurva ROC Empat Model Perluasan (Data Uji n=184)')
ax.legend(loc='lower right')
fig.tight_layout()
fig.savefig(GAMBAR / 'gambar_4_4_roc_riset.png', dpi=150)
print('saved gambar_4_4_roc_riset.png')

# ---------- Gambar 4.5 ----------
base = pd.read_csv(BASE / 'tabel_perbandingan_model.csv')
base = base.sort_values('Test_rec', ascending=False).head(2)
label_map = {'RandomForest': 'Random Forest', 'LogisticRegression': 'Logistik'}
labels = [label_map.get(m, m) for m in base['Model']] + list(fitted)
values = list(base['Test_rec']) + [recalls[n] for n in fitted]

fig2, ax2 = plt.subplots(figsize=(7, 4))
bars = ax2.bar(labels, values, color=['#1f4e79', '#1f4e79', '#c00000', '#c00000', '#c00000', '#c00000'])
ax2.set_ylim(0.7, 1.0)
ax2.set_ylabel('Recall (data uji)')
ax2.set_title('Recall Baseline vs Model Perluasan (Data Uji n=184)')
ax2.tick_params(axis='x', labelrotation=15)
for bar, v in zip(bars, values):
    ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f'{v:.3f}',
             ha='center', fontsize=9)
fig2.tight_layout()
fig2.savefig(GAMBAR / 'gambar_4_5_recall.png', dpi=150)
print('saved gambar_4_5_recall.png')
