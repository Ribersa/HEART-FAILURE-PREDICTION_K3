"""Data Preparation - Heart Failure Prediction (lanjutan Laporan Tugas 1).
Sesuai rekomendasi Bab 2.5:
 a. Imputasi RestingBP==0 (1) & Cholesterol==0 (172) -> NaN -> median per kelas HeartDisease
 b. Encoding: Binary Sex/ExerciseAngina + One-Hot ChestPainType/RestingECG/ST_Slope
 c. Scaling RobustScaler pada 5 numerik kontinu
 d. Split 80:20 Stratified, random_state=42
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv('heart.csv')
print(f"Shape awal: {df.shape}")
print(f"RestingBP==0: {(df['RestingBP']==0).sum()}")
print(f"Cholesterol==0: {(df['Cholesterol']==0).sum()}")
print(f"NaN total: {df.isnull().sum().sum()}")
print(f"Duplikat: {df.duplicated().sum()}")
print(df['HeartDisease'].value_counts(normalize=True))

# 1. Ubah 0 -> NaN
df['RestingBP'] = df['RestingBP'].replace(0, np.nan)
df['Cholesterol'] = df['Cholesterol'].replace(0, np.nan)
print("\nMissing setelah 0->NaN:")
print(df.isnull().sum())

# 2. Imputasi median per kelas target
for col in ['RestingBP', 'Cholesterol']:
    medians = df.groupby('HeartDisease')[col].median()
    print(f"\nMedian {col} per kelas:\n{medians}")
    df[col] = df[col].fillna(df['HeartDisease'].map(medians))

print("\nMissing setelah imputasi:")
print(df.isnull().sum())
print("\nDeskriptif setelah imputasi:")
print(df[['Age','RestingBP','Cholesterol','MaxHR','Oldpeak']].describe().round(2))

# 3. Encoding
df_enc = df.copy()
df_enc['Sex'] = df_enc['Sex'].map({'M': 1, 'F': 0})
df_enc['ExerciseAngina'] = df_enc['ExerciseAngina'].map({'Y': 1, 'N': 0})
# FastingBS sudah 0/1, HeartDisease sudah 0/1
df_enc = pd.get_dummies(df_enc, columns=['ChestPainType', 'RestingECG', 'ST_Slope'], drop_first=False, dtype=int)
print(f"\nShape setelah encoding: {df_enc.shape}")
print(f"Kolom: {list(df_enc.columns)}")

# 4. Scaling (RobustScaler) pada 5 numerik
num_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
scaler = RobustScaler()
df_enc[num_cols] = scaler.fit_transform(df_enc[num_cols])
print("\nCenter (median) scaler:", scaler.center_)
print("Scale (IQR) scaler:", scaler.scale_)
print("\nDeskriptif setelah scaling:")
print(df_enc[num_cols].describe().round(3))

# 5. Split 80:20 stratified
X = df_enc.drop('HeartDisease', axis=1)
y = df_enc['HeartDisease']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
print("Distribusi train:", y_train.value_counts(normalize=True).round(4).to_dict())
print("Distribusi test :", y_test.value_counts(normalize=True).round(4).to_dict())
print("Jumlah train sakit/sehat:", y_train.value_counts().to_dict())
print("Jumlah test sakit/sehat:", y_test.value_counts().to_dict())

# 6. Simpan
df.to_csv('heart_cleaned.csv', index=False)  # versi imputasi, sebelum encoding/scaling (interpretable)
df_enc.to_csv('heart_prepared.csv', index=False)  # versi full siap modeling
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

# Ringkasan untuk laporan
with open('ringkasan_data_preparation.txt', 'w', encoding='utf-8') as f:
    f.write(f"Shape awal: (918, 12)\n")
    f.write(f"RestingBP==0: 1 -> NaN -> median per kelas {dict(df.groupby('HeartDisease')['RestingBP'].median() if False else {})}\n")
    f.write(f"Shape encoded: {df_enc.shape}\n")
    f.write(f"Kolom akhir ({len(X.columns)} fitur + target): {list(df_enc.columns)}\n")
    f.write(f"Train {X_train.shape} Test {X_test.shape}\n")
    f.write(f"Train dist: {y_train.value_counts(normalize=True).round(4).to_dict()}\n")
    f.write(f"Test dist: {y_test.value_counts(normalize=True).round(4).to_dict()}\n")
print("\nFile tersimpan: heart_cleaned.csv, heart_prepared.csv, X_train.csv, X_test.csv, y_train.csv, y_test.csv")
