import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import pickle

print("🤖 [CLASSIFICATION] Dengeli model hazırlanıyor...")
df = pd.read_csv("adventureworks_cleaned.csv")

# Hedef Değişkeni
df['Target_Buy'] = np.where(df['Category'] == 'Bikes', 1, 0)

feature_cols = ['City', 'State-Province', 'Country-Region', 'Group']

encoders = {}
for col in feature_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

X = df[feature_cols]
y = df['Target_Buy']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("🌲 Random Forest Classifier 'Dengeli Modda' eğitiliyor...")
# class_weight='balanced' ekleyerek yapay zekanın adil öğrenmesini sağlıyoruz
rf_model = RandomForestClassifier(n_estimators=150, random_state=42, max_depth=12, class_weight='balanced')
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)

print("\n📊 === YENİ VE DÜZELTİLMİŞ MODEL BAŞARI RAPORU ===")
print(f"Genel Doğruluk Skoru (Accuracy): {accuracy_score(y_test, y_pred):.2f}")
print("\nDetaylı Matris:")
print(classification_report(y_test, y_pred, target_names=['Not Buy (Bisiklet Almaz)', 'Buy (Bisiklet Alır)']))

import os
os.makedirs("outputs", exist_ok=True)

with open("outputs/rf_classifier.pickle", "wb") as f:
    pickle.dump(rf_model, f)
    
with open("outputs/encoders.pickle", "wb") as f:
    pickle.dump(encoders, f)

print("\n💾 Gerçekçi ve dengeli model başarıyla güncellendi!")
