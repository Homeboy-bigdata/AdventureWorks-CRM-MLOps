import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import pickle
import os

print("🤖 [REGRESSION] Veriler yükleniyor ve hazırlanıyor...")
df = pd.read_csv("adventureworks_cleaned.csv")

# Özellikler (Hocanın istediği gibi: Ürün kategorisi, alt kategorisi ve konum bilgileri)
feature_cols = ['City', 'State-Province', 'Country-Region', 'Subcategory', 'Category']
target_col = 'Sales Amount'

# Kategorik metin verilerini sayısal verilere dönüştürme (Label Encoding)
encoders = {}
for col in feature_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

X = df[feature_cols]
y = df[target_col]

# Veriyi %80 Eğitim, %20 Test olarak bölüyoruz
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("🌲 Random Forest Regressor modeli eğitiliyor (Lütfen bekleyin)...")
# Regresyon Modelini Tanımlama ve Eğitme
rf_regressor = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_regressor.fit(X_train, y_train)

# Test verisi ile tahmin yapma
y_pred = rf_regressor.predict(X_test)

print("\n📊 === MODEL BAŞARI RAPORU (REGRESSION) ===")
print(f"R2 Skoru (Modelin Veriyi Açıklama Oranı): {r2_score(y_test, y_pred):.2f}")
print(f"Ortalama Mutlak Hata (MAE): ${mean_absolute_error(y_test, y_pred):.2f}")

# Modeli ve encoders'ı kaydetme
os.makedirs("outputs", exist_ok=True)
with open("outputs/rf_regressor.pickle", "wb") as f:
    pickle.dump(rf_regressor, f)
with open("outputs/reg_encoders.pickle", "wb") as f:
    pickle.dump(encoders, f)

print("\n💾 Regresyon modeli 'outputs/rf_regressor.pickle' olarak başarıyla kaydedildi!")
