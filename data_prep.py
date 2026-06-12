import pandas as pd
import numpy as np
import os

print("📊 Excel dosyası okunuyor, lütfen bekleyin...")
file_name = "AdventureWorks Sales.xlsx"

if not os.path.exists(file_name):
    # Eğer dosya bir üst klasördeyse onu bulmaya çalış
    if os.path.exists("../" + file_name):
        file_name = "../" + file_name
    else:
        print("❌ 'AdventureWorks Sales.xlsx' dosyası bulunamadı! Lütfen doğru klasörde olduğundan emin olun.")
        exit()

df_sales = pd.read_excel(file_name, sheet_name="Sales_data")
df_customer = pd.read_excel(file_name, sheet_name="Customer_data")
df_product = pd.read_excel(file_name, sheet_name="Product_data")
df_territory = pd.read_excel(file_name, sheet_name="Sales Territory_data")

print("🔗 Veriler birleştiriliyor (Merge)...")
df = pd.merge(df_sales, df_customer, on="CustomerKey", how="left")
df = pd.merge(df, df_product, on="ProductKey", how="left")
df = pd.merge(df, df_territory, on="SalesTerritoryKey", how="left")

print("🧹 Veri temizleme (Preprocessing) başlıyor...")
df = df[df["Customer ID"] != "[Not Applicable]"]

initial_rows = len(df)
df = df.drop_duplicates()
print(f"🔄 {initial_rows - len(df)} adet yinelenen satır silindi.")

Q1 = df['Sales Amount'].quantile(0.25)
Q3 = df['Sales Amount'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df_clean = df[(df['Sales Amount'] >= lower_bound) & (df['Sales Amount'] <= upper_bound)]
print(f"📉 Aykırı değer temizliği sonrası satır sayısı: {len(df_clean)} (Önceki: {len(df)})")

df_clean.to_csv("adventureworks_cleaned.csv", index=False)
print("💾 Temizlenmiş veri 'adventureworks_cleaned.csv' olarak kaydedildi! Hazırız.")
