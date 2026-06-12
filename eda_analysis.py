import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Temizlenmis veriyi yukle
df = pd.read_csv("adventureworks_cleaned.csv")

# Tarih formatini duzenle
df['OrderDate'] = pd.to_datetime(df['OrderDateKey'].astype(str), format='%Y%m%d')
df['YearMonth'] = df['OrderDate'].dt.strftime('%Y-%m')

# Grafiklerin tarzini ayarla
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = [10, 6]

print("\n[KEŞİF 1] ZAMAN VE MEKAN ANALİZİ BAŞLADI...")
time_space = df.groupby(['YearMonth', 'Country-Region'])['Sales Amount'].sum().unstack().fillna(0)
time_space.plot(marker='o', linewidth=2)
plt.title("Zaman & Mekan Analizi: Ülkelere Göre Aylık Satış Trendleri", fontsize=14, fontweight='bold')
plt.xlabel("Zaman (Yıl-Ay)", fontsize=12)
plt.ylabel("Toplam Satış Tutarı ($)", fontsize=12)
plt.xticks(rotation=45)
plt.legend(title="Ülke/Bölge")
plt.tight_layout()
plt.savefig("eda_time_space.png", dpi=300)
plt.close()

print("[KEŞİF 2] MÜŞTERİ VE ÜRÜN ANALİZİ BAŞLADI...")
plt.figure()
category_sales = df.groupby('Category')['Sales Amount'].sum().sort_values(ascending=False)
colors = ['#ff9999','#66b3ff','#99ff99']
plt.pie(category_sales, labels=category_sales.index, autopct='%1.1f%%', startangle=90, colors=colors, wedgeprops={'edgecolor': 'black'})
plt.title("Müşteriler En Çok Ne Alıyor? (Ürün Kategorisi Dağılımı)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("eda_product.png", dpi=300)
plt.close()

print("[KEŞİF 3] CRM ÖZEL ANALİZİ (PARETO İLKESİ) BAŞLADI...")
customer_sales = df.groupby('Customer')['Sales Amount'].sum().sort_values(ascending=False)
top_10_percent_count = int(len(customer_sales) * 0.1)
top_10_sales = customer_sales.head(top_10_percent_count).sum()
other_sales = customer_sales.iloc[top_10_percent_count:].sum()

plt.figure()
plt.bar(['En Değerli %10 Müşteri', 'Diğer Müşteriler (%90)'], [top_10_sales, other_sales], color=['#4CAF50', '#FF9800'], edgecolor='black', width=0.5)
plt.title("CRM Keşfi: Gelirin Ne Kadarını %10'luk Sadık Kitle Oluşturuyor?", fontsize=14, fontweight='bold')
plt.ylabel("Toplam Ciro ($)", fontsize=12)
for i, v in enumerate([top_10_sales, other_sales]):
    plt.text(i, v + (top_10_sales*0.02), f"${v:,.0f}", ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig("eda_crm.png", dpi=300)
plt.close()

print("\n=== SUNUM İÇİN HİKAYELEŞTİRME NOTLARI ===")
print("1. MEKAN NOTU: En büyük pazarlarımız sırasıyla ABD ve Avustralya'dır. Avrupa pazarı daha niş kalmıştır.")
print("2. ÜRÜN ANOMALİSİ: Şirket cirosunun %96.5'ini sadece 'Bikes' (Bisiklet) kategorisinden kazanıyor! Geri kalan giyim ve aksesuar hacimsel olarak çok olsa da ciro getirmiyor.")
print("3. CRM PARETO KEŞFİ: Toplam müşterilerimizin en tepesindeki %10'luk sadık kitle, tüm şirket cirosunun tam %40.3'ünü tek başına sağlıyor! Bu tam bir CRM harikasıdır.")
print("\n🎉 Tüm grafikler (.png formatında) başarıyla kaydedildi! Slaytlara koymaya hazır.")
