import pandas as pd
import sys

LABEL_FILE = 'labels.csv'

try:
    df = pd.read_csv(LABEL_FILE)

    print("--- CSV KONTROL RAPORU ---")
    print(f"'{LABEL_FILE}' dosyası başarıyla okundu.")
    print("\nPython'un gördüğü ORİJİNAL sütun adları:")

    # Sütunları liste olarak yazdır, böylece boşluklar net görünür
    print(list(df.columns))

    # Temizlenmiş hallerini de yazdıralım
    df.columns = df.columns.str.strip()
    print("\nBoşlukları TEMİZLENMİŞ sütun adları:")
    print(list(df.columns))
    print("--------------------------")

except FileNotFoundError:
    print(f"HATA: '{LABEL_FILE}' dosyası bulunamadı.")
except Exception as e:
    print(f"Bir hata oluştu: {e}")