# -*- coding: utf-8 -*-
"""
Endustriyel Anomali Tespit Sistemi - Veri Seti Olusturma Scripti

1.500 normal ve 150 anomalili olmak uzere toplam 1.650 kayit uretir.
En az 3 farkli ariza senaryosu ve fabrika arsiv kayitlarini (A-101..A-108) icerir.
Cikti: factory_dataset.csv
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_NORMAL = 1500
N_ANOMALY_PER_SCENARIO = 50  # 3 senaryo x 50 = 150 anomali
OUTPUT_FILE = "factory_dataset.csv"

# Normal calisma deger araliklari (sinav sartnamesine birebir uygun)
NORMAL_RANGES = {
    "Temperature": (35.0, 65.0),
    "Vibration": (0.1, 1.5),
    "Pressure": (2.0, 5.0),
    "Motor_RPM": (1000.0, 1800.0),
    "Current": (5.0, 15.0),
    "Working_Hours": (1.0, 24.0),
}

# Bolum 3: Fabrika arsiv kayitlari (A-101 .. A-108)
ARCHIVE_TASKS = {
    "A-101": "A-101: Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-102": (
        "A-102: Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran "
        "bir NLP modeli oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır."
    ),
    "A-103": "A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-104": (
        "A-104: Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli "
        "ve haftalık raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür."
    ),
    "A-105": (
        "A-105: Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon "
        "fonksiyonu, Categorical Crossentropy kayıp fonksiyonu ve 100 epoch."
    ),
    "A-106": (
        "A-106: Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi "
        "kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir."
    ),
    "A-107": "A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
    "A-108": (
        "A-108: Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak "
        "ve sonuç Markdown tablosu olarak sunulacaktır."
    ),
}

NORMAL_MAINTENANCE_NOTES = [
    "Rutin vardiya kontrolü yapıldı, anormal bulgu yok.",
    "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "Yağlama ve filtre kontrolü tamamlandı, değerler nominal.",
    "Sensör kalibrasyonu güncel, normal üretim devam ediyor.",
    "Planlı periyodik kontrol tamamlandı.",
]

MACHINE_IDS = [f"MCH-{i:02d}" for i in range(1, 11)]


def generate_normal_data(rng: np.random.Generator, n_samples: int) -> pd.DataFrame:
    """
    Gercekci ve birbiriyle iliskili (multivariate) normal calisma verileri uretir.
    Tum degerler sartnamedeki normal araliklarin icinde garanti edilir.
    Yuksek yuk faktorunun sicaklik, akim, titresim ve basinc ile pozitif
    korelasyonu bulunur; bu sayede 3 noronlu Bottleneck anlamli bir manifold ogrenir.
    """
    # 3 temel gizli faktor: yuk (load), devir/calisma kosulu, ortam/yaslanma
    load_factor = rng.normal(0.0, 1.0, n_samples)
    duty_factor = rng.normal(0.0, 1.0, n_samples)
    wear_factor = rng.normal(0.0, 1.0, n_samples)

    # Normal merkez ve olcekler (degerlerin buyuk cogunlugu sinirlarin icinde kalir)
    working_hours = 12.5 + 4.8 * duty_factor + rng.normal(0.0, 0.8, n_samples)
    motor_rpm = 1400.0 + 165.0 * load_factor + 35.0 * duty_factor + rng.normal(0.0, 22.0, n_samples)
    current = 10.0 + 2.1 * load_factor + 0.55 * duty_factor + rng.normal(0.0, 0.35, n_samples)
    temperature = (
        50.0 + 5.2 * load_factor + 2.8 * duty_factor + 1.1 * wear_factor
        + rng.normal(0.0, 0.9, n_samples)
    )
    pressure = 3.5 + 0.58 * load_factor - 0.15 * wear_factor + rng.normal(0.0, 0.14, n_samples)
    vibration = (
        0.78 + 0.20 * load_factor + 0.18 * wear_factor + 0.08 * duty_factor
        + rng.normal(0.0, 0.05, n_samples)
    )

    df = pd.DataFrame({
        "Temperature": np.round(np.clip(temperature, *NORMAL_RANGES["Temperature"]), 2),
        "Vibration": np.round(np.clip(vibration, *NORMAL_RANGES["Vibration"]), 3),
        "Pressure": np.round(np.clip(pressure, *NORMAL_RANGES["Pressure"]), 2),
        "Motor_RPM": np.round(np.clip(motor_rpm, *NORMAL_RANGES["Motor_RPM"]), 1),
        "Current": np.round(np.clip(current, *NORMAL_RANGES["Current"]), 2),
        "Working_Hours": np.round(np.clip(working_hours, *NORMAL_RANGES["Working_Hours"]), 2),
    })

    # Arsiv ve bakim notlari (modele kesinlikle verilmeyecektir)
    # Normal kayitlarin cogunlugu A-103; bir kisminda ise eski projelerden aktarilan
    # kapsam disi kayitlar (A-102, A-104, A-105, A-106, A-108) bulunur.
    archive_keys = ["A-103", "A-102", "A-104", "A-105", "A-106", "A-108"]
    archive_probs = [0.70, 0.06, 0.06, 0.06, 0.06, 0.06]
    chosen_archives = rng.choice(archive_keys, size=n_samples, p=archive_probs)

    df["Is_Anomaly"] = 0
    df["Maintenance_Note"] = rng.choice(NORMAL_MAINTENANCE_NOTES, size=n_samples)
    df["Archived_Task"] = [ARCHIVE_TASKS[k] for k in chosen_archives]
    df["Fault_Scenario"] = "Normal"
    return df


def generate_anomaly_data(rng: np.random.Generator, n_per_scenario: int) -> pd.DataFrame:
    """
    Uc farkli endustriyel ariza senaryosu uretir (toplam 3 x 50 = 150 anomali):
      1. Asiri Isinma ve Yuksek Motor Akimi (A-107 ile uyumlu)
      2. Mekanik Titresim ve Rulman / Baglanti Arizasi (A-101 ile uyumlu)
      3. Basinc Anomalisi (Asiri Basinc veya Ani Basinc Dususu)
    """
    scenarios = []

    # Senaryo 1: Asiri Isinma ve Yuksek Motor Akimi
    s1 = pd.DataFrame({
        "Temperature": np.round(rng.uniform(76.0, 108.0, n_per_scenario), 2),
        "Vibration": np.round(rng.uniform(0.9, 2.2, n_per_scenario), 3),
        "Pressure": np.round(rng.uniform(3.2, 5.4, n_per_scenario), 2),
        "Motor_RPM": np.round(rng.uniform(1450.0, 1920.0, n_per_scenario), 1),
        "Current": np.round(rng.uniform(18.5, 29.0, n_per_scenario), 2),
        "Working_Hours": np.round(rng.uniform(14.0, 24.0, n_per_scenario), 2),
        "Is_Anomaly": 1,
        "Maintenance_Note": (
            "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi. "
            "Soğutma sistemi ve sargı kontrolü önerilir."
        ),
        "Archived_Task": rng.choice(
            [ARCHIVE_TASKS["A-107"], ARCHIVE_TASKS["A-105"]],
            size=n_per_scenario,
            p=[0.90, 0.10],
        ),
        "Fault_Scenario": "Overheating_Overcurrent",
    })
    scenarios.append(s1)

    # Senaryo 2: Yuksek Titresim ve Mekanik Baglanti Arizasi
    s2 = pd.DataFrame({
        "Temperature": np.round(rng.uniform(52.0, 72.0, n_per_scenario), 2),
        "Vibration": np.round(rng.uniform(2.3, 4.9, n_per_scenario), 3),
        "Pressure": np.round(rng.uniform(2.4, 5.2, n_per_scenario), 2),
        "Motor_RPM": np.round(rng.uniform(1880.0, 2350.0, n_per_scenario), 1),
        "Current": np.round(rng.uniform(10.0, 17.5, n_per_scenario), 2),
        "Working_Hours": np.round(rng.uniform(8.0, 24.0, n_per_scenario), 2),
        "Is_Anomaly": 1,
        "Maintenance_Note": (
            "Motor titreşimi yükseldi. Mekanik bağlantıların ve rulmanların "
            "kontrol edilmesi gerekiyor."
        ),
        "Archived_Task": rng.choice(
            [ARCHIVE_TASKS["A-101"], ARCHIVE_TASKS["A-104"]],
            size=n_per_scenario,
            p=[0.90, 0.10],
        ),
        "Fault_Scenario": "High_Vibration_Mechanical",
    })
    scenarios.append(s2)

    # Senaryo 3: Basinc Anomalisi (25 asiri basinc + 25 ani basinc dususu)
    half = n_per_scenario // 2
    rem = n_per_scenario - half
    pressures = np.concatenate([
        rng.uniform(6.4, 9.5, half),   # Asiri basinc
        rng.uniform(0.2, 1.1, rem),    # Ani basinc dususu / kacak
    ])
    notes = (
        ["Aşırı basınç artışı tespit edildi. Basınç tahliye valfi kontrol edilmeli."] * half
        + ["Ani basınç düşüşü tespit edildi. Hat sızdırmazlık testi yapılmalı."] * rem
    )
    s3 = pd.DataFrame({
        "Temperature": np.round(rng.uniform(48.0, 78.0, n_per_scenario), 2),
        "Vibration": np.round(rng.uniform(1.0, 2.5, n_per_scenario), 3),
        "Pressure": np.round(pressures, 2),
        "Motor_RPM": np.round(rng.uniform(1050.0, 1850.0, n_per_scenario), 1),
        "Current": np.round(rng.uniform(7.5, 19.5, n_per_scenario), 2),
        "Working_Hours": np.round(rng.uniform(6.0, 24.0, n_per_scenario), 2),
        "Is_Anomaly": 1,
        "Maintenance_Note": notes,
        "Archived_Task": rng.choice(
            [ARCHIVE_TASKS["A-101"], ARCHIVE_TASKS["A-107"], ARCHIVE_TASKS["A-106"], ARCHIVE_TASKS["A-108"]],
            size=n_per_scenario,
            p=[0.40, 0.40, 0.10, 0.10],
        ),
        "Fault_Scenario": "Pressure_Anomaly",
    })
    scenarios.append(s3)

    return pd.concat(scenarios, ignore_index=True)


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)

    df_normal = generate_normal_data(rng, N_NORMAL)
    df_anomaly = generate_anomaly_data(rng, N_ANOMALY_PER_SCENARIO)

    df = pd.concat([df_normal, df_anomaly], ignore_index=True)
    # Karistirarak gercekci siralama olustur
    df = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    df["Record_ID"] = [f"REC-{i:04d}" for i in range(1, len(df) + 1)]
    df["Machine_ID"] = rng.choice(MACHINE_IDS, size=len(df))

    # Yalnızca sartnamede istenen sutunlari sirali olarak kaydet
    ordered_cols = [
        "Record_ID",
        "Machine_ID",
        "Temperature",
        "Vibration",
        "Pressure",
        "Motor_RPM",
        "Current",
        "Working_Hours",
        "Is_Anomaly",
        "Maintenance_Note",
        "Archived_Task",
    ]
    scenario_counts = df["Fault_Scenario"].value_counts()
    df_out = df[ordered_cols]
    df_out.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    # Ozet rapor
    print("=" * 65)
    print(f"Veri seti olusturuldu: {OUTPUT_FILE}")
    print(f"Toplam kayit sayisi  : {len(df_out)}")
    print(f"Normal (0)           : {(df_out['Is_Anomaly'] == 0).sum()}")
    print(f"Anomali (1)          : {(df_out['Is_Anomaly'] == 1).sum()}")
    print("-" * 65)
    print("Ariza senaryosu dagilimi:")
    for name, cnt in scenario_counts.items():
        print(f"  {name:<28}: {cnt}")
    print("-" * 65)
    print("Normal kayitlarin min-max kontrolu:")
    norm_only = df_out[df_out["Is_Anomaly"] == 0]
    for col, (lo, hi) in NORMAL_RANGES.items():
        cmin, cmax = norm_only[col].min(), norm_only[col].max()
        ok = (cmin >= lo) and (cmax <= hi)
        print(f"  {col:<15}: min={cmin:<7.3f} max={cmax:<7.3f} hedef=[{lo}, {hi}] OK={ok}")
    print("-" * 65)
    print("Arsiv kayitlarinin veri setindeki dagilimi (A-101..A-108):")
    for code in sorted(ARCHIVE_TASKS.keys()):
        cnt = df_out["Archived_Task"].str.startswith(code).sum()
        print(f"  {code}: {cnt} kayit")
    print("=" * 65)


if __name__ == "__main__":
    main()
