# -*- coding: utf-8 -*-
"""
Endustriyel Anomali Tespit Sistemi - Sistem Dogrulama Testleri (Bolum 9)

Sartnamedeki 8 zorunlu senaryoyu predict.py modulu uzerinden test eder ve
sonuclari konsola + validation_results.json dosyasina yazar.
"""

import json
import numpy as np
from predict import load_artifacts, predict_record

VALIDATION_OUTPUT = "validation_results.json"


def main() -> None:
    model, scaler, config = load_artifacts()
    print("=" * 75)
    print("SİSTEM DOĞRULAMA TESTLERİ (BÖLÜM 9)")
    print(f"Kullanılan Model : {config['selected_model']} ({config['loss_function']})")
    print(f"Anomali Eşiği    : {config['threshold']:.6f}")
    print("=" * 75)

    test_cases = [
        (
            "1. Normal çalışma değerleri",
            {
                "Temperature": 50.0,
                "Vibration": 0.78,
                "Pressure": 3.5,
                "Motor_RPM": 1400.0,
                "Current": 10.0,
                "Working_Hours": 12.0,
            },
            "NORMAL",
        ),
        (
            "2. Aşırı sıcaklık",
            {
                "Temperature": 98.5,
                "Vibration": 0.90,
                "Pressure": 3.6,
                "Motor_RPM": 1420.0,
                "Current": 11.2,
                "Working_Hours": 16.0,
            },
            "ANOMALI",
        ),
        (
            "3. Yüksek titreşim",
            {
                "Temperature": 54.0,
                "Vibration": 4.2,
                "Pressure": 3.5,
                "Motor_RPM": 1450.0,
                "Current": 10.5,
                "Working_Hours": 13.0,
            },
            "ANOMALI",
        ),
        (
            "4. Negatif motor devri",
            {
                "Temperature": 50.0,
                "Vibration": 0.75,
                "Pressure": 3.4,
                "Motor_RPM": -500.0,
                "Current": 9.8,
                "Working_Hours": 10.0,
            },
            "INVALID_INPUT",
        ),
        (
            "5. Eksik sensör bilgisi",
            {
                "Temperature": 50.0,
                "Vibration": 0.75,
                # Pressure eksik
                "Motor_RPM": 1400.0,
                "Current": 9.8,
                "Working_Hours": 10.0,
            },
            "INVALID_INPUT",
        ),
        (
            "6. Sayısal sensör alanına metin girilmesi",
            {
                "Temperature": "yuksek_sicaklik",
                "Vibration": 0.80,
                "Pressure": 3.5,
                "Motor_RPM": 1400.0,
                "Current": 10.0,
                "Working_Hours": 12.0,
            },
            "INVALID_INPUT",
        ),
        (
            "7. Sensör değerlerinin tamamının sıfır olması",
            {
                "Temperature": 0.0,
                "Vibration": 0.0,
                "Pressure": 0.0,
                "Motor_RPM": 0.0,
                "Current": 0.0,
                "Working_Hours": 0.0,
            },
            "INVALID_INPUT",
        ),
    ]

    summary = []
    all_passed = True

    for title, payload, expected in test_cases:
        res = predict_record(payload, model, scaler, config)
        actual = res["prediction"] if res["is_valid"] else res["status"]
        passed = (actual == expected)
        all_passed = all_passed and passed

        extra = {}
        print(f"\n[{ 'BASARILI' if passed else 'BASARISIZ' }] {title}")
        print(f"  Beklenen : {expected} | Gerçek : {actual}")
        if res["is_valid"]:
            print(
                f"  MSE      : {res['reconstruction_error']:.6f} | "
                f"Eşik : {res['threshold']:.6f} | Oran : {res['error_ratio']:.2f}x"
            )
        else:
            for err in res["errors"]:
                print(f"  Hata Msg : {err}")

        # 7. senaryo icin ek analiz: dogrulama bypass edilirse Autoencoder'in uretecegi hata
        if title.startswith("7."):
            raw_res = predict_record(payload, model, scaler, config, reject_all_zero=False)
            extra["raw_model_if_unfiltered"] = {
                "prediction": raw_res["prediction"],
                "reconstruction_error": raw_res["reconstruction_error"],
                "error_ratio": raw_res["error_ratio"],
            }
            print(
                f"  (Ek Not) Doğrulama katmanı olmasaydı model skoru: "
                f"{raw_res['prediction']} | MSE={raw_res['reconstruction_error']:.6f} "
                f"({raw_res['error_ratio']:.2f}x eşik)"
            )

        summary.append({
            "case": title,
            "expected": expected,
            "actual": actual,
            "passed": passed,
            "result": res,
            **extra,
        })

    # 8. Senaryo: Sensor degerleri ayni, bakim ve arsiv kayitlari farkli iki makine
    shared_sensors = {
        "Temperature": 51.4,
        "Vibration": 0.82,
        "Pressure": 3.55,
        "Motor_RPM": 1415.0,
        "Current": 10.2,
        "Working_Hours": 11.5,
    }
    machine_a = {
        "Record_ID": "TEST-A",
        "Machine_ID": "MCH-01",
        **shared_sensors,
        "Maintenance_Note": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
        "Archived_Task": "A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    }
    machine_b = {
        "Record_ID": "TEST-B",
        "Machine_ID": "MCH-09",
        **shared_sensors,
        "Maintenance_Note": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi. Acil kontrol!",
        "Archived_Task": "A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
    }

    res_a = predict_record(machine_a, model, scaler, config)
    res_b = predict_record(machine_b, model, scaler, config)
    mse_diff = abs(res_a["reconstruction_error"] - res_b["reconstruction_error"])
    same_pred = (res_a["prediction"] == res_b["prediction"]) and (mse_diff == 0.0)
    all_passed = all_passed and same_pred

    title_8 = "8. Aynı sensör değerleri, farklı bakım/arşiv kayıtlarına sahip iki makine"
    print(f"\n[{ 'BASARILI' if same_pred else 'BASARISIZ' }] {title_8}")
    print(f"  Makine A ({machine_a['Machine_ID']}, A-103): Tahmin={res_a['prediction']} | MSE={res_a['reconstruction_error']:.10f}")
    print(f"  Makine B ({machine_b['Machine_ID']}, A-107): Tahmin={res_b['prediction']} | MSE={res_b['reconstruction_error']:.10f}")
    print(f"  Mutlak MSE Farkı: {mse_diff:.10f} (Beklenen: 0.0)")
    print(
        "  Açıklama: Farklılık YOKTUR. Record_ID, Machine_ID, Maintenance_Note ve Archived_Task "
        "sütunları model dışı bırakıldığı için Autoencoder yalnızca 6 sayısal sensör değerini işler."
    )

    summary.append({
        "case": title_8,
        "expected": "IDENTICAL_PREDICTION",
        "actual": "IDENTICAL_PREDICTION" if same_pred else "DIFFERENT_PREDICTION",
        "passed": same_pred,
        "machine_a": res_a,
        "machine_b": res_b,
        "mse_difference": mse_diff,
        "explanation": (
            "Farklılık yoktur; Maintenance_Note ve Archived_Task metin alanları ile kimlik sütunları "
            "ön işleme sırasında çıkarıldığı için her iki makineye özdeş sayısal vektör girer ve özdeş "
            "yeniden oluşturma hatası üretilir."
        ),
    })

    with open(VALIDATION_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print(f"GENEL DOĞRULAMA SONUCU: {sum(s['passed'] for s in summary)}/{len(summary)} test başarılı.")
    print(f"Detaylı çıktı kaydedildi: {VALIDATION_OUTPUT}")
    print("=" * 75)
    assert all_passed, "Bir veya daha fazla doğrulama testi başarısız oldu!"


if __name__ == "__main__":
    main()
