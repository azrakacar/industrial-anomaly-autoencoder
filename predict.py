# -*- coding: utf-8 -*-
"""
Endustriyel Anomali Tespit Sistemi - Tahmin ve Giris Dogrulama Modulu

Kaydedilen modeli (anomaly_model.keras), olceklendiriciyi (scaler.joblib) ve
esik degerini (config.json) egitim tekrarlanmadan yukler; kontrollu giris
dogrulamasi ile anomali tahmini gerceklestirir.
"""

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "anomaly_model.keras")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.joblib")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")

# Fiziksel olarak negatif olamayacak sensor alanlari
NON_NEGATIVE_SENSORS = {"Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"}


def load_artifacts(
    model_path: str = MODEL_PATH,
    scaler_path: str = SCALER_PATH,
    config_path: str = CONFIG_PATH,
) -> Tuple[keras.Model, Any, Dict[str, Any]]:
    """Kaydedilmis model, olceklendirici ve yapilandirma dosyasini yukler."""
    for p in (model_path, scaler_path, config_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Gerekli dosya bulunamadi: {p}")

    model = keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return model, scaler, config


def validate_sensor_input(
    record: Any,
    feature_cols: List[str],
    reject_all_zero: bool = True,
) -> Tuple[bool, List[str], Optional[Dict[str, float]]]:
    """
    Girdi verisini kontrollu sekilde dogrular.
    Yalnizca feature_cols icindeki sayisal sensor ozelliklerini denetler;
    Maintenance_Note, Archived_Task, Record_ID, Machine_ID gibi alanlar yoksayilir.
    """
    errors: List[str] = []

    if not isinstance(record, dict):
        return False, ["Girdi verisi sözlük (dict/JSON nesnesi) formatında olmalıdır."], None

    clean_values: Dict[str, float] = {}

    for col in feature_cols:
        if col not in record:
            errors.append(f"Eksik sensör alanı: '{col}' bilgisi girilmedi.")
            continue

        raw_val = record[col]

        if raw_val is None:
            errors.append(f"Eksik sensör değeri: '{col}' alanı boş (None).")
            continue

        if isinstance(raw_val, bool):
            errors.append(f"Geçersiz veri tipi: '{col}' alanı mantıksal değer (bool) olamaz.")
            continue

        if isinstance(raw_val, str) and raw_val.strip() == "":
            errors.append(f"Eksik sensör değeri: '{col}' alanı boş metin.")
            continue

        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(
                f"Geçersiz sayısal değer: '{col}' alanına metin veya sayısal olmayan değer girildi ({raw_val!r})."
            )
            continue

        if math.isnan(num_val) or math.isinf(num_val):
            errors.append(f"Geçersiz sensör değeri: '{col}' alanı NaN veya sonsuz olamaz.")
            continue

        if col in NON_NEGATIVE_SENSORS and num_val < 0:
            errors.append(
                f"Fiziksel olarak geçersiz değer: '{col}' negatif olamaz ({num_val})."
            )
            continue

        clean_values[col] = num_val

    if errors:
        return False, errors, None

    if reject_all_zero and all(v == 0.0 for v in clean_values.values()):
        return (
            False,
            [
                "Tüm sensör değerleri sıfır (0.0) girildi. "
                "Bu durum sensör bağlantı kopukluğu, ölçüm hatası veya kapalı makineyi işaret eder."
            ],
            clean_values,
        )

    return True, [], clean_values


def compute_reconstruction_mse(x_scaled: np.ndarray, x_hat: np.ndarray) -> np.ndarray:
    """Ortak yeniden olusturma hatasi yontemi: ornek basina MSE."""
    return np.mean(np.square(x_scaled - x_hat), axis=1)


def predict_record(
    record: Dict[str, Any],
    model: keras.Model,
    scaler: Any,
    config: Dict[str, Any],
    reject_all_zero: bool = True,
) -> Dict[str, Any]:
    """Tek bir makine kaydi icin anomali tahmini uretir."""
    feature_cols = config["feature_columns"]
    threshold = float(config["threshold"])

    is_valid, errors, clean_values = validate_sensor_input(
        record, feature_cols=feature_cols, reject_all_zero=reject_all_zero
    )

    if not is_valid:
        return {
            "status": "INVALID_INPUT",
            "is_valid": False,
            "errors": errors,
            "prediction": None,
            "is_anomaly": None,
            "reconstruction_error": None,
            "threshold": threshold,
            "error_ratio": None,
            "used_features": feature_cols,
            "model_name": config.get("selected_model"),
        }

    # Yalnizca 6 sayisal sensor ozelligi modele verilir
    vector = np.array([[clean_values[col] for col in feature_cols]], dtype=np.float32)
    x_scaled = scaler.transform(vector)
    x_hat = model.predict(x_scaled, verbose=0)
    mse = float(compute_reconstruction_mse(x_scaled, x_hat)[0])
    is_anomaly = bool(mse > threshold)

    return {
        "status": "OK",
        "is_valid": True,
        "errors": [],
        "prediction": "ANOMALI" if is_anomaly else "NORMAL",
        "is_anomaly": is_anomaly,
        "reconstruction_error": mse,
        "threshold": threshold,
        "error_ratio": float(mse / threshold) if threshold > 0 else None,
        "used_features": feature_cols,
        "model_name": config.get("selected_model"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kaydedilmiş Autoencoder modeli ile endüstriyel anomali tahmini yapar."
    )
    parser.add_argument(
        "--json",
        dest="json_input",
        type=str,
        default=None,
        help="JSON formatında tekil sensör kaydı (ör. '{\"Temperature\":50, ...}')",
    )
    args = parser.parse_args()

    model, scaler, config = load_artifacts()
    print(f"Model yuklendi : {config['selected_model']} ({config['loss_function']})")
    print(f"Anomali esigi  : {config['threshold']:.6f} (p{config['threshold_percentile']:.0f} Val MSE)")
    print(f"Ozellikler     : {config['feature_columns']}")
    print("-" * 65)

    if args.json_input:
        try:
            payload = json.loads(args.json_input)
        except json.JSONDecodeError as exc:
            print(f"[HATA] Gecersiz JSON girisi: {exc}")
            return
        result = predict_record(payload, model, scaler, config)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    # Varsayilan ornek calistirma
    samples = [
        (
            "Ornek Normal Kayit",
            {
                "Record_ID": "DEMO-01",
                "Machine_ID": "MCH-01",
                "Temperature": 50.2,
                "Vibration": 0.78,
                "Pressure": 3.5,
                "Motor_RPM": 1410,
                "Current": 10.1,
                "Working_Hours": 12.0,
                "Maintenance_Note": "Rutin kontrol normal.",
                "Archived_Task": "A-103",
            },
        ),
        (
            "Ornek Anomali Kayit (Asiri Isinma & Yuksek Akim)",
            {
                "Record_ID": "DEMO-02",
                "Machine_ID": "MCH-04",
                "Temperature": 96.5,
                "Vibration": 1.65,
                "Pressure": 4.2,
                "Motor_RPM": 1680,
                "Current": 25.4,
                "Working_Hours": 21.0,
                "Maintenance_Note": "Yuksek sicaklik ve akim uyarisi.",
                "Archived_Task": "A-107",
            },
        ),
    ]

    for title, sample in samples:
        res = predict_record(sample, model, scaler, config)
        print(f"{title}:")
        print(
            f"  Tahmin={res['prediction']} | MSE={res['reconstruction_error']:.6f} | "
            f"Esik={res['threshold']:.6f} | Oran={res['error_ratio']:.2f}x"
        )


if __name__ == "__main__":
    main()
