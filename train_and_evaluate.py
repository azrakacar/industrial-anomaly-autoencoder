# -*- coding: utf-8 -*-
"""
Endustriyel Anomali Tespit Sistemi - Egitim, Deney ve Degerlendirme Scripti

Kapsam:
  - Bolum 4: Veri on isleme (sutun secimi, bolme, olceklendirme, boyut dogrulama)
  - Bolum 5: Autoencoder mimarisi (matematiksel parametre hesabi + model.summary)
  - Bolum 6: 3 kayip fonksiyonu deneyi (MSE, MAE, Huber delta=1.0) - ayni baslangic agirliklari
  - Bolum 7: Anomali tespiti (dogrulama kumesinde ortak MSE, %95 yuzdelik esik)
  - Bolum 8: Performans analizi, Confusion Matrix, results.csv ve grafikler
  - Bolum 10: En iyi modeli kaydetme (anomaly_model.keras, scaler.joblib, config.json)
              ve yeniden yukleme dogrulamasi
"""

import json
import math
import os
import random
import time
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# --------------------------
# Sabitler ve Yapilandirma
# --------------------------
SEED = 42
DATASET_PATH = "factory_dataset.csv"
PLOTS_DIR = "plots"
RESULTS_CSV = "results.csv"
MODEL_PATH = "anomaly_model.keras"
SCALER_PATH = "scaler.joblib"
CONFIG_PATH = "config.json"
TRAINING_HISTORY_PATH = "training_history.json"

FEATURE_COLS = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
]

EXCLUDED_COLS = {
    "Record_ID": "Yalnızca benzersiz satır kimliğidir; sensör davranışı veya arıza örüntüsü içermez.",
    "Machine_ID": "Makine etiketi/kimliğidir; ezberlemeyi önlemek ve genellenebilir anomali tespiti için dışarıda bırakılmıştır.",
    "Is_Anomaly": "Hedef/etiket sütunudur; Autoencoder denetimsiz (yalnızca normal veriyle) öğrenir ve veri sızıntısı olmaması için kullanılmaz.",
    "Maintenance_Note": "Metin tabanlı bakım açıklamasıdır; sayısal sensör değildir ve etiketi doğrudan ele verebilecek ifadeler içerir (veri sızıntısı riski).",
    "Archived_Task": "Önceki projelerden aktarılan karma/ilgisiz arşiv metinleridir (A-102, A-104, A-105, A-106, A-108); güncel model yalnızca sensör özelliklerinden öğrenmelidir.",
}

NORMAL_RANGES = {
    "Temperature": [35.0, 65.0],
    "Vibration": [0.1, 1.5],
    "Pressure": [2.0, 5.0],
    "Motor_RPM": [1000.0, 1800.0],
    "Current": [5.0, 15.0],
    "Working_Hours": [1.0, 24.0],
}

LEARNING_RATE = 0.001
EPOCHS = 20
BATCH_SIZE = 32
HUBER_DELTA = 1.0
THRESHOLD_PERCENTILE = 95.0


def set_global_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_autoencoder(input_dim: int = 6) -> keras.Model:
    """
    Sartnameye uygun simetrik Autoencoder mimarisi:
      Encoder: Input(6) -> Dense(64, relu) -> Dense(32, relu) -> Dense(16, relu) -> Bottleneck(3, linear)
      Decoder: Dense(16, relu) -> Dense(32, relu) -> Dense(64, relu) -> Output(6, linear)

    StandardScaler ile olceklenmis veriler negatif ve pozitif reel sayilar icerdigi icin
    cikis ve bottleneck katmanlarinda 'linear' aktivasyon kullanilmistir.
    """
    inputs = keras.Input(shape=(input_dim,), name="sensor_input")

    # Encoder
    x = layers.Dense(64, activation="relu", name="encoder_dense_64")(inputs)
    x = layers.Dense(32, activation="relu", name="encoder_dense_32")(x)
    x = layers.Dense(16, activation="relu", name="encoder_dense_16")(x)
    bottleneck = layers.Dense(3, activation="linear", name="bottleneck_3")(x)

    # Decoder
    x = layers.Dense(16, activation="relu", name="decoder_dense_16")(bottleneck)
    x = layers.Dense(32, activation="relu", name="decoder_dense_32")(x)
    x = layers.Dense(64, activation="relu", name="decoder_dense_64")(x)
    outputs = layers.Dense(input_dim, activation="linear", name="reconstruction_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="industrial_autoencoder")
    return model


def verify_parameter_count(model: keras.Model) -> int:
    """Parametre sayisini matematiksel olarak hesaplar ve model.summary ile dogrular."""
    layer_dims = [(6, 64), (64, 32), (32, 16), (16, 3), (3, 16), (16, 32), (32, 64), (64, 6)]
    print("\n--- Matematiksel Parametre Sayisi Hesabi ---")
    total_math = 0
    for idx, (in_d, out_d) in enumerate(layer_dims, start=1):
        params = in_d * out_d + out_d
        total_math += params
        print(f"  Katman {idx} ({in_d:>2} -> {out_d:>2}): {in_d} * {out_d} + {out_d} = {params}")
    print(f"  TOPLAM (Matematiksel) : {total_math}")

    keras_total = model.count_params()
    trainable = int(np.sum([np.prod(v.shape) for v in model.trainable_weights]))
    non_trainable = int(np.sum([np.prod(v.shape) for v in model.non_trainable_weights]))
    print(f"  TOPLAM (Keras count)  : {keras_total} (Egitilebilir: {trainable}, Egitilemeyen: {non_trainable})")
    assert total_math == keras_total, f"Parametre uyusmazligi! {total_math} != {keras_total}"
    assert non_trainable == 0

    print("\n--- model.summary() Ciktisi ---")
    model.summary()
    return total_math


def compute_sample_mse(x_true: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    """Ortak yeniden olusturma hatasi yontemi: ornek basina MSE."""
    return np.mean(np.square(x_true - x_pred), axis=1)


def compute_sample_mae(x_true: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    """Ek metrik: ornek basina MAE."""
    return np.mean(np.abs(x_true - x_pred), axis=1)


def plot_data_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Normal ve Anomalili Kayıtların Sensör Özellik Dağılımları", fontsize=14, fontweight="bold")
    normal_df = df[df["Is_Anomaly"] == 0]
    anomaly_df = df[df["Is_Anomaly"] == 1]

    for ax, col in zip(axes.ravel(), FEATURE_COLS):
        ax.hist(normal_df[col], bins=30, alpha=0.65, color="#2563eb", label="Normal (n=1500)", density=True)
        ax.hist(anomaly_df[col], bins=25, alpha=0.65, color="#dc2626", label="Anomali (n=150)", density=True)
        ax.set_title(col, fontweight="bold")
        ax.set_xlabel("Değer")
        ax.set_ylabel("Yoğunluk")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(PLOTS_DIR, "data_distributions.png"), dpi=160)
    plt.close(fig)


def plot_training_losses(histories: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("Kayıp Fonksiyonlarına Göre Eğitim ve Doğrulama Kaybı Eğrileri (20 Epoch)", fontsize=14, fontweight="bold")
    colors = {"Model A (MSE)": "#2563eb", "Model B (MAE)": "#059669", "Model C (Huber)": "#d97706"}

    for ax, (name, hist) in zip(axes, histories.items()):
        ep = range(1, len(hist["loss"]) + 1)
        ax.plot(ep, hist["loss"], marker="o", markersize=3.5, linewidth=2, color=colors[name], label="Eğitim Kaybı")
        ax.plot(ep, hist["val_loss"], marker="s", markersize=3.5, linewidth=2, linestyle="--", color="#dc2626", label="Doğrulama Kaybı")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Kayıp (Kendi Fonksiyonu)")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(PLOTS_DIR, "training_losses.png"), dpi=160)
    plt.close(fig)


def plot_reconstruction_errors(eval_artifacts: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("Yeniden Oluşturma Hatası (Ortak MSE) ve %95 Eşik Değerleri", fontsize=14, fontweight="bold")

    for ax, (name, data) in zip(axes, eval_artifacts.items()):
        y_test = data["y_test"]
        test_err = data["test_mse_errors"]
        thresh = data["threshold"]

        # Gorsellestirme icin ust kuyruktaki asiri degerleri kirpmadan log olcekli goster
        bins = np.logspace(
            np.log10(max(test_err.min(), 1e-4)),
            np.log10(max(test_err.max(), thresh * 2)),
            35,
        )
        ax.hist(test_err[y_test == 0], bins=bins, alpha=0.68, color="#2563eb", label="Test Normal (n=300)")
        ax.hist(test_err[y_test == 1], bins=bins, alpha=0.68, color="#dc2626", label="Test Anomali (n=150)")
        ax.axvline(thresh, color="#111827", linestyle="--", linewidth=2, label=f"Eşik (p95)={thresh:.4f}")
        ax.set_xscale("log")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Ortak Yeniden Oluşturma Hatası (MSE, log ölçek)")
        ax.set_ylabel("Kayıt Sayısı")
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(PLOTS_DIR, "reconstruction_errors.png"), dpi=160)
    plt.close(fig)


def plot_confusion_matrices(eval_artifacts: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("Üç Modelin Test Kümesi Confusion Matrix Karşılaştırması", fontsize=14, fontweight="bold")

    for ax, (name, data) in zip(axes, eval_artifacts.items()):
        cm = data["cm"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            annot_kws={"size": 13, "weight": "bold"},
            xticklabels=["Normal (0)", "Anomali (1)"],
            yticklabels=["Normal (0)", "Anomali (1)"],
        )
        ax.set_title(f"{name}\nF1={data['f1']:.4f} | Acc={data['accuracy']:.4f}", fontweight="bold")
        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek")

    plt.subplots_adjust(wspace=0.28)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrices.png"), dpi=160)
    plt.close(fig)


def plot_model_comparison(results_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    fig.suptitle("Model Performans Metrikleri ve Doğrulama/Test Hata Karşılaştırması", fontsize=14, fontweight="bold")

    # Sol: Siniflandirma metrikleri
    metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]
    x = np.arange(len(results_df))
    width = 0.19
    palette = ["#2563eb", "#059669", "#d97706", "#7c3aed"]
    for i, m in enumerate(metrics):
        bars = axes[0].bar(x + (i - 1.5) * width, results_df[m], width, label=m, color=palette[i])
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(results_df["Model"], fontweight="bold")
    axes[0].set_ylim(0.75, 1.07)
    axes[0].set_ylabel("Skor")
    axes[0].set_title("Anomali Tespit Metrikleri (Test Kümesi)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, frameon=False)

    # Sag: Ortak Val MSE ve Val MAE
    width2 = 0.28
    b1 = axes[1].bar(x - width2 / 2, results_df["Val_MSE_Common"], width2, label="Val MSE (Ortak)", color="#0284c7")
    b2 = axes[1].bar(x + width2 / 2, results_df["Val_MAE_Common"], width2, label="Val MAE (Ortak)", color="#e11d48")
    max_err = float(max(results_df["Val_MSE_Common"].max(), results_df["Val_MAE_Common"].max()))
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + max_err * 0.025, f"{h:.4f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(results_df["Model"], fontweight="bold")
    axes[1].set_ylim(0, max_err * 1.18)
    axes[1].set_ylabel("Yeniden Oluşturma Hatası")
    axes[1].set_title("Doğrulama Kümesi Ortak Hata Karşılaştırması (Düşük = Daha İyi)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)

    plt.tight_layout(rect=[0, 0.05, 1, 0.92])
    plt.savefig(os.path.join(PLOTS_DIR, "model_comparison.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    set_global_seed(SEED)

    print("=" * 75)
    print("ENDÜSTRİYEL ANOMALİ TESPİT SİSTEMİ - EĞİTİM VE DEĞERLENDİRME")
    print("=" * 75)

    # 1. Veri yukleme
    df = pd.read_csv(DATASET_PATH)
    print(f"\n[1] Veri seti yuklendi: {DATASET_PATH} (Sekil: {df.shape})")
    print(f"    Kullanilan sensor ozellikleri ({len(FEATURE_COLS)}): {FEATURE_COLS}")
    print("    Model disinda birakilan sutunlar ve gerekceleri:")
    for col, reason in EXCLUDED_COLS.items():
        print(f"      - {col:<18}: {reason}")

    # 2. Normal / anomali ayirma ve bolme
    normal_df = df[df["Is_Anomaly"] == 0].copy()
    anomaly_df = df[df["Is_Anomaly"] == 1].copy()
    print(f"\n[2] Normal kayit: {len(normal_df)} | Anomali kayit: {len(anomaly_df)}")

    # %70 egitim, %10 dogrulama, %20 test (once %70/%30, sonra kalanin 1/3 val, 2/3 test)
    norm_train, norm_temp = train_test_split(normal_df, test_size=0.30, random_state=SEED, shuffle=True)
    norm_val, norm_test = train_test_split(norm_temp, test_size=2.0 / 3.0, random_state=SEED, shuffle=True)

    # Anomalileri yalnizca test kumesine ekle
    test_df = pd.concat([norm_test, anomaly_df], ignore_index=True)

    # Eksik veri kontrolu
    assert not df[FEATURE_COLS].isna().any().any(), "Veri setinde beklenmeyen NaN deger var!"

    # 3. Olceklendirme (YALNIZCA egitim verisine gore fit!)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(norm_train[FEATURE_COLS].to_numpy(dtype=np.float32))
    X_val = scaler.transform(norm_val[FEATURE_COLS].to_numpy(dtype=np.float32))
    X_test = scaler.transform(test_df[FEATURE_COLS].to_numpy(dtype=np.float32))

    # Autoencoder hedefi = girdi (X -> X)
    y_train_ae = X_train.copy()
    y_val_ae = X_val.copy()
    y_test_ae = X_test.copy()

    y_test_label = test_df["Is_Anomaly"].to_numpy(dtype=int)

    print("\n[3] Veri bolme ve boyut dogrulamasi:")
    print(f"    Egitim (Normal %70)     : X_train={X_train.shape}, y_train_ae={y_train_ae.shape}")
    print(f"    Dogrulama (Normal %10)  : X_val={X_val.shape}, y_val_ae={y_val_ae.shape}")
    print(f"    Test (Normal %20 + Anom): X_test={X_test.shape}, y_test_ae={y_test_ae.shape} "
          f"(Normal={(y_test_label == 0).sum()}, Anomali={(y_test_label == 1).sum()})")
    print(f"    Olceklendirici          : StandardScaler (yalnizca X_train uzerinde fit edildi)")
    print(f"    Scaler mean_            : {np.round(scaler.mean_, 4).tolist()}")
    print(f"    Scaler scale_           : {np.round(scaler.scale_, 4).tolist()}")

    plot_data_distributions(df)

    # 4. Mimari ve ortak baslangic agirliklari
    print("\n[4] Autoencoder mimarisi ve parametre dogrulamasi:")
    set_global_seed(SEED)
    base_model = build_autoencoder(input_dim=len(FEATURE_COLS))
    total_params = verify_parameter_count(base_model)
    initial_weights = [w.copy() for w in base_model.get_weights()]

    # Iterasyon hesabi
    steps_per_epoch = math.ceil(len(X_train) / BATCH_SIZE)
    iters_per_model = steps_per_epoch * EPOCHS
    total_iters_all = iters_per_model * 3
    print(f"\n    Iterasyon hesabi: ceil({len(X_train)} / {BATCH_SIZE}) = {steps_per_epoch} adim/epoch")
    print(f"    Model basina iterasyon : {steps_per_epoch} x {EPOCHS} = {iters_per_model}")
    print(f"    3 model toplam         : {iters_per_model} x 3 = {total_iters_all}")

    # 5. Uc kayip fonksiyonu deneyi (ayni mimari + ayni baslangic agirliklari)
    model_specs = [
        ("Model A (MSE)", "MSE", keras.losses.MeanSquaredError()),
        ("Model B (MAE)", "MAE", keras.losses.MeanAbsoluteError()),
        ("Model C (Huber)", f"Huber(delta={HUBER_DELTA})", keras.losses.Huber(delta=HUBER_DELTA)),
    ]

    trained_models = {}
    histories = {}
    eval_artifacts = {}
    results_rows = []

    print("\n[5] Kayip fonksiyonu deneyleri baslatiliyor...")
    print(f"    Ortak hiperparametreler: Optimizer=Adam, LR={LEARNING_RATE}, Epoch={EPOCHS}, Batch={BATCH_SIZE}")
    print(f"    Model C Huber Loss delta={HUBER_DELTA}")

    for name, loss_label, loss_fn in model_specs:
        # Her model icin ayni rastgele durum ve birebir ayni baslangic agirliklari
        set_global_seed(SEED)
        model = build_autoencoder(input_dim=len(FEATURE_COLS))
        model.set_weights([w.copy() for w in initial_weights])

        # Baslangic agirlik esitligini dogrula
        for w0, w1 in zip(initial_weights, model.get_weights()):
            assert np.array_equal(w0, w1), f"{name} baslangic agirliklari esit degil!"

        model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss=loss_fn)

        t0 = time.perf_counter()
        history = model.fit(
            X_train,
            y_train_ae,
            validation_data=(X_val, y_val_ae),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=True,
            verbose=0,
        )
        train_time = time.perf_counter() - t0

        # Ortak yeniden olusturma hatasi (ornek basina MSE)
        val_pred = model.predict(X_val, verbose=0)
        test_pred = model.predict(X_test, verbose=0)

        val_mse_errors = compute_sample_mse(X_val, val_pred)
        val_mae_errors = compute_sample_mae(X_val, val_pred)
        test_mse_errors = compute_sample_mse(X_test, test_pred)
        test_mae_errors = compute_sample_mae(X_test, test_pred)

        # Anomali esik degeri = dogrulama hatalarinin 95. yuzdelik degeri (TEST KULLANILMAZ!)
        threshold = float(np.percentile(val_mse_errors, THRESHOLD_PERCENTILE))
        y_pred_label = (test_mse_errors > threshold).astype(int)

        acc = float(accuracy_score(y_test_label, y_pred_label))
        prec = float(precision_score(y_test_label, y_pred_label, zero_division=0))
        rec = float(recall_score(y_test_label, y_pred_label, zero_division=0))
        f1 = float(f1_score(y_test_label, y_pred_label, zero_division=0))
        cm = confusion_matrix(y_test_label, y_pred_label)
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]

        native_train_loss = float(history.history["loss"][-1])
        native_val_loss = float(history.history["val_loss"][-1])
        val_mse_common = float(np.mean(val_mse_errors))
        val_mae_common = float(np.mean(val_mae_errors))
        test_mse_common = float(np.mean(test_mse_errors))
        test_mae_common = float(np.mean(test_mae_errors))

        # Yalnizca normal test kayitlarinin ortalama hatasi (ek analiz)
        test_normal_mse = float(np.mean(test_mse_errors[y_test_label == 0]))
        test_anomaly_mse = float(np.mean(test_mse_errors[y_test_label == 1]))

        trained_models[name] = model
        histories[name] = {
            "loss": [float(v) for v in history.history["loss"]],
            "val_loss": [float(v) for v in history.history["val_loss"]],
        }
        eval_artifacts[name] = {
            "y_test": y_test_label,
            "y_pred": y_pred_label,
            "val_mse_errors": val_mse_errors,
            "test_mse_errors": test_mse_errors,
            "threshold": threshold,
            "cm": cm,
            "accuracy": acc,
            "f1": f1,
        }

        row = {
            "Model": name,
            "Loss_Function": loss_label,
            "Train_Loss_Native": round(native_train_loss, 6),
            "Val_Loss_Native": round(native_val_loss, 6),
            "Val_MSE_Common": round(val_mse_common, 6),
            "Val_MAE_Common": round(val_mae_common, 6),
            "Test_MSE_Common": round(test_mse_common, 6),
            "Test_MAE_Common": round(test_mae_common, 6),
            "Test_Normal_MSE": round(test_normal_mse, 6),
            "Test_Anomaly_MSE": round(test_anomaly_mse, 6),
            "Threshold_p95": round(threshold, 6),
            "Accuracy": round(acc, 6),
            "Precision": round(prec, 6),
            "Recall": round(rec, 6),
            "F1_Score": round(f1, 6),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Train_Time_Sec": round(train_time, 4),
            "Iterations": iters_per_model,
        }
        results_rows.append(row)

        print(f"\n  >>> {name} ({loss_label}) tamamlandi ({train_time:.2f} sn)")
        print(f"      Native Loss -> Train: {native_train_loss:.6f} | Val: {native_val_loss:.6f}")
        print(f"      Ortak Val   -> MSE: {val_mse_common:.6f} | MAE: {val_mae_common:.6f}")
        print(f"      Ortak Test  -> MSE: {test_mse_common:.6f} | MAE: {test_mae_common:.6f}")
        print(f"      Esik (p95)  -> {threshold:.6f}")
        print(f"      Metrikler   -> Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f}")
        print(f"      Confusion   -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # 6. Sonuc tablosunu kaydet
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")
    with open(TRAINING_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("KARŞILAŞTIRMA TABLOSU (results.csv)")
    print("=" * 75)
    display_cols = [
        "Model", "Loss_Function", "Accuracy", "Precision", "Recall", "F1_Score",
        "Val_MSE_Common", "Test_MSE_Common", "Test_MAE_Common", "Threshold_p95", "Train_Time_Sec",
    ]
    print(results_df[display_cols].to_string(index=False))

    # 7. Grafikleri uret
    plot_training_losses(histories)
    plot_reconstruction_errors(eval_artifacts)
    plot_confusion_matrices(eval_artifacts)
    plot_model_comparison(results_df)
    print(f"\n[6] Grafikler '{PLOTS_DIR}/' klasorune kaydedildi.")

    # 8. En iyi modeli dogrulama kumesindeki ortak MSE hatasina gore sec
    best_idx = results_df["Val_MSE_Common"].idxmin()
    best_row = results_df.loc[best_idx]
    best_model_name = best_row["Model"]
    best_model = trained_models[best_model_name]
    best_threshold = float(eval_artifacts[best_model_name]["threshold"])

    print("\n" + "=" * 75)
    print(f"[7] EN BASARILI MODEL (Dogrulama Ortak MSE'ye gore): {best_model_name}")
    print(f"    Val_MSE_Common : {best_row['Val_MSE_Common']:.6f}")
    print(f"    Threshold_p95  : {best_threshold:.6f}")
    print(f"    Test F1_Score  : {best_row['F1_Score']:.6f}")
    print("=" * 75)

    # Kaydetme oncesi tahminler (dogrulama icin)
    pre_save_val_pred = best_model.predict(X_val, verbose=0)
    pre_save_test_pred = best_model.predict(X_test, verbose=0)
    pre_save_test_mse = compute_sample_mse(X_test, pre_save_test_pred)
    pre_save_labels = (pre_save_test_mse > best_threshold).astype(int)

    # Model, scaler ve config kaydet
    best_model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    config = {
        "project": "Endüstriyel Anomali Tespit Sistemi (Autoencoder)",
        "selected_model": best_model_name,
        "loss_function": str(best_row["Loss_Function"]),
        "huber_delta": HUBER_DELTA,
        "selection_criterion": "En düşük doğrulama kümesi ortak MSE yeniden oluşturma hatası (Val_MSE_Common)",
        "reconstruction_error_metric": "per_sample_mse",
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "threshold": best_threshold,
        "feature_columns": FEATURE_COLS,
        "excluded_columns": list(EXCLUDED_COLS.keys()),
        "normal_ranges": NORMAL_RANGES,
        "architecture": {
            "input_dim": len(FEATURE_COLS),
            "encoder_layers": [64, 32, 16],
            "bottleneck_dim": 3,
            "decoder_layers": [16, 32, 64],
            "output_dim": len(FEATURE_COLS),
            "hidden_activation": "relu",
            "bottleneck_activation": "linear",
            "output_activation": "linear",
            "total_parameters": total_params,
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "seed": SEED,
            "steps_per_epoch": steps_per_epoch,
            "iterations_per_model": iters_per_model,
            "total_iterations_three_models": total_iters_all,
        },
        "data_split": {
            "total_records": int(len(df)),
            "normal_records": int(len(normal_df)),
            "anomaly_records": int(len(anomaly_df)),
            "train_normal": int(len(norm_train)),
            "val_normal": int(len(norm_val)),
            "test_total": int(len(test_df)),
            "test_normal": int(len(norm_test)),
            "test_anomaly": int(len(anomaly_df)),
        },
        "best_model_metrics": {
            "val_mse_common": float(best_row["Val_MSE_Common"]),
            "val_mae_common": float(best_row["Val_MAE_Common"]),
            "test_mse_common": float(best_row["Test_MSE_Common"]),
            "test_mae_common": float(best_row["Test_MAE_Common"]),
            "accuracy": float(best_row["Accuracy"]),
            "precision": float(best_row["Precision"]),
            "recall": float(best_row["Recall"]),
            "f1_score": float(best_row["F1_Score"]),
        },
        "artifacts": {
            "model_file": MODEL_PATH,
            "scaler_file": SCALER_PATH,
            "config_file": CONFIG_PATH,
            "results_file": RESULTS_CSV,
            "dataset_file": DATASET_PATH,
        },
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\n[8] Kaydedildi: {MODEL_PATH}, {SCALER_PATH}, {CONFIG_PATH}, {RESULTS_CSV}")

    # 9. Kaydetme oncesi vs yeniden yukleme sonrasi eslesme dogrulamasi
    reloaded_model = keras.models.load_model(MODEL_PATH)
    reloaded_scaler = joblib.load(SCALER_PATH)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        reloaded_config = json.load(f)

    X_val_reloaded = reloaded_scaler.transform(norm_val[FEATURE_COLS].to_numpy(dtype=np.float32))
    X_test_reloaded = reloaded_scaler.transform(test_df[FEATURE_COLS].to_numpy(dtype=np.float32))

    post_val_pred = reloaded_model.predict(X_val_reloaded, verbose=0)
    post_test_pred = reloaded_model.predict(X_test_reloaded, verbose=0)
    post_test_mse = compute_sample_mse(X_test_reloaded, post_test_pred)
    post_labels = (post_test_mse > reloaded_config["threshold"]).astype(int)

    max_diff_val = float(np.max(np.abs(pre_save_val_pred - post_val_pred)))
    max_diff_test = float(np.max(np.abs(pre_save_test_pred - post_test_pred)))
    max_diff_mse = float(np.max(np.abs(pre_save_test_mse - post_test_mse)))
    labels_match = bool(np.array_equal(pre_save_labels, post_labels))

    print("\n[9] Yeniden yukleme (Reload) dogrulamasi:")
    print(f"    Val  tahmin max mutlak fark : {max_diff_val:.2e}")
    print(f"    Test tahmin max mutlak fark : {max_diff_test:.2e}")
    print(f"    Test MSE max mutlak fark    : {max_diff_mse:.2e}")
    print(f"    Sinif etiketleri birebir mi : {labels_match}")
    assert np.allclose(pre_save_test_pred, post_test_pred, atol=1e-6), "Yeniden yukleme tahmin farki yuksek!"
    assert labels_match, "Yeniden yukleme sinif etiketleri uyusmuyor!"
    print("    SONUC: Kaydetme oncesi ve yeniden yukleme sonrasi tahminler BIREBIR ESLESIYOR.")
    print("=" * 75)


if __name__ == "__main__":
    main()
