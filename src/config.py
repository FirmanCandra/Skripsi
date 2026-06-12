"""
Konfigurasi project skripsi:
Judul:
Analisis Perbandingan MobileNetV3 dan EfficientNetV2B0 Berbasis Transfer Learning
dengan Patient-Level Split untuk Klasifikasi Citra Histopatologi Kanker Payudara
"""

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass
class Config:
    # Ubah path lokal ini jika menjalankan di laptop sendiri.
    LOCAL_DATASET_PATH: str = r"D:\dataset\breakhis"

    # Path umum dataset BreakHis di Kaggle.
    # Program akan memilih path pertama yang ditemukan.
    KAGGLE_DATASET_CANDIDATES = (
        "/kaggle/input/breakhis",
        "/kaggle/input/breakhis/BreaKHis_v1",
        "/kaggle/input/breakhis-v1/BreaKHis_v1",
        "/kaggle/input/breakhis-breast-cancer-histopathological-dataset",
        "/kaggle/input/breakhis-breast-cancer-histopathological-dataset/BreaKHis_v1",
    )

    # Eksperimen utama
    MODELS = ("mobilenetv3", "efficientnetv2b0")
    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 16
    EPOCHS = 30
    LEARNING_RATE = 1e-4
    SEED = 42

    # Split berbasis pasien
    TRAIN_SIZE = 0.70
    VAL_SIZE = 0.15
    TEST_SIZE = 0.15

    # Class weight membantu jika data benign/malignant tidak seimbang.
    USE_CLASS_WEIGHT = True

    # Transfer learning
    # False = backbone dibekukan, hanya classifier head yang dilatih.
    # Untuk skripsi awal, ini lebih aman. Bisa diubah True jika ingin fine-tuning.
    BASE_TRAINABLE = False

    # Classifier head
    DROPOUT = 0.30
    DENSE_UNITS = 128

    # Output
    OUTPUT_DIR = "results"
    FIGURES_DIR = "results/figures"
    REPORTS_DIR = "results/reports"
    SAVED_MODELS_DIR = "results/saved_models"


def get_dataset_path(cfg: Config) -> Path:
    """
    Menentukan path dataset secara otomatis:
    1. Jika ada environment variable BREAKHIS_PATH, gunakan itu.
    2. Jika berjalan di Kaggle, cari kandidat path Kaggle.
    3. Jika lokal, gunakan LOCAL_DATASET_PATH.
    """
    env_path = os.getenv("BREAKHIS_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    for candidate in cfg.KAGGLE_DATASET_CANDIDATES:
        if Path(candidate).exists():
            return Path(candidate)

    return Path(cfg.LOCAL_DATASET_PATH)
