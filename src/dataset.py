from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def find_image_files(dataset_path: Path):
    dataset_path = Path(dataset_path)
    return [p for p in dataset_path.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]


def infer_label_from_path(path: Path):
    """
    Mengambil label dari path file.
    Struktur umum BreakHis:
    .../benign/.../*.png
    .../malignant/.../*.png
    """
    parts = [part.lower() for part in Path(path).parts]
    if "benign" in parts:
        return 0, "benign"
    if "malignant" in parts:
        return 1, "malignant"
    return None, None


def extract_patient_id(path: Path) -> str:
    """
    Ekstraksi patient ID dari nama file BreakHis.

    Contoh nama file:
    SOB_B_A-14-22549AB-40-001.png
    SOB_M_DC-14-2773-40-001.png

    Patient ID umumnya dapat diambil dari bagian:
    14-22549AB atau 14-2773

    Fungsi ini dibuat robust. Jika format file berbeda,
    fallback akan memakai kombinasi beberapa bagian nama file.
    """
    stem = Path(path).stem
    parts = stem.split("-")

    # Format umum: SOB_B_A-14-22549AB-40-001
    if len(parts) >= 5:
        return f"{parts[1]}-{parts[2]}"

    # Regex fallback untuk format sejenis.
    match = re.search(r"(\d{2}-[A-Za-z0-9]+)", stem)
    if match:
        return match.group(1)

    # Fallback terakhir: nama file tanpa nomor patch terakhir.
    return stem


def extract_magnification(path: Path) -> str:
    """
    Mengambil magnification dari path atau nama file: 40X, 100X, 200X, 400X.
    """
    text = str(path).lower()
    for mag in ["40x", "100x", "200x", "400x"]:
        if mag in text:
            return mag.upper()
    # fallback dari filename, contoh ...-40-001.png
    parts = Path(path).stem.split("-")
    if len(parts) >= 2 and parts[-2].isdigit():
        return f"{parts[-2]}X"
    return "unknown"


def build_dataframe(dataset_path: Path) -> pd.DataFrame:
    """
    Membaca seluruh file gambar, mengambil label, patient_id, dan magnification.
    """
    image_files = find_image_files(dataset_path)
    rows = []

    for p in image_files:
        label, label_name = infer_label_from_path(p)
        if label is None:
            continue
        rows.append({
            "path": str(p),
            "label": label,
            "label_name": label_name,
            "patient_id": extract_patient_id(p),
            "magnification": extract_magnification(p),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(
            f"Tidak ada gambar dengan label benign/malignant ditemukan di: {dataset_path}\n"
            "Cek kembali path dataset BreakHis."
        )

    # Cek jika ada patient_id yang punya lebih dari satu label.
    conflict = df.groupby("patient_id")["label"].nunique()
    conflict_ids = conflict[conflict > 1].index.tolist()
    if conflict_ids:
        warnings.warn(
            "Ditemukan patient_id dengan lebih dari satu label. "
            "Ini jarang terjadi pada BreakHis. Cek fungsi extract_patient_id(). "
            f"Contoh konflik: {conflict_ids[:5]}"
        )

    return df


def patient_level_split(df: pd.DataFrame, seed: int = 42,
                        train_size: float = 0.70,
                        val_size: float = 0.15,
                        test_size: float = 0.15):
    """
    Membagi data berdasarkan patient_id agar gambar dari pasien yang sama
    tidak muncul di train, validation, dan test secara bersamaan.

    Split:
    - train_size: 70%
    - val_size: 15%
    - test_size: 15%
    """
    if abs((train_size + val_size + test_size) - 1.0) > 1e-6:
        raise ValueError("train_size + val_size + test_size harus sama dengan 1.0")

    patient_df = (
        df.groupby("patient_id")
        .agg(label=("label", lambda x: x.mode().iloc[0]),
             n_images=("path", "count"))
        .reset_index()
    )

    # Split patient, bukan split image.
    try:
        train_patients, temp_patients = train_test_split(
            patient_df,
            test_size=(1.0 - train_size),
            random_state=seed,
            stratify=patient_df["label"],
        )
    except ValueError:
        train_patients, temp_patients = train_test_split(
            patient_df,
            test_size=(1.0 - train_size),
            random_state=seed,
            stratify=None,
        )

    relative_test_size = test_size / (val_size + test_size)

    try:
        val_patients, test_patients = train_test_split(
            temp_patients,
            test_size=relative_test_size,
            random_state=seed,
            stratify=temp_patients["label"],
        )
    except ValueError:
        val_patients, test_patients = train_test_split(
            temp_patients,
            test_size=relative_test_size,
            random_state=seed,
            stratify=None,
        )

    train_df = df[df["patient_id"].isin(train_patients["patient_id"])].reset_index(drop=True)
    val_df = df[df["patient_id"].isin(val_patients["patient_id"])].reset_index(drop=True)
    test_df = df[df["patient_id"].isin(test_patients["patient_id"])].reset_index(drop=True)

    return train_df, val_df, test_df, patient_df


def _load_image(path, label, image_size):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32)  # range 0-255, preprocessing dilakukan di model
    label = tf.cast(label, tf.float32)
    return image, label


def make_dataset(df: pd.DataFrame, image_size=(224, 224), batch_size=16,
                 shuffle=False, seed=42):
    """
    Membuat tf.data.Dataset dari dataframe.
    """
    paths = df["path"].values
    labels = df["label"].values.astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(lambda p, y: _load_image(p, y, image_size),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
