import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from config import Config, get_dataset_path
from dataset import build_dataframe, patient_level_split, make_dataset
from models import build_model
from evaluate import (
    predict_probabilities,
    compute_metrics,
    save_classification_report,
    plot_confusion_matrix,
    measure_inference_time,
)
from utils import set_seed, ensure_dirs, plot_training_history, save_json


def get_class_weight(train_df):
    classes = np.array([0, 1])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["label"].values,
    )
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_one_model(model_name, cfg, train_ds, val_ds, test_ds, train_df):
    print("\n" + "=" * 80)
    print(f"Training model: {model_name}")
    print("=" * 80)

    model = build_model(
        model_name=model_name,
        image_size=cfg.IMAGE_SIZE,
        dense_units=cfg.DENSE_UNITS,
        dropout=cfg.DROPOUT,
        base_trainable=cfg.BASE_TRAINABLE,
    )
    model = compile_model(model, cfg.LEARNING_RATE)

    saved_model_path = Path(cfg.SAVED_MODELS_DIR) / f"{model_name}_best.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(saved_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    class_weight = get_class_weight(train_df) if cfg.USE_CLASS_WEIGHT else None
    print(f"Class weight: {class_weight}")

    start_train = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )
    training_time = time.perf_counter() - start_train

    # Load ulang best model jika file tersimpan.
    if saved_model_path.exists():
        model = tf.keras.models.load_model(saved_model_path)

    plot_training_history(
        history,
        model_name=model_name,
        output_path=str(Path(cfg.FIGURES_DIR) / f"{model_name}_history.png"),
    )

    y_true, y_prob = predict_probabilities(model, test_ds)
    metrics, y_pred = compute_metrics(y_true, y_prob)

    save_classification_report(y_true, y_pred, model_name, cfg.REPORTS_DIR)
    plot_confusion_matrix(y_true, y_pred, model_name, cfg.FIGURES_DIR)

    total_inf_time, avg_inf_time = measure_inference_time(model, test_ds)

    model_size_mb = np.nan
    if saved_model_path.exists():
        model_size_mb = saved_model_path.stat().st_size / (1024 * 1024)

    result = {
        "model_name": model_name,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "roc_auc": metrics["roc_auc"],
        "training_time_seconds": training_time,
        "total_inference_time_seconds": total_inf_time,
        "avg_inference_time_per_image_seconds": avg_inf_time,
        "n_parameters": model.count_params(),
        "model_size_mb": model_size_mb,
        "saved_model_path": str(saved_model_path),
    }

    save_json(result, Path(cfg.REPORTS_DIR) / f"{model_name}_metrics.json")

    print(f"\nResult {model_name}:")
    for k, v in result.items():
        print(f"{k}: {v}")

    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=str, default=None,
                        help="Path dataset BreakHis. Jika kosong, program cari otomatis.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--sample-limit", type=int, default=None,
                        help="Untuk testing cepat. Contoh: 500. Jangan pakai untuk hasil skripsi final.")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = Config()
    if args.epochs is not None:
        cfg.EPOCHS = args.epochs
    if args.batch_size is not None:
        cfg.BATCH_SIZE = args.batch_size

    set_seed(cfg.SEED)
    ensure_dirs(cfg.OUTPUT_DIR, cfg.FIGURES_DIR, cfg.REPORTS_DIR, cfg.SAVED_MODELS_DIR)

    dataset_path = Path(args.dataset_path) if args.dataset_path else get_dataset_path(cfg)
    print(f"Dataset path: {dataset_path}")

    df = build_dataframe(dataset_path)

    if args.sample_limit is not None:
        df = df.sample(n=min(args.sample_limit, len(df)), random_state=cfg.SEED).reset_index(drop=True)
        print(f"Mode sample-limit aktif. Jumlah data dipakai: {len(df)}")

    print("\nJumlah data per kelas:")
    print(df["label_name"].value_counts())

    print("\nJumlah data per magnification:")
    print(df["magnification"].value_counts())

    print(f"\nJumlah patient_id unik: {df['patient_id'].nunique()}")

    train_df, val_df, test_df, patient_df = patient_level_split(
        df,
        seed=cfg.SEED,
        train_size=cfg.TRAIN_SIZE,
        val_size=cfg.VAL_SIZE,
        test_size=cfg.TEST_SIZE,
    )

    print("\nSplit data berbasis pasien:")
    print(f"Train images: {len(train_df)} | patients: {train_df['patient_id'].nunique()}")
    print(f"Val images  : {len(val_df)} | patients: {val_df['patient_id'].nunique()}")
    print(f"Test images : {len(test_df)} | patients: {test_df['patient_id'].nunique()}")

    # Simpan hasil split untuk bukti metodologi di skripsi.
    train_df.to_csv(Path(cfg.REPORTS_DIR) / "train_split.csv", index=False)
    val_df.to_csv(Path(cfg.REPORTS_DIR) / "val_split.csv", index=False)
    test_df.to_csv(Path(cfg.REPORTS_DIR) / "test_split.csv", index=False)
    patient_df.to_csv(Path(cfg.REPORTS_DIR) / "patient_summary.csv", index=False)

    train_ds = make_dataset(
        train_df,
        image_size=cfg.IMAGE_SIZE,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        seed=cfg.SEED,
    )
    val_ds = make_dataset(
        val_df,
        image_size=cfg.IMAGE_SIZE,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        seed=cfg.SEED,
    )
    test_ds = make_dataset(
        test_df,
        image_size=cfg.IMAGE_SIZE,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        seed=cfg.SEED,
    )

    all_results = []
    for model_name in cfg.MODELS:
        result = train_one_model(model_name, cfg, train_ds, val_ds, test_ds, train_df)
        all_results.append(result)

    comparison_df = pd.DataFrame(all_results)
    comparison_path = Path(cfg.REPORTS_DIR) / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)
    print(comparison_df)
    print(f"\nSaved to: {comparison_path}")


if __name__ == "__main__":
    main()
