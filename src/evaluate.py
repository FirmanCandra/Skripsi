from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


def predict_probabilities(model, test_ds):
    y_true = []
    y_prob = []

    for images, labels in test_ds:
        probs = model.predict(images, verbose=0).ravel()
        y_prob.extend(probs.tolist())
        y_true.extend(labels.numpy().astype(int).tolist())

    return np.array(y_true), np.array(y_prob)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }

    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
    except ValueError:
        metrics["roc_auc"] = np.nan

    return metrics, y_pred


def save_classification_report(y_true, y_pred, model_name: str, output_dir: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    target_names = ["benign", "malignant"]
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        zero_division=0,
    )

    with open(output_dir / f"{model_name}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report_dict).transpose().to_csv(
        output_dir / f"{model_name}_classification_report.csv"
    )


def plot_confusion_matrix(y_true, y_pred, model_name: str, output_dir: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    labels = ["benign", "malignant"]

    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], labels)
    plt.yticks([0, 1], labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.savefig(output_dir / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close()


def measure_inference_time(model, test_ds):
    """
    Mengukur rata-rata waktu inference per gambar.
    Ini berguna untuk aspek efisiensi komputasi.
    """
    n_images = 0

    # Warm-up
    for images, _ in test_ds.take(1):
        _ = model.predict(images, verbose=0)

    start = time.perf_counter()
    for images, _ in test_ds:
        _ = model.predict(images, verbose=0)
        n_images += images.shape[0]
    elapsed = time.perf_counter() - start

    avg_time = elapsed / max(n_images, 1)
    return elapsed, avg_time
