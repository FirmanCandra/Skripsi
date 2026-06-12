import os
import random
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


def set_seed(seed: int = 42) -> None:
    """Membuat hasil eksperimen lebih reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dirs(*paths) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def plot_training_history(history, model_name: str, output_path: str) -> None:
    """
    Menyimpan grafik accuracy/loss training dan validation.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    hist = history.history

    plt.figure(figsize=(8, 5))
    plt.plot(hist.get("accuracy", []), label="Training Accuracy")
    plt.plot(hist.get("val_accuracy", []), label="Validation Accuracy")
    plt.title(f"Accuracy - {model_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path.parent / f"{model_name}_accuracy.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(hist.get("loss", []), label="Training Loss")
    plt.plot(hist.get("val_loss", []), label="Validation Loss")
    plt.title(f"Loss - {model_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path.parent / f"{model_name}_loss.png", dpi=150)
    plt.close()
