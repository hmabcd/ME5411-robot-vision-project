"""Shared utilities for the ME5411 character-recognition project."""

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image


LABELS = ("0", "4", "7", "8", "A", "D", "H")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def use_figure_style():
    """Draw every figure in Arial, the font of the report (DejaVu Sans where Arial is not installed)."""
    import matplotlib

    matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]})


def ensure_dir(path):
    result = Path(path)
    result.mkdir(parents=True, exist_ok=True)
    return result


def write_json(path, data):
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def resize_gray(image, size=32):
    # A 2-D uint8 array is read as an 8-bit grey image ("L"); the explicit mode
    # argument is deprecated in recent Pillow releases.
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
    resampling = getattr(Image, "Resampling", Image)
    return np.asarray(pil.resize((size, size), resampling.BILINEAR), dtype=np.uint8)


def discover_dataset(data_root):
    root = Path(data_root)
    samples = []
    for label in LABELS:
        class_dir = root / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        samples.extend((path, label) for path in sorted(class_dir.glob("*.png")))
    counts = {label: sum(y == label for _, y in samples) for label in LABELS}
    if len(set(counts.values())) != 1 or not samples:
        raise ValueError(f"Expected a non-empty balanced dataset, found {counts}")
    return samples


def stratified_split(samples, train_fraction, seed):
    rng = np.random.default_rng(seed)
    train = []
    test = []
    for label in LABELS:
        group = [sample for sample in samples if sample[1] == label]
        order = rng.permutation(len(group))
        n_train = int(np.floor(train_fraction * len(group)))
        train.extend(group[i] for i in order[:n_train])
        test.extend(group[i] for i in order[n_train:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def save_split_manifest(path, train, test, data_root):
    root = Path(data_root).resolve()
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "label", "relative_path"])
        for split, rows in (("train", train), ("test", test)):
            for file_path, label in rows:
                writer.writerow([split, label, file_path.resolve().relative_to(root)])


def confusion_matrix(y_true, y_pred, n):
    matrix = np.zeros((n, n), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        matrix[int(truth), int(prediction)] += 1
    return matrix


def classification_metrics(matrix):
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = np.diag(matrix)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp, dtype=float), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp, dtype=float), where=support > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    total = int(matrix.sum())
    return {
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "macro_f1": float(f1.mean()),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(LABELS)
        },
    }


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.seconds = time.perf_counter() - self.start
