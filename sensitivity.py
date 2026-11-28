"""Task 7 sensitivity study: input pre-processing, augmentation and hyperparameters.

One factor is varied at a time around the baseline (32x32 full-image resize,
no offline augmentation, HOG 4x4 cells x 9 bins, CNN lr 1e-3 / 12 epochs /
batch 128 / online affine, SVM RBF C=10 gamma=0.25/d, MLP 128 hidden units,
SOM 20x20), followed by a few combined configurations.  Every model is trained
on 80% of the training split and scored on
  - the remaining 20% (clean validation),
  - the same validation images after synthetic chip degradation (a stand-in
    for the target domain built without any target pixels),
  - the test split, and
  - the ten characters segmented from the target image.
Stochastic methods are repeated over seeds.
"""

import argparse
import csv
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from image_pipeline import (
    DEFAULT_ROI,
    adaptive_binary,
    clean_binary,
    label_characters,
    normalize_character,
    percentile_stretch,
    segment_characters,
)
from models import MLPClassifier, OneVsRestSVM, SOMClassifier, hog_descriptor
from preprocess import augmented_copy, degrade, frame
from project_utils import LABELS, discover_dataset, ensure_dir, load_gray, set_seed, stratified_split, use_figure_style
from train_compare import to_tensor, train_cnn, validation_split

use_figure_style()


TARGET_TEXT = "HD44780A00"
TARGET = np.asarray([LABELS.index(ch) for ch in TARGET_TEXT])
METHODS = ("cnn", "svm", "mlp", "som")
ALL = METHODS
HOG_METHODS = ("svm", "mlp", "som")

BASELINE = {
    "size": 32, "framing": "resize", "aug": "none",
    "features": "hog", "cells": 4, "bins": 9,
    "lr": 1e-3, "epochs": 12, "batch": 128, "online_affine": True,
    "C": 10.0, "gamma_scale": 0.25, "kernel": "rbf",
    "hidden": 128, "som": 20,
}

# (group, factor, values, methods)
EXPERIMENTS = [
    ("Input size", "size", [16, 24, 32, 48, 64], ALL),
    ("Framing", "framing", ["resize", "crop_pad", "crop_stretch"], ALL),
    ("Offline augmentation", "aug", ["none", "affine", "thickness", "degrade"], ALL),
    ("CNN online affine", "online_affine", [True, False], ("cnn",)),
    ("CNN learning rate", "lr", [3e-4, 1e-3, 3e-3], ("cnn",)),
    ("CNN epochs", "epochs", [5, 12, 20], ("cnn",)),
    ("CNN batch size", "batch", [64, 128, 256], ("cnn",)),
    ("SVM C", "C", [0.1, 1.0, 10.0, 100.0], ("svm",)),
    ("SVM gamma (x 1/d)", "gamma_scale", [0.25, 0.5, 1.0, 2.0], ("svm",)),
    ("SVM kernel", "kernel", ["rbf", "linear"], ("svm",)),
    ("Features", "features", ["hog", "pixels"], HOG_METHODS),
    ("HOG cells per side", "cells", [2, 4, 8], ("svm", "mlp")),
    ("HOG orientation bins", "bins", [6, 9, 12], ("svm", "mlp")),
    ("MLP hidden units", "hidden", [32, 128, 512], ("mlp",)),
    ("SOM grid side", "som", [10, 20, 30], ("som",)),
    ("Combined", None, [
        ("baseline, 20 ep", {"epochs": 20}),
        ("affine, 20 ep", {"aug": "affine", "epochs": 20}),
        ("degrade, 20 ep", {"aug": "degrade", "epochs": 20}),
        ("affine+degrade, 20 ep", {"aug": "affine+degrade", "epochs": 20}),
        ("affine+degrade, crop_pad, 20 ep", {"aug": "affine+degrade", "framing": "crop_pad", "epochs": 20}),
        ("affine+degrade, 20 ep, lr 3e-3", {"aug": "affine+degrade", "epochs": 20, "lr": 3e-3}),
    ], ALL),
]


def features_of(images, kind, cells, bins):
    if kind == "pixels":
        return images.reshape(len(images), -1).astype(np.float32) / 255.0
    return np.stack([hog_descriptor(image, cells, bins) for image in images])


# --------------------------------------------------------------------------
# Data cache

class Data:
    def __init__(self, data_root, split_seed, target_characters):
        samples = discover_dataset(data_root)
        train, test = stratified_split(samples, 0.75, split_seed)
        raw_train = np.stack([load_gray(path) for path, _ in train])
        y_train = np.asarray([LABELS.index(label) for _, label in train], dtype=np.int64)
        fit_idx, val_idx = validation_split(y_train, 0.2, split_seed)
        rng = np.random.default_rng(100)
        self.raw = {
            "fit": raw_train[fit_idx], "val": raw_train[val_idx],
            "dval": np.stack([degrade(image, rng) for image in raw_train[val_idx]]),
            "test": np.stack([load_gray(path) for path, _ in test]),
            "target": np.stack([normalize_character(c) for c in target_characters]),
        }
        self.y = {"fit": y_train[fit_idx], "val": y_train[val_idx], "dval": y_train[val_idx], "test": np.asarray([LABELS.index(label) for _, label in test], dtype=np.int64)}
        self._aug, self._images, self._features = {}, {}, {}

    def augmented(self, mode):
        if mode not in self._aug:
            self._aug[mode] = augmented_copy(self.raw["fit"], mode)
        return self._aug[mode]

    def images(self, cfg):
        key = (cfg["size"], cfg["framing"], cfg["aug"])
        if key not in self._images:
            sets = {name: np.stack([frame(im, cfg["size"], cfg["framing"]) for im in raw]) for name, raw in self.raw.items()}
            y_fit = self.y["fit"]
            for mode in ([] if cfg["aug"] == "none" else cfg["aug"].split("+")):
                extra = np.stack([frame(im, cfg["size"], cfg["framing"]) for im in self.augmented(mode)])
                sets["fit"] = np.concatenate([sets["fit"], extra])
                y_fit = np.concatenate([y_fit, self.y["fit"]])
            self._images[key] = (sets, y_fit)
        return self._images[key]

    def features(self, cfg):
        key = (cfg["size"], cfg["framing"], cfg["aug"], cfg["features"], cfg["cells"], cfg["bins"])
        if key not in self._features:
            sets, y_fit = self.images(cfg)
            self._features[key] = ({name: features_of(images, cfg["features"], cfg["cells"], cfg["bins"]) for name, images in sets.items()}, y_fit)
        return self._features[key]


# --------------------------------------------------------------------------
# Training one configuration

def run_one(data, method, cfg, seed, device):
    set_seed(seed)
    start = time.perf_counter()
    if method == "cnn":
        sets, y_fit = data.images(cfg)
        model, _, _, _, _ = train_cnn(
            (sets["fit"], y_fit), (sets["val"], data.y["val"]),
            cfg["epochs"], cfg["batch"], cfg["lr"], cfg["online_affine"], device, verbose=False,
        )
        fit_seconds = time.perf_counter() - start
        model.eval()
        predictions = {}
        with torch.no_grad():
            for name in ("val", "dval", "test", "target"):
                x = to_tensor(sets[name], device)
                predictions[name] = torch.cat([model(x[i : i + 512]) for i in range(0, len(x), 512)]).argmax(1).cpu().numpy()
    else:
        sets, y_fit = data.features(cfg)
        if method == "svm":
            model = OneVsRestSVM(cfg["C"], cfg["gamma_scale"] / sets["fit"].shape[1], cfg["kernel"])
        elif method == "mlp":
            model = MLPClassifier(hidden=cfg["hidden"], seed=seed)
        else:
            model = SOMClassifier(cfg["som"], cfg["som"], seed=seed)
        model.fit(sets["fit"], y_fit, len(LABELS))
        fit_seconds = time.perf_counter() - start
        predictions = {name: model.predict(sets[name]) for name in ("val", "dval", "test", "target")}
    return {
        "val_acc": float((predictions["val"] == data.y["val"]).mean()),
        "dval_acc": float((predictions["dval"] == data.y["dval"]).mean()),
        "test_acc": float((predictions["test"] == data.y["test"]).mean()),
        "target_correct": int((predictions["target"] == TARGET).sum()),
        "target_text": "".join(LABELS[i] for i in predictions["target"]),
        "fit_seconds": fit_seconds,
    }


def run_experiments(data, seeds, groups, only_methods, device):
    cache, rows = {}, []
    for group, factor, values, methods in EXPERIMENTS:
        if groups and group not in groups:
            continue
        methods = [m for m in methods if not only_methods or m in only_methods]
        for value in values:
            if factor is None:
                value, overrides = value
                cfg = {**BASELINE, **overrides}
            else:
                cfg = {**BASELINE, factor: value}
            for method in methods:
                # SVM training is deterministic, one run is enough.
                for seed in (seeds[:1] if method == "svm" else seeds):
                    key = (method, tuple(sorted(cfg.items())), seed)
                    if key not in cache:
                        cache[key] = run_one(data, method, cfg, seed, device)
                    result = cache[key]
                    rows.append({"group": group, "factor": factor, "value": value, "method": method, "seed": seed, **result})
                    print(f"[{group}] {factor or 'config'}={value} {method} seed={seed}: val={result['val_acc']:.4f} "
                          f"dval={result['dval_acc']:.4f} test={result['test_acc']:.4f} target={result['target_text']} ({result['fit_seconds']:.1f}s)")
    return rows


def experiment_order():
    """Sort key that keeps rows in the order of EXPERIMENTS (group, value, method, seed)."""
    order = {}
    for g, (group, factor, values, _) in enumerate(EXPERIMENTS):
        for v, value in enumerate(values):
            order[(group, str(value[0] if factor is None else value))] = (g, v)
    return lambda row: (*order.get((row["group"], str(row["value"])), (99, 99)), METHODS.index(row["method"]), int(row["seed"]))


def merge_rows(rows, path):
    """Replace the (group, value, method) entries of an earlier results.csv by the new runs.

    A partial run (--groups / --methods) therefore updates the study instead of
    overwriting it.
    """
    if path.exists():
        new = {(r["group"], str(r["value"]), r["method"]) for r in rows}
        with path.open(newline="", encoding="utf-8") as handle:
            for old in csv.DictReader(handle):
                if (old["group"], old["value"], old["method"]) in new:
                    continue
                for key in ("val_acc", "dval_acc", "test_acc", "fit_seconds"):
                    old[key] = float(old[key])
                old["seed"], old["target_correct"] = int(old["seed"]), int(old["target_correct"])
                rows.append(old)
    rows.sort(key=experiment_order())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


# --------------------------------------------------------------------------
# Image-processing sensitivity (Tasks 4-6 parameters feeding the classifiers)

def segment_target(crop, window, offset):
    cleaned = clean_binary(adaptive_binary(crop, window=window, offset=offset))
    labels, count = label_characters(cleaned)
    characters, _ = segment_characters(crop, labels, count)
    return characters, cleaned


def imgproc_sensitivity(data, image_path, seeds, device, output):
    gray = load_gray(image_path)
    x0, y0, x1, y1 = DEFAULT_ROI
    crop = percentile_stretch(gray)[y0:y1, x0:x1]
    set_seed(seeds[0])
    sets, y_fit = data.images(BASELINE)
    cnn, _, _, _, _ = train_cnn((sets["fit"], y_fit), (sets["val"], data.y["val"]), 12, 128, 1e-3, True, device, verbose=False)
    cnn.eval()
    feats, fy = data.features(BASELINE)
    svm = OneVsRestSVM(BASELINE["C"], BASELINE["gamma_scale"] / feats["fit"].shape[1]).fit(feats["fit"], fy, len(LABELS))

    settings = [(31, offset) for offset in (5, 8, 11, 14, 17)] + [(window, 11) for window in (15, 21, 45, 61)]
    rows, binaries = [], []
    for window, offset in settings:
        characters, cleaned = segment_target(crop, window, offset)
        row = {"window": window, "offset": offset, "segments": len(characters), "cnn_text": "", "svm_text": ""}
        if len(characters) == len(TARGET_TEXT):
            images = np.stack([frame(normalize_character(c), 32, "resize") for c in characters])
            with torch.no_grad():
                cnn_pred = cnn(to_tensor(images, device)).argmax(1).cpu().numpy()
            svm_pred = svm.predict(np.stack([hog_descriptor(im) for im in images]))
            row.update({"cnn_text": "".join(LABELS[i] for i in cnn_pred), "svm_text": "".join(LABELS[i] for i in svm_pred)})
        rows.append(row)
        binaries.append((f"window={window}, offset={offset}: {len(characters)} segments", cleaned))
        print(f"[Image processing] window={window} offset={offset}: segments={row['segments']} cnn={row['cnn_text']} svm={row['svm_text']}")
    with (output / "imgproc.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(len(binaries), 1, figsize=(9, 1.3 * len(binaries)))
    for ax, (title, image) in zip(axes, binaries):
        ax.imshow(image, cmap="gray")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "imgproc_binaries.png", dpi=150)
    plt.close(fig)
    return rows


# --------------------------------------------------------------------------
# Reporting

def summarise(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["group"], str(row["value"]), row["method"])].append(row)
    summary = []
    for (group, value, method), runs in groups.items():
        texts = [r["target_text"] for r in runs]
        summary.append({
            "group": group, "value": value, "method": method, "runs": len(runs),
            "val_mean": np.mean([r["val_acc"] for r in runs]), "val_std": np.std([r["val_acc"] for r in runs]),
            "dval_mean": np.mean([r["dval_acc"] for r in runs]), "dval_std": np.std([r["dval_acc"] for r in runs]),
            "test_mean": np.mean([r["test_acc"] for r in runs]), "test_std": np.std([r["test_acc"] for r in runs]),
            "target_mean": np.mean([r["target_correct"] for r in runs]),
            "target_texts": " ".join(sorted(set(texts), key=texts.index)),
            "fit_seconds": np.mean([r["fit_seconds"] for r in runs]),
        })
    return summary


def plot_groups(summary, output):
    colours = dict(zip(METHODS, plt.get_cmap("tab10").colors))
    for group in dict.fromkeys(s["group"] for s in summary):
        entries = [s for s in summary if s["group"] == group]
        values = list(dict.fromkeys(s["value"] for s in entries))
        methods = [m for m in METHODS if any(s["method"] == m for s in entries)]
        width = 0.8 / len(methods)
        fig, axes = plt.subplots(1, 3, figsize=(max(14, 2.2 * len(values) * 3), 3.8))
        for k, method in enumerate(methods):
            stats = {s["value"]: s for s in entries if s["method"] == method}
            xs = np.arange(len(values)) + (k - (len(methods) - 1) / 2) * width
            for ax, key in ((axes[0], "test"), (axes[1], "dval")):
                mean = [stats[v][f"{key}_mean"] * 100 if v in stats else np.nan for v in values]
                err = [stats[v][f"{key}_std"] * 100 if v in stats else 0 for v in values]
                ax.bar(xs, mean, width, yerr=err, capsize=2, label=method.upper(), color=colours[method])
            target = [stats[v]["target_mean"] if v in stats else np.nan for v in values]
            axes[2].bar(xs, target, width, label=method.upper(), color=colours[method])
        for ax, key, title in ((axes[0], "test", "test set"), (axes[1], "dval", "degraded validation")):
            lows = [s[f"{key}_mean"] * 100 for s in entries]
            ax.set(ylim=(max(0, min(lows) - 2), 100.3), ylabel="Accuracy (%)", title=f"{group}: {title}")
        axes[2].set(ylim=(0, 10.5), ylabel="Correct of 10", title=f"{group}: target line")
        for ax in axes:
            ax.set_xticks(range(len(values)))
            ax.set_xticklabels(values, rotation=20 if len(values) > 4 else 0, fontsize=8, ha="right" if len(values) > 4 else "center")
        axes[2].legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(output / f"{group.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('/', '')}.png", dpi=150)
        plt.close(fig)


def spearman(a, b):
    # Tied values (the target count takes few distinct values) get their mean rank.
    from scipy.stats import rankdata
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def proxy_lines(summary):
    """Which held-out score predicts how well a configuration reads the target?"""
    unique = {(s["method"], s["group"], s["value"]): s for s in summary}.values()
    target = [s["target_mean"] for s in unique]
    lines = ["## Which validation score predicts the target line?", "",
             f"Spearman rank correlation with target characters correct, over {len(target)} method/configuration pairs:", "",
             "| Score | Spearman rho |", "|---|---:|"]
    for key, name in (("val_mean", "Clean validation"), ("dval_mean", "Degraded validation"), ("test_mean", "Test set")):
        lines.append(f"| {name} | {spearman([s[key] for s in unique], target):.2f} |")
    return lines + [""]


def write_markdown(summary, imgproc_rows, seeds, output):
    lines = [
        "# Sensitivity study results", "",
        f"Seeds per stochastic method: {list(seeds)} (SVM is deterministic: one run).  "
        "Accuracies are mean +- std in %; target = characters of `HD44780A00` "
        "read correctly (mean over seeds); texts = distinct predicted strings.  "
        "Degraded val. = validation images after synthetic chip degradation.", "",
    ]
    lines += proxy_lines(summary)
    for group in dict.fromkeys(s["group"] for s in summary):
        lines += [f"## {group}", "", "| Value | Method | Validation | Degraded val. | Test | Target /10 | Target texts | Fit s |", "|---|---|---:|---:|---:|---:|---|---:|"]
        for s in (s for s in summary if s["group"] == group):
            lines.append(
                f"| {s['value']} | {s['method'].upper()} | {s['val_mean'] * 100:.2f} +- {s['val_std'] * 100:.2f} | "
                f"{s['dval_mean'] * 100:.2f} +- {s['dval_std'] * 100:.2f} | {s['test_mean'] * 100:.2f} +- {s['test_std'] * 100:.2f} | {s['target_mean']:.1f} | `{s['target_texts']}` | {s['fit_seconds']:.1f} |"
            )
        lines.append("")
    if imgproc_rows:
        lines += ["## Image processing (threshold window / offset)", "", "| Window | Offset | Segments | CNN | SVM |", "|---:|---:|---:|---|---|"]
        lines += [f"| {r['window']} | {r['offset']} | {r['segments']} | `{r['cnn_text']}` | `{r['svm_text']}` |" for r in imgproc_rows]
        lines.append("")
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main(args):
    output = ensure_dir(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    gray = load_gray(args.image)
    x0, y0, x1, y1 = DEFAULT_ROI
    target_characters, _ = segment_target(percentile_stretch(gray)[y0:y1, x0:x1], 31, 11.0)
    data = Data(args.data_root, args.seed, target_characters)
    print(f"fit={len(data.y['fit'])} val={len(data.y['val'])} test={len(data.y['test'])} device={device}")
    rows = merge_rows(run_experiments(data, args.seeds, args.groups, args.methods, device), output / "results.csv")
    if not args.groups and not args.methods:
        imgproc_rows = imgproc_sensitivity(data, args.image, args.seeds, device, output)
    elif (output / "imgproc.csv").exists():
        with (output / "imgproc.csv").open(newline="", encoding="utf-8") as handle:
            imgproc_rows = list(csv.DictReader(handle))
    else:
        imgproc_rows = []
    summary = summarise(rows)
    plot_groups(summary, output)
    write_markdown(summary, imgproc_rows, args.seeds, output)
    print(f"Wrote {output / 'summary.md'}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="dataset_2026")
    parser.add_argument("--image", default="dataset_2026/Test_Image_2026.bmp")
    parser.add_argument("--output-dir", default="outputs/sensitivity")
    parser.add_argument("--seed", type=int, default=5411, help="dataset split seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="model seeds")
    parser.add_argument("--groups", nargs="*", default=None,
                        help="run only these experiment groups (merged into an existing results.csv)")
    parser.add_argument("--methods", nargs="*", choices=METHODS, default=None,
                        help="run only these methods (merged into an existing results.csv)")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
