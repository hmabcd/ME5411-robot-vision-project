"""Extra figures and cost measurements used only by the report.

Writes to outputs/report/: dataset montage with the segmented target
characters, Task 1 histograms, a compact Task 2 comparison with image-quality
numbers, Otsu vs adaptive thresholding, the Task 4-5 stages, the column
projection of the cleaned line, and model size / inference time.
Run after run_all.py:  python report_figures.py
"""

import argparse
import json
import os
import pickle
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage as ndi

from image_pipeline import (DEFAULT_ROI, adaptive_binary, average_filter, clean_binary, histogram_equalize,
                            label_characters, percentile_stretch)
from models import CharacterCNN
from project_utils import (LABELS, discover_dataset, ensure_dir, load_gray, resize_gray, stratified_split,
                           use_figure_style, write_json)

use_figure_style()
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10})


def save(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def dataset_montage(data_root, output, per_class=8):
    samples = discover_dataset(data_root)
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(7.2, 6.4))
    grid = fig.add_gridspec(len(LABELS) + 2, per_class + 2, height_ratios=[1] * len(LABELS) + [0.35, 1.25],
                            hspace=0.08, wspace=0.08)
    for row, label in enumerate(LABELS):
        paths = [p for p, l in samples if l == label]
        ax = fig.add_subplot(grid[row, 0])
        ax.text(0.5, 0.5, f"'{label}'", ha="center", va="center", fontsize=11, weight="bold")
        ax.axis("off")
        for col, idx in enumerate(rng.choice(len(paths), per_class, replace=False), start=1):
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(load_gray(paths[idx]), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
    chars = sorted((Path(output).parent / "tasks_1_to_6" / "normalized_characters").glob("char_*.png"))
    sub = grid[len(LABELS) + 1, :].subgridspec(1, len(chars), wspace=0.08)
    for col, path in enumerate(chars):
        ax = fig.add_subplot(sub[0, col])
        ax.imshow(load_gray(path), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#E11D48")
    fig.text(0.5, 0.215, "Segmented and normalised target characters (Task 6 output, used for testing only)",
             ha="center", fontsize=10)
    save(fig, output / "dataset_montage.png")


def task1_histograms(original, output):
    images = [("Original", original), ("1-99 % contrast stretch", percentile_stretch(original)),
              ("Histogram equalisation", histogram_equalize(original))]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0), sharey=False)
    for ax, (title, image) in zip(axes, images):
        hist = np.bincount(image.ravel(), minlength=256)
        ax.bar(np.arange(256), hist / hist.sum() * 100, width=1.0, color="#2563EB")
        cdf = np.cumsum(hist) / hist.sum()
        twin = ax.twinx()
        twin.plot(np.arange(256), cdf, color="#E11D48", lw=1.2)
        twin.set_ylim(0, 1.02)
        twin.set_yticks([0, 0.5, 1])
        ax.set_xlim(0, 255)
        ax.set_title(title)
        ax.set_xlabel("Grey level")
    axes[0].set_ylabel("Pixels (%)")
    fig.tight_layout()
    save(fig, output / "task1_histograms.png")
    return {title: {"p1": float(np.percentile(img, 1)), "p99": float(np.percentile(img, 99)), "mean": float(img.mean()),
                    "std": float(img.std())} for title, img in images}


def region_masks(stretched):
    x0, y0, x1, y1 = DEFAULT_ROI
    cleaned = clean_binary(adaptive_binary(stretched[y0:y1, x0:x1]))
    full = np.zeros(stretched.shape, dtype=bool)
    full[y0:y1, x0:x1] = cleaned
    stroke = ndi.binary_erosion(full, np.ones((5, 5)))
    background = ~ndi.binary_dilation(full, np.ones((15, 15)))
    background[:y0] = False
    background[y1:] = False
    edge = full ^ ndi.binary_erosion(full, np.ones((3, 3)))
    return stroke, background, edge


def task2_filters(stretched, output):
    stroke, background, edge = region_masks(stretched)
    rows, images = [], [("Contrast-stretched (no filter)", stretched)]
    images += [(f"{k}x{k} averaging", average_filter(stretched, k)) for k in (3, 5, 9)]
    for title, image in images:
        img = image.astype(np.float32)
        gy, gx = np.gradient(ndi.gaussian_filter(img, 0.7))
        contrast = img[stroke].mean() - img[background].mean()
        rows.append({"filter": title, "background_std": float(img[background].std()), "contrast": float(contrast),
                     "cnr": float(contrast / img[background].std()), "edge_gradient": float(np.hypot(gx, gy)[edge].mean())})
    x0, y0, x1, y1 = DEFAULT_ROI
    # Enlarged view of the character D (the full images are in tasks_1_to_6/task2_averaging_filters.png).
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4))
    for ax, (title, image) in zip(axes, images):
        ax.imshow(image[y0 + 10:y0 + 160, x0 + 110:x0 + 220], cmap="gray", vmin=0, vmax=255)
        ax.set_title(title.replace("Contrast-stretched (no filter)", "No filter"), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(w_pad=0.3)
    save(fig, output / "task2_filters_compact.png")
    return rows


def otsu(image):
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    between = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return int(np.argmax(between))


def task4_comparison(stretched, output):
    x0, y0, x1, y1 = DEFAULT_ROI
    crop = stretched[y0:y1, x0:x1]
    smooth = ndi.gaussian_filter(crop.astype(np.float32), 2.2).astype(np.uint8)
    t_raw, t_smooth = otsu(crop), otsu(smooth)
    raw = adaptive_binary(crop)
    cleaned = clean_binary(raw)
    outline = cleaned ^ ndi.binary_erosion(cleaned, np.ones((3, 3)))
    panels = [(f"(a) Global Otsu on the crop (T = {t_raw})", crop > t_raw),
              (f"(b) Global Otsu after Gaussian sigma = 2.2 (T = {t_smooth})", smooth > t_smooth),
              ("(c) Adaptive threshold + morphology (Task 4, raw)", raw),
              ("(d) After the component filter (Task 4 result)", cleaned),
              ("(e) Outline B XOR erode(B) (Task 5 result)", outline)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 6.6))
    counts = {}
    for ax, (title, image) in zip(axes, panels):
        ax.imshow(image, cmap="gray")
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.axis("off")
        counts[title] = int(ndi.label(image, np.ones((3, 3)))[1])
    fig.tight_layout(h_pad=0.5)
    save(fig, output / "task4_threshold_comparison.png")
    _, stages = adaptive_binary(crop, return_stages=True)
    stage_counts = {name: int(ndi.label(stages[name], np.ones((3, 3)))[1])
                    for name in ("thresholded", "closed", "opened", "small_removed")}
    stage_counts["cleaned"] = int(ndi.label(cleaned, np.ones((3, 3)))[1])
    return {"otsu_raw": t_raw, "otsu_smooth": t_smooth, "components": counts, "stage_counts": stage_counts}


def projection_figure(stretched, output):
    x0, y0, x1, y1 = DEFAULT_ROI
    cleaned = clean_binary(adaptive_binary(stretched[y0:y1, x0:x1]))
    labels, count = label_characters(cleaned)
    profile = cleaned.sum(axis=0)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 2.9), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
    axes[0].imshow(cleaned, cmap="gray", aspect="auto")
    axes[0].set_yticks([])
    axes[1].fill_between(np.arange(len(profile)), profile, color="#2563EB", lw=0)
    axes[1].set_ylabel("Foreground\npixels / column", fontsize=9)
    axes[1].set_xlabel("Column in the sub-image (px)")
    axes[1].set_xlim(0, len(profile) - 1)
    zero_gaps = 0
    for idx in range(1, count + 1):
        cols = np.flatnonzero((labels == idx).any(axis=0))
        for ax in axes:
            ax.axvspan(cols[0], cols[-1], color=plt.get_cmap("tab10")((idx - 1) % 10), alpha=0.12, lw=0)
    for left, right in zip(range(1, count), range(2, count + 1)):
        a = np.flatnonzero((labels == left).any(axis=0))[-1]
        b = np.flatnonzero((labels == right).any(axis=0))[0]
        zero_gaps += int(b > a and profile[a + 1:b].max(initial=0) == 0)
    axes[0].set_title("Cleaned binary line with the extent of each connected component (shaded)", loc="left", fontsize=9.5)
    fig.tight_layout(h_pad=0.3)
    save(fig, output / "task6_projection.png")
    return {"gaps_with_empty_columns": zero_gaps, "neighbour_pairs": count - 1}


def threshold_check(stretched, output):
    """Segment the target with each threshold setting and read it with the final models."""
    from image_pipeline import normalize_character
    from predict_chip import classify
    from sensitivity import segment_target
    models = Path(__file__).resolve().parent / "outputs" / "task_7" / "models"
    x0, y0, x1, y1 = DEFAULT_ROI
    crop = stretched[y0:y1, x0:x1]
    rows, binaries = [], []
    for window, offset in [(31, c) for c in (5, 8, 11, 14, 17)] + [(w, 11) for w in (15, 21, 45, 61)]:
        characters, cleaned = segment_target(crop, window, offset)
        row = {"window": window, "offset": offset, "segments": len(characters)}
        if len(characters) == 10:
            images = [normalize_character(c) for c in characters]
            for key, (indices, _) in classify(images, models / "cnn.pt", models / "hog_classifiers.pkl").items():
                row[key] = "".join(LABELS[i] for i in indices)
        rows.append(row)
        binaries.append((f"w = {window}, c = {offset}: {len(characters)} segments", cleaned))
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 1.95))
    for ax, (title, image) in zip(axes.ravel(), binaries):
        ax.imshow(image, cmap="gray")
        ax.set_title(title, fontsize=7.5, pad=2, color="#c0392b" if "10 segments" not in title else "black")
        ax.axis("off")
    fig.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.4)
    save(fig, Path(output) / "threshold_binaries.png")
    return rows


def rejection_figure(data_root, output, coverage=0.95):
    """Where the chip characters' scores fall within the scores of the degraded validation set.

    Each character is placed at the percentile of its score among the degraded
    validation scores of the same method, so the methods share one axis; the
    rejection threshold is the (1 - coverage) percentile.
    """
    from predict_chip import validation_scores
    root = Path(__file__).resolve().parent
    models = root / "outputs" / "task_7" / "models"
    pred = json.loads((root / "outputs" / "prediction" / "predictions.json").read_text())
    scores = validation_scores(data_root, models / "cnn.pt", models / "hog_classifiers.pkl")
    # The same quantile on the degraded test set shows whether the operating point transfers to unseen data.
    from predict_chip import classify
    from train_compare import degraded, load_raw
    _, test = stratified_split(discover_dataset(data_root), 0.75, 5411)
    test_scores = {k: s for k, (_, s) in classify(degraded(load_raw(test)[0], 200), models / "cnn.pt",
                                                     models / "hog_classifiers.pkl").items() if s is not None}
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    summary = {}
    rows = (("cnn", "CNN"), ("svm", "HOG + SVM"), ("mlp", "HOG + MLP"))
    for y, (key, title) in enumerate(rows):
        values = np.sort(scores[key])
        rank = lambda v: max(0.1, float((values < v).mean() * 100))
        prefix = "cnn" if key == "cnn" else f"hog_{key}"
        known = list(zip("HD44780A00", pred[f"{prefix}_scores"])) + [("7", pred["line1"][key]["scores"][0])]
        unknown = list(zip("M2", pred["line1"][key]["scores"][1:]))
        ax.scatter([rank(v) for _, v in known], [y] * len(known), s=30, color="#1baf7a", edgecolor="white", lw=0.5,
                   zorder=3, label="known chip characters (line 2 and the 7 of line 1)" if y == 0 else None)
        ax.scatter([rank(v) for _, v in unknown], [y] * len(unknown), s=55, marker="X", color="#e34948", edgecolor="white",
                   lw=0.5, zorder=4, label="M and 2 of line 1 (not dataset classes)" if y == 0 else None)
        lowest = min(known, key=lambda t: t[1])
        for char, v in unknown:
            ax.annotate(char, (rank(v), y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5,
                        weight="bold", color="#e34948")
        # The lowest-scoring known character is labelled below its marker.
        ax.annotate(lowest[0], (rank(lowest[1]), y), xytext=(0, -15), textcoords="offset points", ha="center",
                    fontsize=8.5, weight="bold", color="#13804f")
        worst_known, best_unknown = lowest[1], max(v for _, v in unknown)
        summary[key] = {"threshold": float(np.quantile(values, 1 - coverage)),
                        "test_quantile": float(np.quantile(test_scores[key], 1 - coverage)), "min_known": float(worst_known),
                        "max_unknown": float(best_unknown), "separable": bool(best_unknown < worst_known),
                        "known_percentile_min": rank(worst_known), "unknown_percentile_max": rank(best_unknown)}
    ax.axvline(100 * (1 - coverage), color="#52514e", lw=1.0, ls="--",
               label=f"rejection threshold ({100 * coverage:.0f} % of degraded validation accepted)")
    ax.set_xscale("log")
    ax.set_xlim(0.08, 120)
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100])
    ax.set_xticklabels(["≤0.1", "0.3", "1", "3", "10", "30", "100"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([t for _, t in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.invert_yaxis()
    ax.set_xlabel("Percentile of the character's score among the degraded validation scores (log scale)", fontsize=9)
    ax.grid(axis="x", color="#e5e4e0", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    save(fig, output / "rejection_coverage.png")
    return summary


def model_costs(data_root, output):
    root = Path(__file__).resolve().parent
    models_dir = root / "outputs" / "task_7" / "models"
    samples = discover_dataset(data_root)
    _, test = stratified_split(samples, 0.75, 5411)
    images = np.stack([resize_gray(load_gray(p), 32) for p, _ in test])
    tensor = torch.from_numpy(images[:, None].astype(np.float32) / 127.5 - 1.0)
    state = torch.load(models_dir / "cnn.pt", map_location="cpu")
    cnn = CharacterCNN(len(LABELS))
    cnn.load_state_dict(state["state_dict"])
    cnn.eval()
    result = {"test_images": len(images), "cnn_parameters": int(sum(p.numel() for p in cnn.parameters())),
              "cnn_file_bytes": (models_dir / "cnn.pt").stat().st_size}
    for name, device in (("cpu", "cpu"), ("gpu", "cuda")):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        model, data = cnn.to(device), tensor.to(device)
        with torch.no_grad():
            model(data[:256])
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            for s in range(0, len(data), 256):
                model(data[s:s + 256])
            if device == "cuda":
                torch.cuda.synchronize()
        result[f"cnn_inference_seconds_{name}"] = time.perf_counter() - start
    with open(models_dir / "hog_classifiers.pkl", "rb") as handle:
        hog_models = pickle.load(handle)
    sizes = {}
    for key, model in hog_models.items():
        arrays = [v for v in vars(model).values() if isinstance(v, np.ndarray)]
        if hasattr(model, "params_"):
            sizes[key] = int(sum(p.size for p in model.params_))
        else:
            sizes[key] = int(sum(a.size for a in arrays if a.ndim >= 1 and a.size > 200))
    result["stored_parameters"] = sizes
    result["hog_file_bytes"] = (models_dir / "hog_classifiers.pkl").stat().st_size
    return result


def duplicate_check(data_root, seed=5411):
    """Test images that have a pixel-identical copy in the training set.

    The dataset stores some glyph images under more than one file name, so a
    random split puts identical images on both sides.  Returns the counts and
    the accuracy of the saved models on all test images and on the test images
    without such a copy ("unseen"), for the clean and the degraded test set.
    """
    import hashlib
    from predict_chip import classify
    from train_compare import degraded, load_raw, validation_split
    models = Path(__file__).resolve().parent / "outputs" / "task_7" / "models"
    samples = discover_dataset(data_root)
    train, test = stratified_split(samples, 0.75, seed)
    (raw_train, y_train), (raw_test, y_test) = load_raw(train), load_raw(test)
    digest = lambda image: hashlib.md5(image.tobytes()).hexdigest()
    train_hashes, test_hashes = [digest(image) for image in raw_train], [digest(image) for image in raw_test]
    in_training = set(train_hashes)
    copy = np.asarray([h in in_training for h in test_hashes])
    fit_idx, val_idx = validation_split(y_train, 0.2, seed)
    in_fit = {train_hashes[i] for i in fit_idx}
    result = {"images": len(samples), "distinct_images": len(in_training | set(test_hashes)),
              "test_images": len(test), "test_with_training_copy": int(copy.sum()),
              "validation_images": len(val_idx),
              "validation_with_fit_copy": int(sum(train_hashes[i] in in_fit for i in val_idx)),
              "accuracy": {}}
    for name, images in (("test", raw_test), ("degraded_test", degraded(raw_test, 200))):
        for key, (indices, _) in classify(images, models / "cnn.pt", models / "hog_classifiers.pkl").items():
            correct = indices == y_test
            result["accuracy"].setdefault(key, {})[name] = {"all": float(correct.mean()),
                                                            "unseen": float(correct[~copy].mean())}
    return result


METHOD_STYLE = {"cnn": ("CNN", "#2a78d6", "o"), "svm": ("HOG + SVM", "#eb6834", "s"),
                "mlp": ("HOG + MLP", "#1baf7a", "^"), "som": ("HOG + SOM", "#eda100", "D")}
SENSITIVITY_FIGURES = {
    "sens_preprocessing": ["Input size", "Framing", "Offline augmentation"],
    "sens_cnn": ["CNN learning rate", "CNN epochs", "CNN batch size", "CNN online affine"],
    "sens_svm": ["SVM C", "SVM gamma (x 1/d)", "SVM kernel"],
    "sens_features": ["Features", "HOG cells per side", "HOG orientation bins", "MLP hidden units", "SOM grid side"],
}


def load_sensitivity(path):
    import csv
    groups = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["group"], row["value"], row["method"])
            entry = groups.setdefault(key, {"test": [], "dval": [], "val": [], "target": [], "raw": {"val": [], "dval": [], "test": []}})
            for name in ("val", "dval", "test"):
                entry["raw"][name].append(float(row[f"{name}_acc"]))
            entry["test"].append(float(row["test_acc"]) * 100)
            entry["dval"].append(float(row["dval_acc"]) * 100)
            entry["val"].append(float(row["val_acc"]) * 100)
            entry["target"].append(float(row["target_correct"]))
    return groups


def sensitivity_figure(groups, names, path):
    columns = (("test", "Test accuracy (%)"), ("dval", "Degraded val. accuracy (%)"), ("target", "Target chars correct (/10)"))
    fig, axes = plt.subplots(len(names), 3, figsize=(7.2, 1.75 * len(names) + 0.4), squeeze=False)
    for row, name in enumerate(names):
        values = list(dict.fromkeys(v for g, v, _ in groups if g == name))
        methods = [m for m in METHOD_STYLE if any(g == name and mm == m for g, _, mm in groups)]
        numeric = all(v.replace('.', '', 1).isdigit() for v in values)
        x = np.arange(len(values))
        width = 0.7 / len(methods)
        for col, (key, label) in enumerate(columns):
            ax = axes[row, col]
            for k, method in enumerate(methods):
                title, colour, marker = METHOD_STYLE[method]
                stats = [groups[(name, v, method)][key] for v in values]
                mean = [np.mean(s) for s in stats]
                std = [np.std(s) for s in stats]
                offset = x + (k - (len(methods) - 1) / 2) * width
                ax.errorbar(offset, mean, yerr=std, color=colour, marker=marker, ms=4.5, lw=1.2, capsize=1.5,
                            label=title, linestyle="-" if numeric and len(values) > 2 else "none")
            ax.set_xticks(x)
            ax.set_xticklabels([v.replace("crop_", "crop\n").replace("thickness", "thick.") for v in values], fontsize=8)
            ax.tick_params(axis="y", labelsize=8)
            ax.grid(axis="y", color="#e5e4e0", lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if key == "target":
                ax.set_ylim(min(5.5, ax.get_ylim()[0]), 10.4)
            if row == 0:
                ax.set_title(label, fontsize=9)
        axes[row, 0].set_ylabel(name, fontsize=9, weight="bold")
    handles, labels = [], []
    for ax in axes[:, 0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97 if len(names) > 3 else 0.95), h_pad=0.6, w_pad=0.8)
    save(fig, path)


def proxy_figure(groups, path):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    # One point per (group, value, method), as in sensitivity.proxy_lines.
    points = [(method, stats) for (_, _, method), stats in groups.items()]
    rhos = {}
    for ax, (key, label) in zip(axes, (("val", "Clean validation (%)"), ("test", "Clean test (%)"), ("dval", "Degraded validation (%)"))):
        xs = [np.mean(s[key]) for _, s in points]
        ys = [np.mean(s["target"]) for _, s in points]
        # Same means (of fractions) and tie handling as sensitivity.py, so both report identical values.
        from sensitivity import spearman
        rho = spearman([np.mean(s["raw"][key]) for _, s in points], ys)
        rhos[key] = float(rho)
        # Many configurations share the same target count, so the markers of the four methods are
        # drawn slightly above or below the true value (by at most 0.12) and semi-transparent.
        for k, (method, (title, colour, marker)) in enumerate(METHOD_STYLE.items()):
            sel = [(x, y + 0.08 * (1.5 - k)) for (m, _), x, y in zip(points, xs, ys) if m == method]
            ax.scatter(*zip(*sel), s=20, color=colour, marker=marker, label=title, edgecolor="white", lw=0.4, alpha=0.75)
        ax.set_xlabel(label, fontsize=9)
        ax.set_title(f"Spearman ρ = {rho:.2f}", fontsize=9.5)
        ax.grid(color="#e5e4e0", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Target chars correct (/10)", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    save(fig, path)
    return {"configurations": len(points), "rho": rhos}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="dataset_2026")
    parser.add_argument("--output-dir", default="outputs/report")
    args = parser.parse_args()
    output = ensure_dir(args.output_dir)
    original = load_gray(Path(args.data_root) / "Test_Image_2026.bmp")
    stretched = percentile_stretch(original)
    stats = {"task1": task1_histograms(original, output), "task2": task2_filters(stretched, output),
             "task4": task4_comparison(stretched, output), "task6": projection_figure(stretched, output),
             "costs": model_costs(args.data_root, output), "thresholds": threshold_check(stretched, output),
             "rejection": rejection_figure(args.data_root, output),
             "duplicates": duplicate_check(args.data_root)}
    dataset_montage(args.data_root, output)
    groups = load_sensitivity(Path("outputs/sensitivity/results.csv"))
    for name, group_names in SENSITIVITY_FIGURES.items():
        sensitivity_figure(groups, group_names, output / f"{name}.png")
    stats["proxy"] = proxy_figure(groups, output / "sens_proxy.png")
    write_json(output / "report_stats.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
