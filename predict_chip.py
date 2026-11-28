"""Apply trained Task-7 classifiers to the characters of the chip image.

Line 2 (HD44780A00, the Task 3-6 sub-image) is read as a closed-set problem.
Line 1 (7M2) is read as well: 7 is a dataset class, M and 2 are not, so every
method also gets a rejection threshold.  The threshold of a method is the
score that a given fraction (--coverage) of the degraded validation images
reaches; it is set without looking at the target image.
"""

import argparse
import os
import pickle
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

from image_pipeline import DEFAULT_ROI, LINE1_ROI, normalize_character, percentile_stretch, run_pipeline, segment_line
from models import CharacterCNN, hog_descriptor
from project_utils import (LABELS, discover_dataset, ensure_dir, load_gray, resize_gray, stratified_split,
                           use_figure_style, write_json)

use_figure_style()

NAMES = {"cnn": "CNN", "svm": "HOG+SVM", "mlp": "HOG+MLP", "som": "HOG+SOM"}
# SVM: uncalibrated margin of the winning one-vs-rest classifier; CNN/MLP: softmax probability; SOM: none.
SCORE_NAMES = {"cnn": "P", "svm": "f", "mlp": "P"}


def _load_cnn(checkpoint_path):
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = CharacterCNN(len(checkpoint["labels"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["image_size"]


def classify(images, cnn_model, hog_models):
    """images: 128x128 dark-on-white glyphs. Returns {method: (label indices, scores or None)}."""
    model, size = _load_cnn(cnn_model)
    arrays = np.stack([resize_gray(image, size) for image in images])
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(arrays[:, None].astype(np.float32) / 127.5 - 1.0)), dim=1).numpy()
    results = {"cnn": (probabilities.argmax(axis=1), probabilities.max(axis=1))}
    with open(hog_models, "rb") as handle:
        models = pickle.load(handle)
    features = np.stack([hog_descriptor(resize_gray(image, 32)) for image in images])
    for key, hog_model in models.items():
        indices = hog_model.predict(features)
        scores = hog_model.decision_function(features).max(axis=1) if hasattr(hog_model, "decision_function") else None
        results[key] = (indices, scores)
    return results


def validation_scores(data_root, cnn_model, hog_models, seed=5411):
    """Scores of every method on the degraded validation set of train_compare.py."""
    from train_compare import degraded, load_raw, validation_split
    train, _ = stratified_split(discover_dataset(data_root), 0.75, seed)
    raw, labels = load_raw(train)
    _, val_idx = validation_split(labels, 0.2, seed)
    results = classify(degraded(raw[val_idx], 100), cnn_model, hog_models)
    return {key: scores for key, (_, scores) in results.items() if scores is not None}


def read_line(characters, cnn_model, hog_models, thresholds):
    images = [normalize_character(character) for character in characters]
    rows = {}
    for key, (indices, scores) in classify(images, cnn_model, hog_models).items():
        labels = [LABELS[i] for i in indices]
        accepted = [True] * len(labels) if scores is None else [bool(s >= thresholds[key]) for s in scores]
        rows[key] = {"labels": labels, "scores": None if scores is None else [float(s) for s in scores],
                     "accepted": accepted, "text": "".join(labels),
                     "text_with_rejection": "".join(l if a else "?" for l, a in zip(labels, accepted))}
    return rows


LINE2_TEXT, LINE1_TEXT = "HD44780A00", "7M2"
FULL_NAMES = {"cnn": "CNN", "svm": "HOG + SVM", "mlp": "HOG + MLP", "som": "HOG + SOM"}
SCORE_NOTES = {"cnn": "soft-max probability P", "svm": "decision value f", "mlp": "soft-max probability P", "som": "no score"}
# Cell colours of the result table: fill and text.
STATES = {"ok": ("#E1F2E8", "#14532D"), "low": ("#FCE8C3", "#7A4A00"), "bad": ("#F8D2D0", "#8E1B16")}


def _cell_state(known, correct, accepted, rejection):
    if not rejection:  # closed-set reading: the label counts, a low score is only flagged
        return "bad" if not correct else ("ok" if accepted else "low")
    if known:
        return "low" if not accepted else ("ok" if correct else "bad")
    return "bad" if accepted else "ok"


def plot_reading(path, characters, rows, thresholds, truth=None, rejection=False, overview=None):
    """Characters of one text line (one column each) above a table of the readings.

    Image rows: the grey Task 6 segments at their true relative size and the
    normalised classifier inputs.  Table: the correct character, then one row
    per method with its label and score.  With rejection=True a character below
    the method's threshold is shown as "?" (the label and score underneath) and
    a "?" is the correct answer for characters that are not dataset classes.
    overview=(crop, boxes) replaces the segment row by the sub-image with boxes.
    """
    n = len(characters)
    if truth is not None and len(truth) != n:
        truth = None  # other ROI or failed segmentation: no reference to compare with
    col, label_w, row_h, gap, legend_h = (0.8 if overview else 0.595), 1.2, 0.36, 0.05, 0.3
    max_h, max_w = max(c.shape[0] for c in characters), max(c.shape[1] for c in characters)
    image_rows = [("Classifier input", [normalize_character(c) for c in characters], col)]
    if overview is None:
        segments = []
        for character in characters:  # white canvas of a common size keeps the relative scale
            canvas = np.full((max_h, max_w), 255, dtype=np.uint8)
            oy, ox = (max_h - character.shape[0]) // 2, (max_w - character.shape[1]) // 2
            canvas[oy : oy + character.shape[0], ox : ox + character.shape[1]] = character
            segments.append(canvas)
        image_rows.insert(0, ("Task 6 segment", segments, col * max_h / max_w))
    table_rows = len(rows) + (truth is not None)
    body_h = sum(h + gap for _, _, h in image_rows) + table_rows * row_h
    over_w = 2.5 if overview else 0.0
    width = 7.2 if overview is None else over_w + 0.2 + label_w + n * col + 0.1
    height = body_h + legend_h + 0.06
    fig = plt.figure(figsize=(width, height))
    place = lambda x, y, w, h: fig.add_axes([x / width, y / height, w / width, h / height])
    x0, y = width - n * col - 0.05, height - 0.03

    if overview:
        crop, boxes = overview
        over_h = over_w * crop.shape[0] / crop.shape[1]
        ax = place(0.05, legend_h + (body_h - over_h) / 2, over_w, over_h)
        ax.imshow(crop, cmap="gray", vmin=0, vmax=255)
        for idx, (bx0, by0, bx1, by1) in enumerate(boxes, start=1):
            ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor="lime", linewidth=1.0))
            ax.text(bx0 + 3, by0 + 16, str(idx), color="yellow", fontsize=8, weight="bold")
        ax.set_title("Sub-image of the line with the Task 6 boxes", fontsize=8, pad=3)
        ax.axis("off")

    for title, images, h in image_rows:
        y -= h
        for k, image in enumerate(images):
            ax = place(x0 + k * col + 0.025, y, col - 0.05, h)
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#CBD5E1")
                spine.set_linewidth(0.6)
        fig.text((x0 - 0.1) / width, (y + h / 2) / height, title, ha="right", va="center", fontsize=8, weight="bold")
        y -= gap

    ax = place(x0, y - table_rows * row_h, n * col, table_rows * row_h)
    ax.set_xlim(0, n)
    ax.set_ylim(table_rows, 0)
    ax.axis("off")
    label_x = (x0 - 0.1) / width

    def row_label(r, name, note):
        centre = (y - (r + 0.5) * row_h) / height
        fig.text(label_x, centre + (0.07 / height if note else 0), name, ha="right", va="center", fontsize=8, weight="bold")
        if note:
            fig.text(label_x, centre - 0.075 / height, note, ha="right", va="center", fontsize=6.3, color="#4B5563")

    r = 0
    if truth is not None:
        row_label(0, "Correct reading", None)
        for k, char in enumerate(truth):
            known = char in LABELS
            ax.add_patch(Rectangle((k + 0.04, 0.07), 0.92, 0.86, facecolor="#ECEEF2", edgecolor="none"))
            ax.text(k + 0.5, 0.5 if known or not rejection else 0.4, char if known or not rejection else "?",
                    ha="center", va="center", fontsize=10, weight="bold")
            if rejection and not known:
                ax.text(k + 0.5, 0.78, f"{char} is not a class", ha="center", va="center", fontsize=6.3, color="#4B5563")
        r = 1
    for key, row in rows.items():
        scored = row["scores"] is not None
        note = SCORE_NOTES[key] if not rejection or not scored else f"reject if {SCORE_NAMES[key]} < {thresholds[key]:.2f}".replace("-", "−")
        row_label(r, FULL_NAMES[key], note)
        for k, label in enumerate(row["labels"]):
            # Without rejection the threshold only decides between "correct" and "correct but low score".
            accepted = row["accepted"][k] if rejection or not scored else bool(row["scores"][k] >= thresholds[key])
            known = truth is None or truth[k] in LABELS
            fill, ink = ("#F3F4F6", "#111827") if truth is None else STATES[
                _cell_state(known, known and label == truth[k], accepted, rejection)]
            ax.add_patch(Rectangle((k + 0.04, r + 0.07), 0.92, 0.86, facecolor=fill, edgecolor="none"))
            shown = "?" if rejection and not accepted else label
            detail = "" if not scored else f"{SCORE_NAMES[key]} = {row['scores'][k]:.2f}".replace("-", "−")
            if shown == "?":
                detail = f"{label}, {detail}"
            ax.text(k + 0.5, r + (0.4 if detail else 0.5), shown, ha="center", va="center", fontsize=10, weight="bold", color=ink)
            if detail:
                ax.text(k + 0.5, r + 0.78, detail, ha="center", va="center", fontsize=6.3, color=ink)
        r += 1

    if truth is not None:
        texts = ({"ok": "correct", "low": "correct, but below the method's rejection threshold", "bad": "wrong"} if not rejection else
                 {"ok": "correct decision", "low": "known character rejected", "bad": "misread, or unknown character accepted"})
        ax = place(0, 0, width, legend_h)
        ax.set_xlim(0, width)
        ax.set_ylim(0, legend_h)
        ax.axis("off")
        # Measure the entries first so that the legend can be centred under the figure.
        entries = [(state, ax.text(0, 0.1, texts[state], fontsize=7, va="center")) for state in ("ok", "low", "bad")]
        renderer = fig.canvas.get_renderer()
        widths = [entry.get_window_extent(renderer).width / fig.dpi for _, entry in entries]
        x = (width - sum(widths) - len(entries) * 0.2 - (len(entries) - 1) * 0.3) / 2
        for (state, entry), text_width in zip(entries, widths):
            ax.add_patch(Rectangle((x, 0.045), 0.14, 0.11, facecolor=STATES[state][0], edgecolor="#9CA3AF", linewidth=0.5))
            entry.set_position((x + 0.2, 0.1))
            x += 0.2 + text_width + 0.3
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(args):
    output = ensure_dir(args.output_dir)
    # Same split seed as the training run, so the calibration images are that run's validation images.
    scores = validation_scores(args.data_root, args.cnn_model, args.hog_models, args.seed)
    thresholds = {key: float(np.quantile(values, 1.0 - args.coverage)) for key, values in scores.items()}

    pipeline = run_pipeline(args.image, args.pipeline_output, tuple(args.roi), args.expected_characters)
    line2 = read_line(pipeline["characters"], args.cnn_model, args.hog_models, thresholds)
    plot_reading(output / "target_predictions.png", pipeline["characters"], line2, thresholds, truth=LINE2_TEXT)

    crop1, characters1, boxes1 = segment_line(percentile_stretch(load_gray(args.image)), tuple(args.line1_roi))
    line1 = read_line(characters1, args.cnn_model, args.hog_models, thresholds)
    plot_reading(output / "line1_predictions.png", characters1, line1, thresholds, truth=LINE1_TEXT, rejection=True,
                 overview=(crop1, boxes1))

    result = {"segments": len(pipeline["characters"]), "coverage": args.coverage, "thresholds": thresholds,
              "line1": {"roi": list(args.line1_roi), "segments": len(characters1), "boxes": [list(b) for b in boxes1],
                        **{key: row for key, row in line1.items()}}}
    for key, row in line2.items():
        prefix = "cnn" if key == "cnn" else f"hog_{key}"
        result[f"{prefix}_text"] = row["text"]
        result[f"{prefix}_text_with_rejection"] = row["text_with_rejection"]
        if row["scores"] is not None:
            result[f"{prefix}_scores"] = row["scores"]
    write_json(output / "predictions.json", result)
    for key in line2:
        print(f"{NAMES[key]:8s} line 2: {line2[key]['text']} (with rejection {line2[key]['text_with_rejection']}), "
              f"line 1: {line1[key]['text']} (with rejection {line1[key]['text_with_rejection']})")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="dataset_2026/Test_Image_2026.bmp")
    parser.add_argument("--data-root", default="dataset_2026")
    parser.add_argument("--pipeline-output", default="outputs/tasks_1_to_6")
    parser.add_argument("--output-dir", default="outputs/prediction")
    parser.add_argument("--cnn-model", default="outputs/task_7/models/cnn.pt")
    parser.add_argument("--hog-models", default="outputs/task_7/models/hog_classifiers.pkl")
    parser.add_argument("--roi", type=int, nargs=4, default=DEFAULT_ROI)
    parser.add_argument("--line1-roi", type=int, nargs=4, default=LINE1_ROI)
    parser.add_argument("--coverage", type=float, default=0.95,
                        help="fraction of degraded validation images a method must accept (sets the rejection threshold)")
    parser.add_argument("--expected-characters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=5411, help="split seed of the training run (train_compare.py --seed)")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
