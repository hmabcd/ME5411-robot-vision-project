"""Demo: read the microchip label with the pretrained models.

    python demo.py --image dataset_2026/Test_Image_2026.bmp
    python demo.py --image dataset_2026/Test_Image_2026.bmp --gif

No training and no character dataset are needed.  The script

1. runs Tasks 1-6 on the image (contrast stretch, averaging filters, line
   crop, adaptive binarisation, outlines, connected-component segmentation),
2. classifies both text lines with the four pretrained classifiers in
   pretrained/ (CNN, HOG + SVM, HOG + MLP, HOG + SOM), using the rejection
   thresholds stored with them for the characters of "7M2" that are not
   dataset classes, and
3. with --gif, writes an animation of every processing step.

Everything is written to demo_output/ (or --output-dir).
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from image_pipeline import (DEFAULT_ROI, LINE1_ROI, adaptive_binary, average_filter, clean_binary, label_characters,
                            normalize_character, percentile_stretch, run_pipeline, segment_line)
from predict_chip import LINE1_TEXT, LINE2_TEXT, NAMES, plot_reading, read_line
from project_utils import ensure_dir, load_gray

import matplotlib.pyplot as plt  # backend and font are set by image_pipeline

ROOT = Path(__file__).resolve().parent


def _frame(image, title, subtitle, size=(8.0, 4.2), cmap="gray"):
    """One animation frame: a title, a one-line explanation and the image."""
    fig = plt.figure(figsize=size, dpi=110)
    fig.text(0.03, 0.94, title, fontsize=14, fontweight="bold", color="#1F2937", va="top")
    fig.text(0.03, 0.85, subtitle, fontsize=10.5, color="#4B5563", va="top")
    ax = fig.add_axes([0.03, 0.04, 0.94, 0.74])
    ax.imshow(image, cmap=cmap, vmin=0, vmax=255) if image.ndim == 2 else ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#CBD5E1")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return Image.open(buffer).convert("RGB")


def make_gif(path, image_path, reading_png):
    """Animation of the processing chain, ending with the reading of line 2."""
    original = load_gray(image_path)
    stretched = percentile_stretch(original)
    x0, y0, x1, y1 = DEFAULT_ROI
    crop = stretched[y0:y1, x0:x1]
    binary, stages = adaptive_binary(crop, return_stages=True)
    cleaned = clean_binary(binary)
    outline = np.logical_xor(cleaned, ndi.binary_erosion(cleaned, structure=np.ones((3, 3))))
    labels, count = label_characters(cleaned)
    colours = plt.get_cmap("tab10")
    label_map = np.zeros((*labels.shape, 3))
    for idx in range(1, count + 1):
        label_map[labels == idx] = colours((idx - 1) % 10)[:3]
    components = lambda b: ndi.label(b, structure=np.ones((3, 3)))[1]
    to_grey = lambda b: (b * 255).astype(np.uint8)

    frames = [
        _frame(original, "Task 1 · Original image", "990 × 367 px; the characters are bright dots on a textured surface"),
        _frame(stretched, "Task 1 · Contrast stretch", "1st–99th grey-level percentile mapped to 0–255"),
        _frame(average_filter(stretched, 5), "Task 2 · 5 × 5 averaging filter", "smooths the ring texture but blurs the edges (comparison only)"),
        _frame(crop, "Task 3 · Sub-image of the line HD44780A00", "x 30–970, y 190–350"),
        _frame(to_grey(stages["thresholded"]), "Task 4 · Adaptive threshold",
               f"pixel > 31 × 31 local mean + 11 after Gaussian smoothing: {components(stages['thresholded'])} components"),
        _frame(to_grey(cleaned), "Task 4 · Morphology + component filter",
               f"keep tall, large components only: {components(cleaned)} components, one per character"),
        _frame(to_grey(outline), "Task 5 · Character outlines", "B XOR erode(B): one-pixel boundaries"),
        _frame(label_map, "Task 6 · Segmentation and labelling", f"8-connected components, ordered left to right: {count} characters"),
        _frame(np.hstack([normalize_character(c) for c in segment_line(stretched, DEFAULT_ROI)[1]]),
               "Classifier input", "every character normalised to 128 × 128, dark on white, like the training data"),
    ]
    # Last frame: the reading table, scaled into the same canvas.
    reading = Image.open(reading_png).convert("RGB")
    canvas = Image.new("RGB", frames[0].size, "white")
    title = _frame(np.full((10, 10), 255, np.uint8), "Task 7 · Reading the line",
                   "CNN and HOG + SVM read HD44780A00; red: wrong, amber: low score")
    canvas.paste(title.crop((0, 0, canvas.width, int(canvas.height * 0.2))), (0, 0))
    scale = min(canvas.width * 0.94 / reading.width, canvas.height * 0.78 / reading.height)
    reading = reading.resize((int(reading.width * scale), int(reading.height * scale)), Image.LANCZOS)
    canvas.paste(reading, ((canvas.width - reading.width) // 2, int(canvas.height * 0.2)))
    frames.append(canvas)

    palette = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in frames]
    palette[0].save(path, save_all=True, append_images=palette[1:], duration=[1600] * (len(frames) - 1) + [4000], loop=0,
                    optimize=True)


def main(args):
    output = ensure_dir(args.output_dir)
    models = Path(args.models)
    cnn, hog = models / "cnn.pt", models / "hog_classifiers.pkl"
    thresholds = json.loads((models / "thresholds.json").read_text(encoding="utf-8"))

    pipeline = run_pipeline(args.image, output / "tasks_1_to_6", DEFAULT_ROI, 10)
    print(f"Tasks 1-6: {pipeline['segments_found']} characters segmented, figures in {output / 'tasks_1_to_6'}")

    line2 = read_line(pipeline["characters"], cnn, hog, thresholds)
    plot_reading(output / "line2_reading.png", pipeline["characters"], line2, thresholds, truth=LINE2_TEXT)
    crop1, characters1, boxes1 = segment_line(percentile_stretch(load_gray(args.image)), LINE1_ROI)
    line1 = read_line(characters1, cnn, hog, thresholds)
    plot_reading(output / "line1_reading.png", characters1, line1, thresholds, truth=LINE1_TEXT, rejection=True,
                 overview=(crop1, boxes1))

    print(f"\n{'method':10s}{'line 2':14s}{'line 1 (? = rejected)':s}")
    for key in line2:
        print(f"{NAMES[key]:10s}{line2[key]['text']:14s}{line1[key]['text_with_rejection']}")
    print(f"\nCorrect: line 2 = {LINE2_TEXT}, line 1 = 7?? (M and 2 are not dataset classes)")
    if args.gif:
        make_gif(output / "pipeline.gif", args.image, output / "line2_reading.png")
        print(f"Animation: {output / 'pipeline.gif'}")
    print(f"Figures: {output}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default="dataset_2026/Test_Image_2026.bmp", help="the chip image of the course")
    parser.add_argument("--models", default=str(ROOT / "pretrained"), help="folder with cnn.pt, hog_classifiers.pkl, thresholds.json")
    parser.add_argument("--output-dir", default="demo_output")
    parser.add_argument("--gif", action="store_true", help="also write an animation of every step")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
