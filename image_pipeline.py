"""Tasks 1-6: enhancement, filtering, binarization, outlines, segmentation.

Every stage is saved as an image in outputs/tasks_1_to_6/.  With --show the
original image and the result of each task are also displayed on screen.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import matplotlib
# Files only by default; --show keeps the interactive backend so that windows can open.
SHOW = __name__ == "__main__" and "--show" in sys.argv
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import ndimage as ndi

from project_utils import ensure_dir, load_gray, use_figure_style, write_json

use_figure_style()


DEFAULT_ROI = (30, 190, 970, 350)
# First line "7M2" (only used by predict_chip.py; M and 2 are not dataset classes).
LINE1_ROI = (270, 35, 590, 195)


def percentile_stretch(image, low=1, high=99):
    lo, hi = np.percentile(image, (low, high))
    if hi <= lo:
        return image.copy()
    return np.clip((image.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def histogram_equalize(image):
    hist = np.bincount(image.ravel(), minlength=256)
    cdf = hist.cumsum()
    valid = np.flatnonzero(hist)
    if len(valid) < 2:
        return image.copy()
    cdf_min = cdf[valid[0]]
    lut = np.round((cdf - cdf_min) * 255 / max(1, image.size - cdf_min))
    return np.clip(lut, 0, 255).astype(np.uint8)[image]


def average_filter(image, size):
    if size < 1 or size % 2 == 0:
        raise ValueError("Averaging-filter size must be a positive odd number")
    # This is an explicit box kernel; scipy only performs the convolution.
    kernel = np.ones((size, size), dtype=np.float32) / float(size * size)
    return ndi.convolve(image.astype(np.float32), kernel, mode="reflect").astype(np.uint8)


def adaptive_binary(image, window=31, offset=11.0, return_stages=False):
    """Gaussian-smoothed local-mean threshold followed by morphology.

    With return_stages=True the intermediate images are returned as well
    (used for the Task 4 stage figure).
    """
    smooth = ndi.gaussian_filter(image.astype(np.float32), sigma=2.2)
    local_mean = ndi.uniform_filter(smooth, size=window, mode="reflect")
    thresholded = smooth > (local_mean + offset)
    closed = ndi.binary_closing(thresholded, structure=np.ones((5, 3)), iterations=1)
    binary = ndi.binary_opening(closed, structure=np.ones((2, 2)), iterations=1)
    opened = binary
    labels, count = ndi.label(binary)
    if count:
        sizes = np.bincount(labels.ravel())
        keep = sizes >= 45
        keep[0] = False
        binary = keep[labels]
    if return_stages:
        stages = {"smooth": smooth, "local_mean": local_mean + offset, "thresholded": thresholded,
                  "closed": closed, "opened": opened, "small_removed": binary}
        return binary, stages
    return binary


def clean_binary(binary, min_height_ratio=0.4, min_area_ratio=0.2):
    """Keep only components that are tall and large enough to be characters.

    Background texture survives thresholding as many small blobs (< 40 px tall),
    whereas every printed character is a single component spanning most of the
    line height, so a height test separates them with a wide margin.
    """
    labels, count = ndi.label(binary, structure=np.ones((3, 3)))
    if not count:
        return binary.copy()
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = np.zeros(count + 1, dtype=bool)
    for idx, region in enumerate(ndi.find_objects(labels), start=1):
        height = region[0].stop - region[0].start
        keep[idx] = height >= min_height_ratio * binary.shape[0] and sizes[idx] >= min_area_ratio * sizes.max()
    return keep[labels]


def label_characters(binary, overlap_ratio=0.5, wide_ratio=1.6):
    """Connected-component labelling ordered left to right.

    Fragments of one broken character overlap horizontally and are merged;
    a component much wider than the median (two touching characters) is split
    at the column with the lowest foreground count.
    """
    labels, count = ndi.label(binary, structure=np.ones((3, 3)))
    spans = [[s[1].start, s[1].stop, [idx]] for idx, s in enumerate(ndi.find_objects(labels), start=1)]
    spans.sort(key=lambda span: span[0])

    merged = []
    for span in spans:
        if merged:
            prev = merged[-1]
            overlap = min(prev[1], span[1]) - max(prev[0], span[0])
            if overlap > overlap_ratio * min(prev[1] - prev[0], span[1] - span[0]):
                prev[1] = max(prev[1], span[1])
                prev[2].extend(span[2])
                continue
        merged.append(span)

    masks = [np.isin(labels, ids) for _, _, ids in merged]
    if masks:
        median = float(np.median([x1 - x0 for x0, x1, _ in merged]))
        split_masks = []
        for (x0, x1, _), mask in zip(merged, masks):
            if x1 - x0 > wide_ratio * median:
                margin = (x1 - x0) // 4
                projection = mask[:, x0 + margin : x1 - margin].sum(axis=0)
                cut = x0 + margin + int(np.argmin(projection))
                left, right = mask.copy(), mask.copy()
                left[:, cut:] = False
                right[:, :cut] = False
                split_masks.extend([left, right])
            else:
                split_masks.append(mask)
        masks = split_masks

    ordered = np.zeros(binary.shape, dtype=np.int32)
    for idx, mask in enumerate(masks, start=1):
        ordered[mask] = idx
    return ordered, len(masks)


def normalize_character(image, size=128, margin=20):
    """Convert a noisy bright-on-dark segment to the training-set convention."""
    gray = image.astype(np.float32)
    smooth = ndi.gaussian_filter(gray, sigma=2.2)
    local = ndi.uniform_filter(smooth, size=31, mode="reflect")
    mask = smooth > local + 10.0
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5)), iterations=1)
    mask = ndi.binary_opening(mask, structure=np.ones((2, 2)), iterations=1)
    labels, count = ndi.label(mask)
    if count:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        # Keep the largest component plus substantial fragments, since worn
        # printed strokes may not be fully connected.
        largest = float(sizes.max())
        keep_ids = np.flatnonzero(sizes >= max(25, 0.12 * largest))
        mask = np.isin(labels, keep_ids)
    rows, cols = np.nonzero(mask)
    if not rows.size:
        return np.full((size, size), 255, dtype=np.uint8)
    y0, y1 = rows.min(), rows.max() + 1
    x0, x1 = cols.min(), cols.max() + 1
    glyph = (255 - mask[y0:y1, x0:x1].astype(np.uint8) * 255)
    target = size - 2 * margin
    scale = min(target / max(1, glyph.shape[1]), target / max(1, glyph.shape[0]))
    new_w = max(1, int(round(glyph.shape[1] * scale)))
    new_h = max(1, int(round(glyph.shape[0] * scale)))
    resampling = getattr(Image, "Resampling", Image)
    resized = np.asarray(Image.fromarray(glyph).resize((new_w, new_h), resampling.NEAREST))
    canvas = np.full((size, size), 255, dtype=np.uint8)
    oy, ox = (size - new_h) // 2, (size - new_w) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized
    return canvas


def segment_characters(gray_crop, labels, count, pad=4):
    characters = []
    boxes = []
    for idx in range(1, count + 1):
        rows, cols = np.nonzero(labels == idx)
        box = (
            max(0, int(cols.min()) - pad),
            max(0, int(rows.min()) - pad),
            min(labels.shape[1], int(cols.max()) + 1 + pad),
            min(labels.shape[0], int(rows.max()) + 1 + pad),
        )
        bx0, by0, bx1, by1 = box
        characters.append(gray_crop[by0:by1, bx0:bx1])
        boxes.append(box)
    return characters, boxes


def segment_line(stretched, roi):
    """Tasks 3, 4 and 6 for one text line: crop, binarise, clean, label, cut out."""
    x0, y0, x1, y1 = roi
    crop = stretched[y0:y1, x0:x1]
    labels, count = label_characters(clean_binary(adaptive_binary(crop)))
    characters, boxes = segment_characters(crop, labels, count)
    return crop, characters, boxes


def _save_grid(path, images, titles, columns=3, width=7.2):
    # Sized for the A4 text width so that titles print at about 9 pt.
    rows = int(np.ceil(len(images) / columns))
    panel_w = width / columns
    panel_h = panel_w * images[0].shape[0] / images[0].shape[1] + 0.3
    fig, axes = plt.subplots(rows, columns, figsize=(width, panel_h * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, image, title in zip(axes.ravel(), images, titles):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9, pad=3)
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.4)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_task4_stages(path, crop, stages, cleaned):
    count = lambda binary: ndi.label(binary, structure=np.ones((3, 3)))[1]
    panels = [
        ("(a) Sub-image (Task 3)", crop, False),
        ("(b) Gaussian smoothing, sigma = 2.2", stages["smooth"], False),
        ("(c) Threshold surface: 31x31 local mean + 11", stages["local_mean"], False),
        ("(d) Smoothed > threshold surface", stages["thresholded"], True),
        ("(e) Closing, 5x3 element", stages["closed"], True),
        ("(f) Opening, 2x2 element", stages["opened"], True),
        ("(g) Blobs < 45 px removed", stages["small_removed"], True),
        ("(h) Component filter: Task 4 result", cleaned, True),
    ]
    # Drawn at print size (A4 text width) so the 8-pt titles stay readable in the report.
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 3.3))
    for ax, (title, image, binary) in zip(axes.T.ravel(), panels):
        if binary:
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            title += f" ({count(image)} components)"
        else:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=8, loc="left", pad=3)
        ax.axis("off")
    fig.tight_layout(h_pad=0.4, w_pad=0.8)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(image_path, output_dir="outputs/tasks_1_to_6", roi=DEFAULT_ROI, expected_characters=10):
    output = ensure_dir(output_dir)
    original = load_gray(image_path)
    stretched = percentile_stretch(original)
    equalized = histogram_equalize(original)
    _save_grid(
        output / "task1_contrast.png",
        [original, stretched, equalized],
        ["Original", "1%-99% contrast stretch", "Histogram equalization"],
    )

    sizes = [3, 5, 9]
    smoothed = [average_filter(stretched, size) for size in sizes]
    _save_grid(
        output / "task2_averaging_filters.png",
        [stretched, *smoothed],
        ["Contrast-stretched", *[f"{size}x{size} averaging" for size in sizes]],
        columns=2,
    )

    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= original.shape[1] and 0 <= y0 < y1 <= original.shape[0]):
        raise ValueError(f"ROI {roi} is outside image bounds {original.shape[::-1]}")
    crop = stretched[y0:y1, x0:x1]
    Image.fromarray(crop).save(output / "task3_subimage.png")

    binary, stages = adaptive_binary(crop, return_stages=True)
    cleaned = clean_binary(binary)
    Image.fromarray((binary * 255).astype(np.uint8)).save(output / "task4_binary.png")
    Image.fromarray((cleaned * 255).astype(np.uint8)).save(output / "task4_binary_clean.png")
    _save_task4_stages(output / "task4_stages.png", crop, stages, cleaned)
    outline = np.logical_xor(cleaned, ndi.binary_erosion(cleaned, structure=np.ones((3, 3))))
    Image.fromarray((outline * 255).astype(np.uint8)).save(output / "task5_outlines.png")

    labels, count = label_characters(cleaned)
    if count != expected_characters:
        print(f"Warning: found {count} characters, expected {expected_characters}")
    characters, boxes = segment_characters(crop, labels, count)
    char_dir = ensure_dir(output / "characters")
    normalized_dir = ensure_dir(output / "normalized_characters")
    for old in char_dir.glob("char_*.png"):
        old.unlink()
    for old in normalized_dir.glob("char_*.png"):
        old.unlink()
    for idx, character in enumerate(characters, start=1):
        Image.fromarray(character).save(char_dir / f"char_{idx:02d}.png")
        Image.fromarray(normalize_character(character)).save(normalized_dir / f"char_{idx:02d}.png")

    colors = plt.get_cmap("tab10")
    label_rgb = np.zeros((*labels.shape, 3), dtype=np.float32)
    for idx in range(1, count + 1):
        label_rgb[labels == idx] = colors((idx - 1) % 10)[:3]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 2.9))
    axes[0].imshow(crop, cmap="gray", vmin=0, vmax=255)
    axes[1].imshow(label_rgb)
    for ax in axes:
        for idx, (bx0, by0, bx1, by1) in enumerate(boxes, start=1):
            ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor="lime", linewidth=0.9))
            ax.text(bx0 + 3, by0 + 14, str(idx), color="yellow", fontsize=8, weight="bold")
        ax.axis("off")
    axes[0].set_title(f"Connected-component segmentation ({count} characters)", fontsize=9, pad=3)
    axes[1].set_title("Label map (one colour per character)", fontsize=9, pad=3)
    fig.tight_layout(pad=0.3, h_pad=0.6)
    fig.savefig(output / "task6_labeled_segments.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "source_image": str(Path(image_path)),
        "image_shape_hw": list(original.shape),
        "roi_xyxy": list(roi),
        "contrast_percentiles": [1, 99],
        "averaging_filter_sizes": sizes,
        "adaptive_threshold": {"window": 31, "offset": 11.0},
        "component_filter": {"min_height_ratio": 0.4, "min_area_ratio": 0.2},
        "expected_characters": expected_characters,
        "segments_found": len(boxes),
        "boxes_xyxy_in_crop": [list(box) for box in boxes],
    }
    write_json(output / "run_metadata.json", metadata)
    return {**metadata, "characters": characters, "binary": cleaned, "crop": crop}


def show_on_screen(image_path, output_dir):
    """Task 1 asks for the image to be displayed: one window for the original
    image and one for the saved result of each task."""
    output = Path(output_dir)
    windows = [("Task 1 - original image", Path(image_path))] + [
        (title, output / name) for title, name in (
            ("Task 1 - contrast enhancement", "task1_contrast.png"),
            ("Task 2 - averaging filters", "task2_averaging_filters.png"),
            ("Task 3 - sub-image", "task3_subimage.png"),
            ("Task 4 - binarisation stages", "task4_stages.png"),
            ("Task 5 - outlines", "task5_outlines.png"),
            ("Task 6 - segmentation and labels", "task6_labeled_segments.png"),
        )]
    for title, path in windows:
        image = np.asarray(Image.open(path))
        height = min(6.0, 9.0 * image.shape[0] / image.shape[1] + 0.4)
        fig, ax = plt.subplots(num=title, figsize=(9.0, height))
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        fig.tight_layout()
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="dataset_2026/Test_Image_2026.bmp")
    parser.add_argument("--output-dir", default="outputs/tasks_1_to_6")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=DEFAULT_ROI)
    parser.add_argument("--expected-characters", type=int, default=10)
    parser.add_argument("--show", action="store_true",
                        help="also display the original image and the result of each task on screen")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_pipeline(args.image, args.output_dir, tuple(args.roi), args.expected_characters)
    print(f"Wrote Tasks 1-6 outputs to {Path(args.output_dir).resolve()}")
    print(f"Segmented {result['segments_found']} characters")
    if args.show:
        show_on_screen(args.image, args.output_dir)
