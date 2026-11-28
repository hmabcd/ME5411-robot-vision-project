"""Pipeline figures of the report with an example image at every step.

  Fig. 2  flow_task7_pipeline.png   Task 7: data, augmentation, model selection, classifiers, evaluation
  Fig. 3  flow_tasks_1_to_6.png     Tasks 1-6: the result of every step on the target image
  Fig. 18 svm_smo_flow.png          SMO solver: flow chart and its progress on a 2-D toy problem
  Fig. 20 flow_recognition.png      recognition of one target character by every method

Every image is computed from the data, the target image and the saved results
(outputs/prediction/predictions.json), so the figures always match the code.
The figures are drawn on a centimetre grid at their print size in the report
(16 cm wide); flowcharts.py calls them.
"""

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from scipy import ndimage as ndi

from image_pipeline import (DEFAULT_ROI, adaptive_binary, average_filter, clean_binary, label_characters,
                            normalize_character, percentile_stretch, segment_characters)
from models import hog_descriptor
from project_utils import LABELS, discover_dataset, load_gray, resize_gray

ROOT = Path(__file__).resolve().parent
FONT = ["Arial", "DejaVu Sans"]
MONO = ["Consolas", "DejaVu Sans Mono"]
INK, MUTED, EDGE, FRAME = "#1F2937", "#4B5563", "#475569", "#CBD5E1"
TASK = {"Input": "#475569", "Task 1": "#2563EB", "Task 2": "#7C3AED", "Task 3": "#0891B2", "Task 4": "#16A34A",
        "Task 5": "#D97706", "Task 6": "#E11D48", "Output": "#15803D"}
# Panel backgrounds and borders.
TINT = {"blue": ("#EFF6FF", "#BFDBFE"), "amber": ("#FFFBEB", "#FDE68A"), "slate": ("#F8FAFC", "#CBD5E1"),
        "violet": ("#F5F3FF", "#DDD6FE"), "green": ("#F0FDF4", "#BBF7D0"), "white": ("#FFFFFF", "#94A3B8")}
# Result cells: fill and text, as in the reading figures of predict_chip.py.
STATE = {"ok": ("#E1F2E8", "#14532D"), "bad": ("#F8D2D0", "#8E1B16")}


class Canvas:
    """A figure with centimetre coordinates: origin at the top left, y pointing down."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.fig = plt.figure(figsize=(width / 2.54, height / 2.54))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")

    def text(self, x, y, text, size=7.0, weight="normal", color=INK, ha="left", va="center", family=None, **kwargs):
        return self.ax.text(x, y, text, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
                            family=family or FONT, **kwargs)

    def lines(self, x, y, rows, ha="left", step=0.33):
        """Rows of (text, size, weight, colour) starting at y; returns the y below the last row."""
        for text, size, weight, color in rows:
            self.text(x, y, text, size, weight, color, ha=ha)
            y += step
        return y

    def image(self, image, x, y, width=None, height=None, border=FRAME, dashed=False, smooth=True, lw=0.6):
        """Image with a thin frame; give the width or the height, the other follows the aspect ratio."""
        image = np.asarray(image)
        if image.dtype == bool:
            image = image.astype(np.uint8) * 255
        if width is None:
            width = height * image.shape[1] / image.shape[0]
        if height is None:
            height = width * image.shape[0] / image.shape[1]
        grey = {"cmap": "gray", "vmin": 0, "vmax": 255} if image.ndim == 2 else {}
        self.ax.imshow(image, extent=(x, x + width, y + height, y), aspect="auto", zorder=2,
                       interpolation="antialiased" if smooth else "nearest", **grey)
        self.ax.add_patch(Rectangle((x, y), width, height, fill=False, edgecolor=border, lw=lw, zorder=3,
                                    linestyle=(0, (3, 2)) if dashed else "-"))
        return width, height

    def box(self, x, y, width, height, fill="#FFFFFF", edge=FRAME, lw=0.7, radius=0.12, dashed=False, zorder=1):
        self.ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
                                         facecolor=fill, edgecolor=edge, lw=lw, zorder=zorder,
                                         linestyle=(0, (3, 2)) if dashed else "-"))

    def panel(self, x, y, width, height, tint, title=None):
        fill, edge = TINT[tint]
        self.box(x, y, width, height, fill, edge, lw=0.7, radius=0.18, zorder=0)
        if title:
            self.text(x + 0.18, y + 0.3, title, 7.2, "bold", "#334155")

    def arrow(self, points, dashed=False, color=EDGE, lw=0.8):
        """Polyline through the points with an arrow head at the last one."""
        style = (0, (3, 2)) if dashed else "-"
        for (x0, y0), (x1, y1) in zip(points[:-2], points[1:-1]):
            self.ax.plot([x0, x1], [y0, y1], color=color, lw=lw, linestyle=style, solid_capstyle="butt", zorder=4)
        self.ax.annotate("", xy=points[-1], xytext=points[-2], zorder=4,
                         arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=color, lw=lw,
                                         linestyle=style, shrinkA=0, shrinkB=0))

    def inset(self, x, y, width, height):
        """An ordinary matplotlib axes placed on the centimetre grid (for plots inside a figure)."""
        ax = self.fig.add_axes([x / self.width, 1 - (y + height) / self.height, width / self.width, height / self.height])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(FRAME)
            spine.set_linewidth(0.6)
        return ax

    def node(self, cx, y, width, height, title, details=(), kind="process", step=0.34):
        """Flow-chart box: bold title and smaller detail lines, centred."""
        fill, edge = {"process": ("#FFFFFF", "#64748B"), "io": ("#DBEAFE", "#2563EB"), "key": ("#FFE4E6", "#E11D48"),
                      "out": ("#DCFCE7", "#16A34A")}[kind]
        self.box(cx - width / 2, y, width, height, fill, edge, lw=0.8)
        rows = [(title, 7.0, "bold", INK)] + [(d, 6.5, "normal", MUTED) for d in details]
        self.lines(cx, y + height / 2 - (len(rows) - 1) * step / 2, rows, ha="center", step=step)

    def diamond(self, cx, cy, width, height, text):
        self.ax.add_patch(Polygon([(cx, cy - height / 2), (cx + width / 2, cy), (cx, cy + height / 2), (cx - width / 2, cy)],
                                  closed=True, facecolor="#FEF3C7", edgecolor="#D97706", lw=0.8, zorder=1))
        self.text(cx, cy, text, 6.9, ha="center")

    def save(self, output, name):
        self.ax.set_xlim(0, self.width)
        self.ax.set_ylim(self.height, 0)
        for ext in ("png", "pdf"):
            self.fig.savefig(Path(output) / f"{name}.{ext}", dpi=300)
        plt.close(self.fig)
        print(f"Wrote {Path(output) / name}.png/.pdf")


def wrap(text, width):
    return textwrap.wrap(text, width) or [""]


def hog_picture(c, image32, x, y, size):
    """The HOG cells of a 32 x 32 image: in each of the 4 x 4 cells, one stroke per orientation bin,
    drawn along the edge direction (perpendicular to the gradient), longer and darker for larger values."""
    hist = hog_descriptor(image32).reshape(4, 4, 9)
    cell = size / 4
    c.ax.add_patch(Rectangle((x, y), size, size, facecolor="white", edgecolor=FRAME, lw=0.6, zorder=2))
    for k in range(1, 4):
        c.ax.plot([x + k * cell] * 2, [y, y + size], color="#E5E7EB", lw=0.4, zorder=2)
        c.ax.plot([x, x + size], [y + k * cell] * 2, color="#E5E7EB", lw=0.4, zorder=2)
    top = hist.max()
    for row in range(4):
        for col in range(4):
            cx, cy = x + (col + 0.5) * cell, y + (row + 0.5) * cell
            for b in range(9):
                v = hist[row, col, b] / top
                if v < 0.08:
                    continue
                theta = (b + 0.5) * np.pi / 9          # gradient direction; image y points down, as here
                dx, dy = -np.sin(theta), np.cos(theta)  # edge direction
                half = 0.46 * cell * v
                c.ax.plot([cx - dx * half, cx + dx * half], [cy - dy * half, cy + dy * half], color="#1D4ED8",
                          lw=0.3 + 1.1 * v, alpha=0.3 + 0.7 * v, solid_capstyle="round", zorder=3)


def colour_labels(labels, count):
    colours = plt.get_cmap("tab10")
    rgb = np.zeros((*labels.shape, 3))
    for idx in range(1, count + 1):
        rgb[labels == idx] = colours((idx - 1) % 10)[:3]
    return rgb


# --------------------------------------------------------------------------
# Fig. 3: Tasks 1-6

def tasks_1_to_6(output, image_path):
    original = load_gray(image_path)
    stretched = percentile_stretch(original)
    averaged = average_filter(stretched, 5)
    x0, y0, x1, y1 = DEFAULT_ROI
    crop = stretched[y0:y1, x0:x1]
    binary, stages = adaptive_binary(crop, return_stages=True)
    cleaned = clean_binary(binary)
    outline = np.logical_xor(cleaned, ndi.binary_erosion(cleaned, structure=np.ones((3, 3))))
    labels, count = label_characters(cleaned)
    characters, boxes = segment_characters(crop, labels, count)
    components = lambda b: ndi.label(b, structure=np.ones((3, 3)))[1]

    c = Canvas(16.0, 16.9)

    # Top row: Task 1 and the Task 2 comparison, side by side.
    width, gap, top = 4.95, 0.45, 1.05
    tops = [("Input", "(a) Original image", f"{original.shape[1]} × {original.shape[0]} px, 8-bit grey", original, False),
            ("Task 1", "(b) Contrast stretch", "1st–99th percentile → 0–255", stretched, False),
            ("Task 2", "(c) 5 × 5 averaging", "3 × 3, 9 × 9 compared · not used further", averaged, True)]
    for k, (task, title, detail, image, dashed) in enumerate(tops):
        x = 0.1 + k * (width + gap)
        c.lines(x, 0.2, [(task.upper(), 6.2, "bold", TASK[task]), (title, 7.4, "bold", INK), (detail, 6.4, "normal", MUTED)],
                step=0.3)
        _, height = c.image(image, x, top, width, dashed=dashed)
    mid = top + height / 2
    c.arrow([(0.1 + width + 0.04, mid), (0.1 + width + gap - 0.04, mid)])
    c.arrow([(0.1 + 2 * width + gap + 0.04, mid), (0.1 + 2 * (width + gap) - 0.04, mid)], dashed=True)
    top_bottom = top + height

    # Main column: one line image per step, its description on the right.
    img_w, row_gap, text_x = 10.0, 0.62, 10.55
    img_h = img_w * crop.shape[0] / crop.shape[1]
    centre = 0.1 + img_w / 2
    rows = [
        ("Task 3", "(d) Sub-image of the line", [f"x {x0}–{x1}, y {y0}–{y1} of (b): {x1 - x0} × {y1 - y0} px"], crop),
        ("Task 4", "(e) Adaptive threshold", ["Gaussian σ = 2.2; pixel > 31 × 31 local mean + 11",
                                              f"{components(stages['thresholded'])} components: characters and texture"],
         stages["thresholded"]),
        ("Task 4", "(f) Morphology and component filter", ["closing 5 × 3, opening 2 × 2, blobs < 45 px removed;",
                                                           "keep height ≥ 0.4 H and area ≥ 0.2 A_max",
                                                           f"→ {components(cleaned)} components: the texture is gone"],
         cleaned),
        ("Task 5", "(g) Character outlines", ["B XOR erode(B), 3 × 3 element:", f"{components(outline)} one-pixel closed curves"],
         outline),
        ("Task 6", "(h) Labelling and segmentation", ["8-connected components, left to right;",
                                                      "merge if overlap > 50 %, split if > 1.6 × median width"],
         None),
    ]
    y = top_bottom + 0.6
    c.arrow([(0.1 + width + gap + width / 2, top_bottom + 0.03), (0.1 + width + gap + width / 2, top_bottom + 0.3),
             (centre, top_bottom + 0.3), (centre, y - 0.03)])
    for k, (task, title, details, image) in enumerate(rows):
        if image is None:  # Task 6: colour label map with the numbered boxes
            c.image(colour_labels(labels, count), 0.1, y, img_w, img_h)
            scale = img_w / crop.shape[1]
            for idx, (bx0, by0, bx1, by1) in enumerate(boxes, start=1):
                c.ax.add_patch(Rectangle((0.1 + bx0 * scale, y + by0 * scale), (bx1 - bx0) * scale, (by1 - by0) * scale,
                                         fill=False, edgecolor="#A3E635", lw=0.5, zorder=4))
                c.text(0.1 + bx0 * scale + 0.06, y + by0 * scale + 0.14, str(idx), 5.2, "bold", "#FDE047")
        else:
            c.image(image, 0.1, y, img_w, img_h)
        c.ax.plot([text_x - 0.15] * 2, [y + 0.02, y + img_h - 0.02], color=TASK[task], lw=1.6, solid_capstyle="butt")
        c.lines(text_x, y + 0.14, [(task.upper(), 6.2, "bold", TASK[task]), (title, 7.4, "bold", INK)]
                + [(d, 6.4, "normal", MUTED) for d in details], step=0.29)
        y += img_h
        c.arrow([(centre, y + 0.03), (centre, y + row_gap - 0.03)])
        y += row_gap

    # Output: the ten normalised characters.
    gap_c = 0.12
    size = (img_w - 9 * gap_c) / 10
    for k, character in enumerate(characters):
        c.image(normalize_character(character), 0.1 + k * (size + gap_c), y, size, size)
    c.ax.plot([text_x - 0.15] * 2, [y + 0.02, y + size - 0.02], color=TASK["Output"], lw=1.6, solid_capstyle="butt")
    c.lines(text_x, y + 0.12, [("OUTPUT → TASK 7", 6.2, "bold", TASK["Output"]), ("(i) Ten character crops", 7.4, "bold", INK),
                               ("normalised to 128 × 128, dark on white", 6.4, "normal", MUTED)], step=0.29)

    # Legend.
    y_leg = c.height - 0.35
    c.arrow([(0.15, y_leg), (0.85, y_leg)])
    c.text(0.95, y_leg, "main path", 6.4, color=MUTED)
    c.arrow([(2.4, y_leg), (3.1, y_leg)], dashed=True)
    c.text(3.2, y_leg, "comparison only", 6.4, color=MUTED)
    c.save(output, "flow_tasks_1_to_6")


# --------------------------------------------------------------------------
# Fig. 2: Task 7

def task7_pipeline(output, data_root):
    from preprocess import affine_np, degrade

    samples = discover_dataset(data_root)
    by_class = {label: [p for p, l in samples if l == label] for label in LABELS}
    rng = np.random.default_rng(3)
    example = load_gray(by_class["A"][40])
    affine, degraded = affine_np(example, rng), degrade(example, rng)
    val = load_gray(by_class["8"][120])
    test = load_gray(by_class["H"][300])
    targets = [load_gray(p) for p in sorted((ROOT / "outputs" / "tasks_1_to_6" / "normalized_characters").glob("char_*.png"))]

    c = Canvas(16.0, 14.75)

    # Dataset and split.
    c.panel(2.8, 0.1, 10.4, 2.3, "white")
    c.text(8.0, 0.4, "dataset_2026", 7.6, "bold", ha="center")
    c.text(8.0, 0.72, "7 classes × 1016 clean printed glyphs, 128 × 128 px", 6.4, color=MUTED, ha="center")
    size, gap = 0.95, 0.32
    x = 8.0 - (7 * size + 6 * gap) / 2
    for k, label in enumerate(LABELS):
        c.image(load_gray(by_class[label][37]), x + k * (size + gap), 0.95, size, size)
        c.text(x + k * (size + gap) + size / 2, 2.1, label, 6.6, "bold", MUTED, ha="center")
    c.arrow([(8.0, 2.4), (8.0, 2.68)])
    c.box(5.9, 2.7, 4.2, 0.7, edge="#64748B")
    c.text(8.0, 2.92, "Stratified 75 / 25 split", 7.2, "bold", ha="center")
    c.text(8.0, 3.2, "per class, seed 5411", 6.3, color=MUTED, ha="center")
    c.arrow([(5.9, 3.05), (3.55, 3.05), (3.55, 3.78)])
    c.arrow([(10.1, 3.05), (13.55, 3.05), (13.55, 3.78)])

    # Training data with the offline augmentation.
    panel_top, panel_h = 3.8, 3.75
    c.panel(0.1, panel_top, 6.9, panel_h, "blue", "Training set · 5334 images (75 %)")
    c.text(0.28, panel_top + 0.62, "Offline augmentation: every image gives three", 6.4, color=MUTED)
    size, gap = 1.55, 0.55
    x = 0.1 + (6.9 - (3 * size + 2 * gap)) / 2
    for k, (image, caption) in enumerate(((example, "original"), (affine, "+ random affine"), (degraded, "+ synthetic\ndegradation"))):
        c.image(image, x + k * (size + gap), panel_top + 0.9, size, size)
        c.text(x + k * (size + gap) + size / 2, panel_top + 2.62, caption, 6.3, color=MUTED, ha="center", va="top",
               linespacing=1.1)
    c.text(3.55, panel_top + panel_h - 0.3, "→ 16 002 training images", 6.8, "bold", ha="center")

    # Model selection.
    c.panel(7.25, panel_top, 3.75, panel_h, "amber", "Model selection")
    c.lines(7.43, panel_top + 0.62, [("20 % of the training set", 6.4, "normal", MUTED),
                                     ("held out (1064 images)", 6.4, "normal", MUTED)], step=0.28)
    size, gap = 1.3, 0.4
    x = 7.25 + (3.75 - (2 * size + gap)) / 2
    for k, (image, caption) in enumerate(((val, "clean"), (degrade(val, np.random.default_rng(100)), "degraded"))):
        c.image(image, x + k * (size + gap), panel_top + 1.25, size, size)
        c.text(x + k * (size + gap) + size / 2, panel_top + 2.72, caption, 6.3, color=MUTED, ha="center")
    c.lines(9.125, panel_top + 3.07, [("SVM C, γ: best degraded-", 6.3, "bold", INK),
                                      ("validation accuracy", 6.3, "bold", INK)], ha="center", step=0.27)

    # Test data.
    c.panel(11.25, panel_top, 4.65, panel_h, "slate", "Test set · 1778 images (25 %)")
    size, gap = 1.15, 0.4
    x = 11.25 + (4.65 - (2 * size + gap)) / 2
    for k, (image, caption) in enumerate(((test, "clean"), (degrade(test, np.random.default_rng(200)), "degraded"))):
        c.image(image, x + k * (size + gap), panel_top + 0.55, size, size)
        c.text(x + k * (size + gap) + size / 2, panel_top + 1.88, caption, 6.3, color=MUTED, ha="center")
    c.text(13.575, panel_top + 2.35, "Target line from Tasks 1–6 (testing only)", 6.3, color=MUTED, ha="center")
    size, gap = 0.4, 0.05
    x = 13.575 - (10 * size + 9 * gap) / 2
    for k, image in enumerate(targets):
        c.image(image, x + k * (size + gap), panel_top + 2.6, size, size, lw=0.4)
    c.text(13.575, panel_top + 3.37, "HD44780A00", 6.6, "bold", ha="center", family=MONO)

    # Input representations.
    rep_top, size = 8.1, 1.4
    image32 = resize_gray(example, 32)
    c.image(image32, 2.0 - size / 2, rep_top, size, size, smooth=False)
    c.text(2.0, rep_top + size + 0.22, "32 × 32 grey image", 6.6, "bold", ha="center")
    hog_x = 10.0 - size / 2
    hog_picture(c, image32, hog_x, rep_top, size)
    c.text(10.0, rep_top + size + 0.22, "HOG descriptor, 144-D", 6.6, "bold", ha="center")
    c.arrow([(2.0, panel_top + panel_h), (2.0, rep_top - 0.03)])
    c.arrow([(2.0 + size / 2 + 0.05, rep_top + size / 2), (hog_x - 0.05, rep_top + size / 2)])
    # The label sits left of the dashed model-selection line that crosses this arrow.
    c.text(4.9, rep_top + size / 2 - 0.2, "4 × 4 cells × 9 orientation bins", 6.3, color=MUTED, ha="center")

    # Classifiers.
    cls_top, cls_w, cls_h, cls_gap = 10.95, 3.5, 1.2, 0.4
    centres = [0.15 + cls_w / 2 + k * (cls_w + cls_gap) for k in range(4)]
    models = [("CNN · Subtask 7-1", "3 conv blocks, AdamW", "20 epochs, online affine"),
              ("SVM · Subtask 7-2", "RBF kernel, one-vs-rest", "own SMO solver"),
              ("MLP · Subtask 7-2", "144–128–7, NumPy", "hand-derived backprop"),
              ("SOM · Subtask 7-2", "20 × 20 map", "majority-vote labels")]
    for centre, (title, *details) in zip(centres, models):
        c.box(centre - cls_w / 2, cls_top, cls_w, cls_h, "#F5F3FF", "#A78BFA")
        c.lines(centre, cls_top + 0.3, [(title, 7.0, "bold", INK)] + [(d, 6.3, "normal", MUTED) for d in details],
                ha="center", step=0.3)
    label_bottom = rep_top + size + 0.4
    c.arrow([(centres[0], label_bottom), (centres[0], cls_top - 0.03)])
    bus = cls_top - 0.38
    c.ax.plot([10.0, 10.0], [label_bottom, bus], color=EDGE, lw=0.8)
    c.ax.plot([centres[1], centres[3]], [bus, bus], color=EDGE, lw=0.8)
    for centre in centres[1:]:
        c.arrow([(centre, bus), (centre, cls_top - 0.03)])
    # Inside both the model-selection panel and the SVM box.
    sel_x = (7.25 + centres[1] + cls_w / 2) / 2
    c.arrow([(sel_x, panel_top + panel_h), (sel_x, cls_top - 0.03)], dashed=True, color="#B45309")
    c.text(sel_x + 0.1, cls_top - 0.65, "C, γ", 6.4, "bold", "#B45309")

    # Evaluation.
    ev_top = cls_top + cls_h + 0.55
    c.box(0.6, ev_top, 14.4, 1.45, "#F0FDF4", "#16A34A", lw=0.9)
    c.lines(7.8, ev_top + 0.33, [("Evaluation · Subtask 7-3", 7.4, "bold", INK),
                                ("clean test set · degraded test set · target line HD44780A00", 6.4, "normal", MUTED),
                                ("accuracy, macro-F1, per-class P / R / F1, confusion matrices, time and model size",
                                 6.4, "normal", MUTED)], ha="center", step=0.36)
    for centre in centres:
        c.arrow([(centre, cls_top + cls_h), (centre, ev_top - 0.03)])
    c.arrow([(15.62, panel_top + panel_h), (15.62, ev_top + 0.72), (15.03, ev_top + 0.72)])
    c.save(output, "flow_task7_pipeline")


# --------------------------------------------------------------------------
# Fig. 20: recognition of one character

def recognition(output, index=1):
    pred = json.loads((ROOT / "outputs" / "prediction" / "predictions.json").read_text(encoding="utf-8"))
    char_dir = ROOT / "outputs" / "tasks_1_to_6"
    crop = load_gray(sorted((char_dir / "characters").glob("char_*.png"))[index])
    normalised = load_gray(sorted((char_dir / "normalized_characters").glob("char_*.png"))[index])
    image32 = resize_gray(normalised, 32)
    truth_line = "HD44780A00"
    truth = truth_line[index]

    c = Canvas(16.0, 3.86)
    titled = lambda x, title, detail: c.lines(x, 0.22, [(title, 6.8, "bold", INK), (detail, 6.2, "normal", MUTED)],
                                              ha="center", step=0.28)
    middle = 2.3
    w, h = c.image(crop, 0.15, middle - 1.3, height=2.6)
    titled(0.15 + w / 2, "Task 6 crop", "")
    c.arrow([(0.2 + w, middle), (0.62 + w, middle)])
    x = 0.7 + w
    c.image(normalised, x, middle - 1.05, 2.1, 2.1)
    titled(x + 1.05, "normalize_character", "dark on white, 128²")
    c.arrow([(x + 2.15, middle), (x + 2.55, middle)])
    x += 2.6
    c.image(image32, x, middle - 0.75, 1.5, 1.5, smooth=False)
    titled(x + 0.75, "Resize", "32 × 32")
    split_x = x + 1.5

    box_x, box_w, box_h = 9.55, 1.75, 0.58
    rows = {"cnn": 1.1, "svm": 1.82, "mlp": 2.52, "som": 3.22}
    names = {"cnn": "CNN", "svm": "SVM", "mlp": "MLP", "som": "SOM"}
    hog_x, hog_size = 7.75, 1.3
    hog_picture(c, image32, hog_x, 2.0, hog_size)
    c.text(hog_x + hog_size / 2, 1.78, "HOG, 144-D", 6.4, "bold", ha="center")
    c.arrow([(split_x + 0.05, middle - 0.35), (split_x + 0.3, middle - 0.35), (split_x + 0.3, rows["cnn"]),
             (box_x - 0.03, rows["cnn"])])
    c.arrow([(split_x + 0.05, 2.65), (hog_x - 0.04, 2.65)])
    for key in ("svm", "mlp", "som"):
        c.arrow([(hog_x + hog_size + 0.04, 2.65), (box_x - 0.03, rows[key])])
    for key, y in rows.items():
        c.box(box_x, y - box_h / 2, box_w, box_h, "#F5F3FF", "#A78BFA")
        c.text(box_x + box_w / 2, y, names[key], 7.0, "bold", ha="center")

    # Results: the label of this character and the whole line.
    col1, col1_w, col2, col2_w = 11.75, 1.85, 13.75, 2.15
    c.text(col1 + col1_w / 2, 0.55, f"this {truth}", 6.4, "bold", MUTED, ha="center")
    c.text(col2 + col2_w / 2, 0.55, "whole line", 6.4, "bold", MUTED, ha="center")
    score_name = {"cnn": "P", "svm": "f", "mlp": "P"}
    for key, y in rows.items():
        prefix = "cnn" if key == "cnn" else f"hog_{key}"
        line = pred[f"{prefix}_text"]
        label = line[index]
        scores = pred.get(f"{prefix}_scores")
        detail = f"  {score_name[key]} = {scores[index]:.2f}".replace("-", "−") if scores else ""
        fill, ink = STATE["ok" if label == truth else "bad"]
        c.arrow([(box_x + box_w + 0.04, y), (col1 - 0.06, y)])
        c.box(col1, y - box_h / 2, col1_w, box_h, fill, "none", radius=0.06)
        c.text(col1 + col1_w / 2, y, label + detail, 6.8, "bold", ink, ha="center")
        c.box(col2, y - box_h / 2, col2_w, box_h, "#F3F4F6", "none", radius=0.06)
        char_w = col2_w / (len(line) + 1.2)
        for k, char in enumerate(line):
            wrong = char != truth_line[k]
            c.text(col2 + (k + 1.1) * char_w, y, char, 7.0, "bold", STATE["bad"][1] if wrong else INK,
                   ha="center", family=MONO)
    c.save(output, "flow_recognition")



# --------------------------------------------------------------------------
# Fig. 18: SMO solver

def _violation(kernel, y, alpha, c):
    """Largest violation m - M of the optimality conditions (the stopping test of the solver)."""
    grad = y * (kernel @ (alpha * y)) - 1.0
    score = -y * grad
    pos = y > 0
    up = (pos & (alpha < c)) | (~pos & (alpha > 0))
    low = (~pos & (alpha < c)) | (pos & (alpha > 0))
    return float(score[up].max() - score[low].min())


def smo(output):
    from models import rbf_kernel, smo_binary
    matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                                "mathtext.bf": "Arial:bold"})
    c = Canvas(16.0, 13.56)

    # Flow chart: main loop on the left, the end of each binary problem on the right.
    # argmax/min are written as words with ordinary subscripts so they keep the line height.
    mx, mw, rx, rw = 4.3, 7.2, 11.9, 4.6
    two, three = 0.78, 1.05
    c.node(mx, 0.1, mw, two, r"For each class $k$ in {0, 4, 7, 8, A, D, H}", ["one-vs-rest (lecture slide 287)"], "io")
    c.node(mx, 1.15, mw, three, "Binary problem", [r"$y_i = +1$ if sample $i$ is class $k$, else $-1$",
                                                   r"$K_{ij} = \exp(-\gamma\,\|x_i - x_j\|^2)$, computed once for all classes"])
    c.node(mx, 2.48, mw, two, "Initialise", [r"$\alpha = 0$,   gradient $G = Q\alpha - 1 = -1$,   $Q_{ij} = y_i\,y_j\,K_{ij}$"])
    c.node(mx, 3.54, mw, three, r"Most violating multiplier $i$",
           [r"$i = \mathrm{argmax}_{t \in I_{up}}\,(-y_t G_t)$,  value $m$", r"$M = \mathrm{min}_{t \in I_{low}}\,(-y_t G_t)$"])
    c.diamond(mx, 5.28, 2.9, 0.85, r"$m - M < 10^{-3}$ ?")
    c.node(mx, 6.0, mw, three, r"Second-order choice of $j$",
           [r"$j = \mathrm{argmin}_t\,(-b_{it}^2 / a_{it})$,   $b_{it} = m + y_t G_t > 0$", r"$a_{it} = K_{ii} + K_{tt} - 2K_{it}$"])
    c.node(mx, 7.33, mw, two, "Analytic step", [r"$t = b_{ij} / a_{ij}$, clipped so that $0 \leq \alpha_i, \alpha_j \leq C$"])
    c.node(mx, 8.39, mw, three, "Update", [r"$\alpha_i \leftarrow \alpha_i + y_i t$,   $\alpha_j \leftarrow \alpha_j - y_j t$   (keeps $\Sigma_t\,y_t\alpha_t = 0$)",
                                           r"$G \leftarrow G + y\,t\,(K_{:i} - K_{:j})$"])
    for top, bottom in ((0.88, 1.15), (2.2, 2.48), (3.26, 3.54), (4.59, 4.855), (5.705, 6.0), (7.05, 7.33), (8.11, 8.39)):
        c.arrow([(mx, top), (mx, bottom - 0.02)])
    c.text(mx + 0.12, 5.86, "no", 6.4, color=MUTED)
    c.arrow([(mx - mw / 2, 8.915), (0.3, 8.915), (0.3, 4.065), (mx - mw / 2 - 0.02, 4.065)], dashed=True)
    c.text(0.12, 6.5, "next iteration", 6.4, color=MUTED, rotation=90, ha="center")

    c.arrow([(mx + 1.45, 5.28), (rx - rw / 2 - 0.02, 5.28)])
    c.text((mx + 1.45 + rx - rw / 2) / 2, 5.1, "yes: converged", 6.4, color=MUTED, ha="center")
    c.node(rx, 4.78, rw, 1.0, r"Bias $b_k$", [r"mean of $-y_t G_t$ over the free", r"support vectors, $0 < \alpha_t < C$"], "key",
           step=0.31)
    c.arrow([(rx, 5.78), (rx, 6.105)])
    c.diamond(rx, 6.55, 2.7, 0.85, "more classes?")
    c.arrow([(rx + 1.35, 6.55), (15.4, 6.55), (15.4, 0.49), (mx + mw / 2 + 0.02, 0.49)], dashed=True)
    c.text(15.55, 3.5, "yes: next class", 6.4, color=MUTED, rotation=90, ha="center")
    c.arrow([(rx, 6.975), (rx, 7.38)])
    c.text(rx + 0.12, 7.18, "no", 6.4, color=MUTED)
    c.node(rx, 7.4, rw, three, "Predict", [r"$\hat{y} = \mathrm{argmax}_k\,f_k(x)$",
                                           r"$f_k(x) = \Sigma_t\,\alpha^{k}_{t}\,y^{k}_{t}\,K(x_t, x) + b_k$"], "out")

    # Toy example: the same solver on two interleaved classes in 2-D.
    rng = np.random.default_rng(4)
    n, gamma, cost = 40, 2.0, 1.0
    t = rng.uniform(0, np.pi, n)
    first = np.c_[np.cos(t), np.sin(t)] + rng.normal(0, 0.16, (n, 2))
    t = rng.uniform(0, np.pi, n)
    second = np.c_[1 - np.cos(t), 0.45 - np.sin(t)] + rng.normal(0, 0.16, (n, 2))
    x, y = np.r_[first, second], np.r_[np.ones(n), -np.ones(n)]
    kernel = rbf_kernel(x, x, gamma)
    _, _, converged = smo_binary(kernel, y, cost)
    lo, hi = x.min(axis=0) - 0.35, x.max(axis=0) + 0.35
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 220))
    k_grid = rbf_kernel(x, np.c_[gx.ravel(), gy.ravel()], gamma)

    header = 9.82
    c.text(0.6, header, "Example: our solver on a two-class toy problem in 2-D", 7.0, "bold")
    c.text(7.15, header, f"(RBF kernel, γ = {gamma:g}, C = {cost:g})", 6.5, color=MUTED)
    blue, orange = "#2563EB", "#EA580C"
    legend_x = 10.6
    for dx, (face, edge, text) in zip((0, 1.45, 2.95), ((blue, "white", "class +1"), (orange, "white", "class −1"),
                                                         ("none", INK, "support vector"))):
        c.ax.scatter([legend_x + dx], [header], s=14, facecolor=face, edgecolor=edge, lw=0.7, zorder=5)
        c.text(legend_x + dx + 0.15, header, text, 6.4, color=MUTED)
    width, gap, top, height = 4.6, 0.55, 10.62, 2.5
    for k, iterations in enumerate((2, 5, converged)):
        alpha, bias, _ = smo_binary(kernel, y, cost, max_iter=iterations)
        support = alpha > 1e-8
        left = 0.6 + k * (width + gap)
        title = f"({chr(97 + k)}) " + ("converged after" if iterations == converged else "after") + f" {iterations} iterations"
        c.text(left, top - 0.45, title, 6.9, "bold")
        c.text(left, top - 0.17, f"m − M = {_violation(kernel, y, alpha, cost):.3f},  {support.sum()} support vectors", 6.3,
               color=MUTED)
        ax = c.inset(left, top, width, height)
        f = ((alpha * y) @ k_grid + bias).reshape(gx.shape)
        ax.contourf(gx, gy, f, levels=[-1e9, 0, 1e9], colors=["#FFEDD5", "#DBEAFE"], alpha=0.8)
        ax.contour(gx, gy, f, levels=[-1, 0, 1], colors=[INK], linewidths=[0.6, 1.0, 0.6], linestyles=["--", "-", "--"])
        ax.scatter(*first.T, s=9, color=blue, edgecolor="white", lw=0.3, zorder=3)
        ax.scatter(*second.T, s=9, color=orange, edgecolor="white", lw=0.3, zorder=3)
        ax.scatter(*x[support].T, s=34, facecolor="none", edgecolor=INK, lw=0.6, zorder=4)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
    # Line styles of the contours, below the panels (the panels are separate axes drawn on top of the canvas).
    note_y = top + height + 0.3
    c.ax.plot([0.6, 1.2], [note_y, note_y], color=INK, lw=1.0)
    c.text(1.3, note_y, "f = 0: decision boundary", 6.4, color=MUTED)
    c.ax.plot([4.0, 4.6], [note_y, note_y], color=INK, lw=0.6, linestyle="--")
    c.text(4.7, note_y, "f = ±1: margin", 6.4, color=MUTED)
    c.text(0.6 + 3 * width + 2 * gap, note_y, "support vectors: training points with α > 0", 6.4, color=MUTED, ha="right")
    c.save(output, "svm_smo_flow")
