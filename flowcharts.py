"""Draw the report's flow charts and method diagrams.

The pipeline charts of Tasks 1-6, Task 7 and the target recognition show an
example image at every step, and the SMO flow chart comes with a small 2-D
example of the solver; pipeline_figures.py draws these four.  The CNN
architecture uses the TikZ blocks of PlotNeuralNet (needs pdflatex and
PyMuPDF; without pdflatex a matplotlib version is drawn), and the degradation
figure is drawn with matplotlib.  Everything is sized for an A4
text width (about 6.5 in) and saved as PNG (300 dpi) and PDF (vector).
"""

import argparse
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

import pipeline_figures
from image_pipeline import DEFAULT_ROI, percentile_stretch
from project_utils import LABELS, discover_dataset, ensure_dir, load_gray

for tool, folder in (("pdflatex", os.path.expandvars(r"%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64")),):
    if shutil.which(tool) is None and Path(folder, f"{tool}.exe").exists():
        os.environ["PATH"] += os.pathsep + folder

PLOTNEURALNET = Path(__file__).resolve().parent / "third_party" / "PlotNeuralNet"

FONT = "Arial"
INK, MUTED, EDGE = "#1F2937", "#4B5563", "#475569"
# --------------------------------------------------------------------------
# Matplotlib figures

def _cuboid(ax, x, yc, width, height, depth, face):
    """PlotNeuralNet-style block: height = spatial size, oblique depth = spatial
    size, width = channels.  Returns the x of its right-most point."""
    dx, dy = 0.55 * depth, 0.45 * depth
    y = yc - (height + dy) / 2
    shade = lambda f: tuple(min(1, v * f) for v in matplotlib.colors.to_rgb(face))
    style = dict(edgecolor="#334155", linewidth=0.6, joinstyle="round")
    ax.add_patch(Polygon([(x, y + height), (x + dx, y + height + dy), (x + width + dx, y + height + dy), (x + width, y + height)],
                         closed=True, facecolor=shade(1.1), **style))
    ax.add_patch(Polygon([(x + width, y), (x + width + dx, y + dy), (x + width + dx, y + height + dy), (x + width, y + height)],
                         closed=True, facecolor=shade(0.8), **style))
    ax.add_patch(Rectangle((x, y), width, height, facecolor=face, **style))
    return x + width + dx


CNN_TEX = r"""\documentclass[border=6pt, tikz]{standalone}
\usepackage[scaled]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{graphicx}
\input{init}
\usetikzlibrary{positioning,3d,calc}
\definecolor{conv}{HTML}{BFDBFE}\definecolor{relu}{HTML}{3B82F6}
\definecolor{pool}{HTML}{F87171}\definecolor{fc}{HTML}{FBBF24}\definecolor{soft}{HTML}{34D399}
\def\edgecolor{rgb:blue,4;red,1;green,4;black,3}
\begin{document}
\begin{tikzpicture}[font=\footnotesize]
\tikzstyle{connection}=[ultra thick,every node/.style={sloped,allow upside down},draw=\edgecolor,opacity=0.7]
\node[canvas is zy plane at x=0, inner sep=0, draw=black!35] (img) at (0,0,0) {\includegraphics[width=2.6cm,height=2.6cm]{glyph.png}};
\node[anchor=south, align=center] at ([yshift=4pt]img.north) {\textbf{Input}\\1\,$\times$\,32\,$\times$\,32};
% The channel counts are written in the captions: as edge labels they collide with the
% spatial sizes on the narrow blocks.  The slanted numbers are the spatial sizes.
\pic[shift={(1.6,0,0)}] at (0,0,0) {RightBandedBox={name=c1, xlabel={{,}}, zlabel=32,
  fill=conv, bandfill=relu, opacity=0.55, bandopacity=0.7, height=13, width=2.2, depth=13}};
\pic[shift={(0,0,0)}] at (c1-east) {Box={name=p1, fill=pool, opacity=0.55, height=7.5, width=2.2, depth=7.5, zlabel=16}};
\pic[shift={(1.5,0,0)}] at (p1-east) {RightBandedBox={name=c2, xlabel={{,}}, zlabel=16,
  fill=conv, bandfill=relu, opacity=0.55, bandopacity=0.7, height=7.5, width=3.2, depth=7.5}};
\pic[shift={(0,0,0)}] at (c2-east) {Box={name=p2, fill=pool, opacity=0.55, height=4.5, width=3.2, depth=4.5, zlabel=8}};
\pic[shift={(1.5,0,0)}] at (p2-east) {RightBandedBox={name=c3, xlabel={{,}}, zlabel=8,
  fill=conv, bandfill=relu, opacity=0.55, bandopacity=0.7, height=4.5, width=4.6, depth=4.5}};
\pic[shift={(0,0,0)}] at (c3-east) {Box={name=p3, fill=pool, opacity=0.55, height=2.8, width=4.6, depth=2.8, zlabel=4}};
\pic[shift={(2.2,0,0)}] at (p3-east) {Box={name=f1, xlabel={{,}},
  fill=fc, opacity=0.75, height=1.3, width=1.3, depth=15}};
\pic[shift={(1.5,0,0)}] at (f1-east) {Box={name=f2, xlabel={{,}},
  fill=soft, opacity=0.8, height=1.3, width=1.3, depth=5}};
% All captions on one baseline below the tallest block.
\coordinate (base) at ([yshift=-20pt]c1-nearsouthwest);
\foreach \capwest/\capeast/\captitle/\capdetail in {c1-west/p1-east/Conv 1/24 channels, c2-west/p2-east/Conv 2/48 channels,
    c3-west/p3-east/Conv 3/96 channels, f1-west/f1-east/FC/128 units, f2-west/f2-east/Softmax/7 classes}
  \path let \p1 = ($(\capwest)!0.5!(\capeast)$), \p2 = (base) in
    node[anchor=north, align=center, inner sep=0pt] at (\x1, \y2) {\textbf{\captitle}\\\capdetail};
\draw[connection] (0.15,0,0) -- node{\midarrow} (c1-west);
\draw[connection] (p1-east) -- node{\midarrow} (c2-west);
\draw[connection] (p2-east) -- node{\midarrow} (c3-west);
\draw[connection] (p3-east) -- node[above=4pt, sloped=false, font=\scriptsize]{flatten 1536} node{\midarrow} (f1-west);
\draw[connection] (f1-east) -- node{\midarrow} (f2-west);
\path (current bounding box.south) ++(0,-0.25) node[anchor=north, align=center, text width=17cm] {
  \tikz\fill[conv, draw=black!40] (0,0) rectangle (0.32,0.22); Conv 3$\times$3 + BatchNorm \quad
  \tikz\fill[relu, draw=black!40] (0,0) rectangle (0.32,0.22); ReLU \quad
  \tikz\fill[pool, draw=black!40] (0,0) rectangle (0.32,0.22); MaxPool 2$\times$2 / AvgPool to 4$\times$4 \quad
  \tikz\fill[fc, draw=black!40] (0,0) rectangle (0.32,0.22); Linear + ReLU, Dropout 0.25 \quad
  \tikz\fill[soft, draw=black!40] (0,0) rectangle (0.32,0.22); Linear + Softmax\\[3pt]
  \color{black!65}PARAMS trainable parameters $\cdot$ cross-entropy loss $\cdot$ AdamW (weight decay $10^{-4}$) $\cdot$ cosine learning-rate schedule};
\end{tikzpicture}
\end{document}
"""


def cnn_architecture_tikz(output, data_root):
    """CNN diagram with PlotNeuralNet's TikZ blocks (MIT licence, third_party/)."""
    import fitz  # PyMuPDF, PDF -> PNG
    import subprocess

    import torch  # noqa: F401  (parameter count needs the model)
    from PIL import Image as PILImage

    from models import CharacterCNN

    params = sum(p.numel() for p in CharacterCNN(len(LABELS)).parameters())
    build = ensure_dir(output / "_tex")
    for item in PLOTNEURALNET.glob("*"):
        if item.suffix in (".sty", ".tex"):
            shutil.copy(item, build / item.name)
    sample = [s for s in discover_dataset(data_root) if s[1] == "D"][3][0]
    PILImage.open(sample).convert("L").save(build / "glyph.png")
    (build / "cnn.tex").write_text(CNN_TEX.replace("PARAMS", f"{params:,}"), encoding="utf-8")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "cnn.tex"], cwd=build, check=True,
                   stdout=subprocess.DEVNULL)
    shutil.copy(build / "cnn.pdf", output / "cnn_architecture.pdf")
    page = fitz.open(build / "cnn.pdf")[0]
    page.get_pixmap(dpi=300).save(str(output / "cnn_architecture.png"))
    print(f"Wrote {output / 'cnn_architecture'}.png/.pdf (PlotNeuralNet)")


def cnn_architecture(output):
    import torch  # noqa: F401  (parameter count needs the model)

    from models import CharacterCNN

    params = sum(p.numel() for p in CharacterCNN(len(LABELS)).parameters())
    plt.rcParams.update({"font.family": FONT})
    fig = plt.figure(figsize=(6.6, 2.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 6.6)
    ax.set_ylim(-0.2, 2.55)
    ax.axis("off")
    yc, shape_y, op_y, gap = 1.25, 2.1, 0.5, 0.42
    # name shown above, operation below, (height, oblique depth, width), colour
    blocks = [
        ("1×32×32", "Input", (1.1, 1.1, 0.05), "#DBEAFE"),
        ("24×16×16", "Conv 3×3, BN, ReLU\nMaxPool 2×2", (0.72, 0.72, 0.18), "#BFDBFE"),
        ("48×8×8", "Conv 3×3, BN, ReLU\nMaxPool 2×2", (0.48, 0.48, 0.28), "#93C5FD"),
        ("96×4×4", "Conv 3×3, BN, ReLU\nAvgPool to 4×4", (0.34, 0.34, 0.4), "#60A5FA"),
        ("1536", "Flatten\nDropout 0.25", (1.3, 0.08, 0.07), "#FDE68A"),
        ("128", "Linear, ReLU\nDropout 0.25", (0.75, 0.08, 0.07), "#FBBF24"),
        ("7", "Linear\nSoftmax", (0.32, 0.08, 0.07), "#86EFAC"),
    ]
    total = sum(w + 0.55 * d for _, _, (h, d, w), _ in blocks) + gap * (len(blocks) - 1)
    x = (6.6 - total) / 2
    centres = []
    for k, (shape, op, (height, depth, width), colour) in enumerate(blocks):
        right = _cuboid(ax, x, yc, width, height, depth, colour)
        centres.append((x + right) / 2)
        ax.text(centres[-1], shape_y, shape, ha="center", va="center", fontsize=7, color=INK)
        ax.text(centres[-1], op_y, op, ha="center", va="top", fontsize=6.4, color=MUTED, linespacing=1.3)
        if k < len(blocks) - 1:
            ax.add_patch(FancyArrowPatch((right + 0.05, yc), (right + gap - 0.05, yc), arrowstyle="-|>", mutation_scale=7,
                                         color=EDGE, linewidth=0.9))
        x = right + gap
    split = (centres[3] + centres[4]) / 2
    for x0, x1, title in ((centres[0] - 0.3, split - 0.1, "Feature extractor"), (split + 0.1, centres[-1] + 0.3, "Classifier")):
        ax.plot([x0, x1], [2.33, 2.33], color="#CBD5E1", linewidth=0.8)
        ax.text((x0 + x1) / 2, 2.43, title, ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
    ax.text(3.3, -0.12, f"{params:,} trainable parameters · cross-entropy loss · AdamW (weight decay 1e-4) · cosine learning-rate schedule",
            ha="center", va="center", fontsize=6.4, color=MUTED)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"cnn_architecture.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote {output / 'cnn_architecture'}.png/.pdf")


def _letterbox(image, shape=(150, 120)):
    """Centre an image on a fixed canvas filled with its border colour."""
    scale = min(shape[0] / image.shape[0], shape[1] / image.shape[1])
    from PIL import Image as PILImage
    resized = np.asarray(PILImage.fromarray(image).resize((max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale)))))
    fill = int(np.median(np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])))
    canvas = np.full(shape, fill, dtype=np.uint8)
    oy, ox = (shape[0] - resized.shape[0]) // 2, (shape[1] - resized.shape[1]) // 2
    canvas[oy : oy + resized.shape[0], ox : ox + resized.shape[1]] = resized
    return canvas


def degradation_figure(output, data_root, image_path):
    from preprocess import degrade

    samples = [s for s in discover_dataset(data_root) if s[1] == "D"]
    clean = load_gray(samples[3][0])
    result, stages = degrade(clean, np.random.default_rng(7), return_stages=True)
    gray = load_gray(image_path)
    x0, y0, x1, y1 = DEFAULT_ROI
    real = percentile_stretch(gray)[y0:y1, x0:x1][1:156, 119:212]  # target "D", reference only

    panels = [
        (clean, "a", "Clean glyph", "dataset, 128²"),
        (stages["scaled"], "b", "Rescale", "height 110–135 px"),
        (stages["rendered"], "c", "Bright stroke", "57 + c·blur(ink)"),
        (stages["noisy"], "d", "Texture noise", "std 20–40, σ 1.5–3"),
        (result, "e", "Normalise", "same as target"),
        (real, "f", "Real target 'D'", "reference only"),
    ]
    plt.rcParams.update({"font.family": FONT})
    fig = plt.figure(figsize=(6.6, 1.85))
    width, gap, left = 0.128, 0.04, 0.012
    for k, (image, letter, title, detail) in enumerate(panels):
        x = left + k * (width + gap) + (0.02 if k == 5 else 0)
        ax = fig.add_axes([x, 0.06, width, 0.66])
        ax.imshow(_letterbox(image), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#CBD5E1" if k < 5 else "#E11D48")
            spine.set_linewidth(0.8)
        fig.text(x + width / 2, 0.9, f"({letter}) {title}", ha="center", va="center", fontsize=7, fontweight="bold", color=INK)
        fig.text(x + width / 2, 0.79, detail, ha="center", va="center", fontsize=6.4, color=MUTED)
        if k < 4:
            fig.patches.append(FancyArrowPatch((x + width + 0.006, 0.39), (x + width + gap - 0.006, 0.39), transform=fig.transFigure,
                                               arrowstyle="-|>", mutation_scale=7, color=EDGE, linewidth=0.9))
    sep = left + 5 * (width + gap) - gap / 2 + 0.01
    fig.add_artist(matplotlib.lines.Line2D([sep, sep], [0.06, 0.95], transform=fig.transFigure, color="#CBD5E1", linewidth=0.8, linestyle="--"))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"degradation_steps.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Wrote {output / 'degradation_steps'}.png/.pdf")


def main(args):
    output = ensure_dir(args.output_dir)
    # Pipeline charts with an example image at every step (pipeline_figures.py).
    pipeline_figures.tasks_1_to_6(output, args.image)
    pipeline_figures.task7_pipeline(output, args.data_root)
    pipeline_figures.recognition(output)
    pipeline_figures.smo(output)
    if shutil.which("pdflatex"):
        cnn_architecture_tikz(output, args.data_root)
    else:
        cnn_architecture(output)
    degradation_figure(output, args.data_root, args.image)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="dataset_2026")
    parser.add_argument("--image", default="dataset_2026/Test_Image_2026.bmp")
    parser.add_argument("--output-dir", default="outputs/flowcharts")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
