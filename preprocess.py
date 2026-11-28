"""Input framing and offline augmentation for 128x128 dark-on-white glyphs."""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from image_pipeline import normalize_character


def glyph_box(image):
    rows, cols = np.nonzero(image < 128)
    if not rows.size:
        return 0, image.shape[0], 0, image.shape[1]
    return rows.min(), rows.max() + 1, cols.min(), cols.max() + 1


def frame(image, size, mode="resize", margin=0.12):
    """resize: whole image; crop_pad: glyph box padded to a square (aspect kept);
    crop_stretch: glyph box stretched to the square (aspect lost)."""
    if mode != "resize":
        y0, y1, x0, x1 = glyph_box(image)
        glyph = image[y0:y1, x0:x1]
        if mode == "crop_pad":
            side = max(glyph.shape)
            canvas = np.full((side, side), 255, dtype=np.uint8)
            oy, ox = (side - glyph.shape[0]) // 2, (side - glyph.shape[1]) // 2
            canvas[oy : oy + glyph.shape[0], ox : ox + glyph.shape[1]] = glyph
            glyph = canvas
        pad_y, pad_x = int(round(margin * glyph.shape[0])), int(round(margin * glyph.shape[1]))
        image = np.pad(glyph, ((pad_y, pad_y), (pad_x, pad_x)), constant_values=255)
    return np.asarray(Image.fromarray(image).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def affine_np(image, rng):
    angle = np.deg2rad(rng.uniform(-8, 8))
    scale = rng.uniform(0.9, 1.1)
    shift = rng.uniform(-0.08, 0.08, size=2) * image.shape[0]
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) / scale
    centre = (np.asarray(image.shape) - 1) / 2.0
    offset = centre - matrix @ centre - shift
    return ndi.affine_transform(image, matrix, offset=offset, order=1, cval=255).astype(np.uint8)


def thickness(image, rng):
    size = int(rng.choice([3, 5, 7]))
    # Grey erosion spreads the dark strokes (bolder); dilation thins them.
    op = ndi.grey_erosion if rng.random() < 0.5 else ndi.grey_dilation
    return op(image, size=(size, size))


def degrade(image, rng, return_stages=False):
    """Render a clean glyph as a bright, noisy chip character at the target's
    scale, then normalise it with the same function used for the target.

    Intensity and texture ranges follow the measured statistics of the label
    (background ~57, stroke ~204, texture std ~31, correlation length ~2-3 px);
    no target pixels are used.  With return_stages=True the intermediate
    images are returned as well (for visualising the degradation steps).
    """
    ink = 1.0 - image.astype(np.float32) / 255.0
    y0, y1, x0, x1 = glyph_box(image)
    ink = ink[y0:y1, x0:x1]
    height = rng.uniform(110, 135)
    width = max(8, int(round(ink.shape[1] * height / ink.shape[0])))
    ink = np.asarray(Image.fromarray((ink * 255).astype(np.uint8)).resize((width, int(round(height))), Image.BILINEAR), np.float32) / 255.0
    ink = np.pad(ink, 12)
    noise = ndi.gaussian_filter(rng.normal(size=ink.shape), rng.uniform(1.5, 3.0))
    noise *= rng.uniform(20, 40) / (noise.std() + 1e-6)
    rendered = 57 + rng.uniform(100, 170) * ndi.gaussian_filter(ink, 1.0)
    chip = np.clip(rendered + noise, 0, 255).astype(np.uint8)
    result = normalize_character(chip)
    if return_stages:
        stages = {"scaled": ((1 - ink) * 255).astype(np.uint8), "rendered": np.clip(rendered, 0, 255).astype(np.uint8), "noisy": chip}
        return result, stages
    return result


AUGMENTERS = {"affine": affine_np, "thickness": thickness, "degrade": degrade}


def augmented_copy(images, mode, seed=0):
    # A per-mode seed keeps e.g. the affine copy identical in "affine" and "affine+degrade".
    rng = np.random.default_rng(seed + list(AUGMENTERS).index(mode))
    return np.stack([AUGMENTERS[mode](image, rng) for image in images])


def augmented_copies(images, modes, seed=0):
    """One augmented copy of every image per mode in a '+'-joined string."""
    if modes in (None, "", "none"):
        return np.empty((0, *images.shape[1:]), dtype=np.uint8)
    return np.concatenate([augmented_copy(images, mode, seed) for mode in modes.split("+")])
