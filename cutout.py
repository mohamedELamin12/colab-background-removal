"""Pure-NumPy helpers for background-removal post-processing.

The notebook removes backgrounds with ``rembg`` and then calls these helpers
to attach alpha masks, trim transparent borders, composite cutouts on new
backgrounds (solid colour, image or checkerboard) and build preview contact
sheets. Keeping this module free of rembg/PIL means it can be unit-tested
anywhere.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "apply_alpha_mask",
    "alpha_bbox",
    "trim_transparent",
    "composite",
    "make_checkerboard",
    "resize_nearest",
    "contact_sheet",
    "cutout_stats",
]


def apply_alpha_mask(rgb, mask):
    """Combine an RGB image and a mask into an RGBA uint8 image.

    ``mask`` may be boolean, 0..255 integers or 0..1 floats.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    mask = np.asarray(mask)
    if mask.shape != rgb.shape[:2]:
        raise ValueError("mask must have shape (H, W)")
    if mask.dtype == bool:
        alpha = mask.astype(np.float32)
    else:
        mask_f = mask.astype(np.float32)
        if mask.size and float(mask_f.max()) > 1.0:
            mask_f = mask_f / 255.0
        alpha = np.clip(mask_f, 0.0, 1.0)
    rgba = np.empty(rgb.shape[:2] + (4,), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return rgba


def _split_rgba(rgba):
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError("rgba must have shape (H, W, 4)")
    return arr[..., :3].astype(np.float32), arr[..., 3].astype(np.float32) / 255.0


def alpha_bbox(alpha, threshold=0.01):
    """Bounding box ``(x1, y1, x2, y2)`` (x2/y2 exclusive) of visible pixels.

    Accepts a 2D alpha array (0..1 floats or 0..255 integers) or an HxWx4 RGBA
    image. Returns ``None`` when nothing is above ``threshold``.
    """
    arr = np.asarray(alpha)
    if arr.ndim == 3:
        arr = arr[..., -1]
    if arr.ndim != 2:
        raise ValueError("alpha must be a 2D array or an HxWx4 RGBA image")
    arr = arr.astype(np.float32)
    if arr.size and float(arr.max()) > 1.0:
        arr = arr / 255.0
    ys, xs = np.nonzero(arr > float(threshold))
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def trim_transparent(rgba, threshold=0.01, pad=0):
    """Crop an RGBA image to the bounding box of its visible pixels."""
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError("rgba must have shape (H, W, 4)")
    box = alpha_bbox(arr[..., 3], threshold=threshold)
    if box is None:
        raise ValueError("image is fully transparent")
    pad = int(pad)
    if pad < 0:
        raise ValueError("pad must be >= 0")
    height, width = arr.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(width, x2 + pad)
    y2 = min(height, y2 + pad)
    return arr[y1:y2, x1:x2].copy()


def composite(rgba, background=(255, 255, 255)):
    """Flatten an RGBA image over a solid colour or an HxWx3 background image."""
    rgb, alpha = _split_rgba(rgba)
    bg = np.asarray(background, dtype=np.float32)
    if bg.ndim == 1:
        if bg.shape[0] == 3:
            bg = bg.reshape(1, 1, 3)
        elif bg.shape[0] == 4:
            bg = bg[:3].reshape(1, 1, 3)
        else:
            raise ValueError("background colour must have 3 or 4 values")
    if bg.ndim != 3 or bg.shape[2] != 3:
        raise ValueError("background must be an RGB colour or an HxWx3 image")
    if bg.shape[0] not in (1, rgb.shape[0]) or bg.shape[1] not in (1, rgb.shape[1]):
        raise ValueError("background image size must match rgba")
    out = rgb * alpha[..., None] + bg * (1.0 - alpha[..., None])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def make_checkerboard(height, width, cell=16, c1=(230, 230, 230), c2=(255, 255, 255)):
    """Classic grey/white checkerboard used to preview transparency."""
    height, width, cell = int(height), int(width), int(cell)
    if height < 1 or width < 1 or cell < 1:
        raise ValueError("height, width and cell must be >= 1")
    yy, xx = np.mgrid[0:height, 0:width]
    even = ((yy // cell) + (xx // cell)) % 2 == 0
    board = np.empty((height, width, 3), dtype=np.uint8)
    board[even] = np.asarray(c1, dtype=np.uint8).reshape(1, 3)
    board[~even] = np.asarray(c2, dtype=np.uint8).reshape(1, 3)
    return board


def resize_nearest(image, size):
    """Resize an image to ``size = (width, height)`` with nearest-neighbour sampling."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError("image must be HxW or HxWxC")
    width, height = int(size[0]), int(size[1])
    if width < 1 or height < 1:
        raise ValueError("size must be positive")
    src_h, src_w = arr.shape[:2]
    if src_h < 1 or src_w < 1:
        raise ValueError("source image is empty")
    ys = np.minimum((np.arange(height) * src_h / height).astype(int), src_h - 1)
    xs = np.minimum((np.arange(width) * src_w / width).astype(int), src_w - 1)
    return arr[ys][:, xs]


def contact_sheet(images, cols=4, cell=(256, 256), pad=8, background=(245, 245, 245)):
    """Letterbox images into a uniform grid of ``cell=(width, height)`` thumbnails.

    RGBA images are flattened over ``background`` first. Returns an RGB uint8
    array.
    """
    images = list(images)
    if not images:
        raise ValueError("need at least one image")
    cols = int(cols)
    cell_w, cell_h = int(cell[0]), int(cell[1])
    pad = int(pad)
    if cols < 1 or cell_w < 1 or cell_h < 1 or pad < 0:
        raise ValueError("cols and cell sizes must be positive and pad >= 0")
    bg = np.asarray(background, dtype=np.uint8).reshape(1, 1, 3)
    count = len(images)
    cols = min(cols, count)
    rows = int(np.ceil(count / cols))
    canvas = np.empty(
        (rows * cell_h + (rows + 1) * pad, cols * cell_w + (cols + 1) * pad, 3),
        dtype=np.uint8,
    )
    canvas[:] = bg
    for index, image in enumerate(images):
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError("each image must be HxW, HxWx3 or HxWx4")
        if arr.shape[2] == 4:
            arr = composite(arr, background=tuple(int(v) for v in bg.ravel()))
        else:
            arr = arr[..., :3].astype(np.uint8)
        src_h, src_w = arr.shape[:2]
        if src_h < 1 or src_w < 1:
            raise ValueError("images must not be empty")
        scale = min(cell_w / src_w, cell_h / src_h)
        thumb_w = max(1, min(cell_w, int(round(src_w * scale))))
        thumb_h = max(1, min(cell_h, int(round(src_h * scale))))
        thumb = resize_nearest(arr, (thumb_w, thumb_h))
        row, col = divmod(index, cols)
        y0 = pad + row * (cell_h + pad) + (cell_h - thumb_h) // 2
        x0 = pad + col * (cell_w + pad) + (cell_w - thumb_w) // 2
        canvas[y0:y0 + thumb_h, x0:x0 + thumb_w] = thumb
    return canvas


def cutout_stats(rgba):
    """Coverage, solid-pixel fraction and visible bounding box of a cutout."""
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError("rgba must have shape (H, W, 4)")
    alpha = arr[..., 3].astype(np.float32) / 255.0
    height, width = arr.shape[:2]
    if alpha.size == 0:
        raise ValueError("rgba is empty")
    return {
        "width": int(width),
        "height": int(height),
        "coverage": float(alpha.mean()),
        "solid_fraction": float((alpha >= 0.99).mean()),
        "bbox": alpha_bbox(alpha, threshold=0.01),
    }
