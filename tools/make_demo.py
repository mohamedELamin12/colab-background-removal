#!/usr/bin/env python3
"""Regenerate the demo images in docs/ with real rembg cutouts.

    pip install numpy pillow matplotlib rembg onnxruntime
    python tools/make_demo.py

Downloads the PyTorch demo dog and four rembg example photos, runs the same
u2net model and cutout.py helpers the notebook uses, and writes:

    docs/demo-cutout.png         original | cutout on checkerboard | on colour
    docs/demo-trim.png           alpha bounding box | trimmed cutout
    docs/demo-contact-sheet.png  four more cutouts on a checkerboard
"""
from __future__ import annotations

import sys
import tempfile
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cutout import (  # noqa: E402
    alpha_bbox,
    composite,
    contact_sheet,
    cutout_stats,
    make_checkerboard,
    trim_transparent,
)

DOCS = ROOT / "docs"
DOG_URL = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
REMBG_BASE = "https://raw.githubusercontent.com/danielgatis/rembg/main/examples"
EXTRA = ["animal-1.jpg", "car-1.jpg", "girl-1.jpg", "anime-girl-1.jpg"]
COMPOSITE_COLOR = (28, 78, 216)
TRIM_PAD = 8

TITLE = dict(fontsize=14, fontweight="bold", color="#0b1220", pad=10)
SUBTITLE = dict(fontsize=10.5, color="#57606a")


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)
    return dest


def checker_for(rgba: np.ndarray, cell: int = 24) -> np.ndarray:
    return make_checkerboard(rgba.shape[0], rgba.shape[1], cell=cell)


def save_panels(images, titles, subtitles, out_path: Path, figsize=(15, 5.6)):
    fig, axes = plt.subplots(1, len(images), figsize=figsize, facecolor="white")
    if len(images) == 1:
        axes = [axes]
    for ax, image, title, subtitle in zip(axes, images, titles, subtitles):
        ax.imshow(image)
        ax.set_title(title, **TITLE)
        ax.text(0.5, -0.04, subtitle, transform=ax.transAxes, ha="center", va="top", **SUBTITLE)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path.relative_to(ROOT))


def main() -> None:
    from rembg import new_session, remove

    DOCS.mkdir(exist_ok=True)
    session = new_session("u2net")

    with tempfile.TemporaryDirectory(prefix="cutout-demo-") as tmp:
        tmp_dir = Path(tmp)

        # --- main dog photo -------------------------------------------------
        dog_path = download(DOG_URL, tmp_dir / "dog.jpg")
        original = Image.open(dog_path).convert("RGB")
        original_np = np.asarray(original)
        cutout_pil = remove(original, session=session, alpha_matting=False, post_process_mask=True)
        rgba = np.asarray(cutout_pil.convert("RGBA"))
        stats = cutout_stats(rgba)
        print("dog stats:", stats)

        checker = checker_for(rgba)
        on_checker = composite(rgba, checker)
        on_color = composite(rgba, COMPOSITE_COLOR)

        save_panels(
            [original_np, on_checker, on_color],
            ["Original", "Cutout on checkerboard", f"Cutout on RGB{COMPOSITE_COLOR}"],
            [
                f"{stats['width']}×{stats['height']} px input",
                f"foreground coverage {stats['coverage']:.1%} · alpha kept",
                "composite(rgba, background) from cutout.py",
            ],
            DOCS / "demo-cutout.png",
        )

        # --- trimming -------------------------------------------------------
        bbox = alpha_bbox(rgba[..., 3], threshold=0.01)
        x1, y1, x2, y2 = bbox
        trimmed = trim_transparent(rgba, pad=TRIM_PAD)
        trimmed_stats = cutout_stats(trimmed)
        trimmed_checker = checker_for(trimmed)
        trimmed_view = composite(trimmed, trimmed_checker)

        boxed = on_checker.copy()
        thickness = 4
        boxed[y1:y1 + thickness, x1:x2] = (220, 38, 38)
        boxed[max(0, y2 - thickness):y2, x1:x2] = (220, 38, 38)
        boxed[y1:y2, x1:x1 + thickness] = (220, 38, 38)
        boxed[y1:y2, max(0, x2 - thickness):x2] = (220, 38, 38)

        save_panels(
            [boxed, trimmed_view],
            ["Alpha bounding box", f"Trimmed with {TRIM_PAD} px padding"],
            [
                f"alpha_bbox() = ({x1}, {y1}, {x2}, {y2}) · {x2 - x1}×{y2 - y1} px",
                f"{trimmed_stats['width']}×{trimmed_stats['height']} px · saved as cutout_dog.png",
            ],
            DOCS / "demo-trim.png",
            figsize=(11, 5.6),
        )

        # --- contact sheet of four more cutouts -----------------------------
        previews = []
        names = []
        for name in EXTRA:
            path = download(f"{REMBG_BASE}/{name}", tmp_dir / name)
            result = remove(Image.open(path), session=session, alpha_matting=False, post_process_mask=True)
            arr = np.asarray(result.convert("RGBA"))
            arr = trim_transparent(arr, pad=TRIM_PAD)
            previews.append(composite(arr, checker_for(arr, cell=16)))
            names.append(name)
            print("cutout", name, arr.shape[1], "x", arr.shape[0])
        sheet = contact_sheet(previews, cols=4, cell=(320, 320), pad=10, background=(245, 245, 245))
        Image.fromarray(sheet).save(DOCS / "demo-contact-sheet.png")
        print("wrote", (DOCS / "demo-contact-sheet.png").relative_to(ROOT), "from", ", ".join(names))


if __name__ == "__main__":
    main()
