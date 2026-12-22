#!/usr/bin/env python3
"""Build notebooks/background_removal_colab.ipynb from the cells below.

The helper module cutout.py is embedded verbatim in the notebook so the
notebook works standalone in Colab. Run this script after editing cutout.py
or any cell:

    python tools/build_notebook.py          # write the notebook
    python tools/build_notebook.py --check  # exit 1 if the notebook is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "background_removal_colab.ipynb"
HELPERS = ROOT / "cutout.py"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_cells() -> list[dict]:
    helpers = HELPERS.read_text(encoding="utf-8").rstrip() + "\n"

    return [
        md(
            """
# Background Removal in Google Colab

Remove the background from photos (product shots, profile pictures, thumbnails,
stickers) and export transparent PNG cutouts.

| Step | Tool |
| --- | --- |
| Background removal | [`rembg`](https://github.com/danielgatis/rembg) with the `u2net` model (ONNX) |
| Alpha compositing, trimming, checkerboard preview, contact sheet | `cutout.py` (embedded, pure NumPy) |

**Runtime:** any Colab runtime works. `rembg` runs on ONNX Runtime, which is
fast on CPU for a handful of images, so a GPU is **not** required. If you have
a T4 selected anyway, that is fine too.

**What you get**

- `cutout_<name>.png`: transparent RGBA cutout, trimmed to the subject.
- `cutouts.zip`: all cutouts in one archive.
- A preview showing the cutout on a checkerboard and on a solid colour.

**Licenses:** `rembg` is MIT. Model weights have their own licenses (u2net:
Apache-2.0, BiRefNet: MIT; check the others before commercial use).
"""
        ),
        code(
            """
# rembg + onnxruntime; the rest is preinstalled on Colab.
%pip install -q -U rembg onnxruntime pillow numpy matplotlib

print("rembg installed.")
"""
        ),
        md(
            """
If the import in the next cell fails with `ModuleNotFoundError`, use
`Runtime -> Restart session` and then run the notebook from the top. The
install cell can be skipped on later runs.
"""
        ),
        code(
            """
import platform

import onnxruntime as ort

print("Python:", platform.python_version())
print("onnxruntime:", ort.__version__)
print("Providers:", ort.get_available_providers())
"""
        ),
        code(
            """
import io
import random
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rembg import new_session, remove

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
print("Imports ready.")
"""
        ),
        md(
            """
## Load a model

| `MODEL_NAME` | Speed | Notes |
| --- | --- | --- |
| `u2net` (default) | fast | solid general-purpose model, ~170 MB download |
| `u2netp` | fastest | smaller, lower quality |
| `isnet-general-use` | medium | sharper edges on hair and fine detail |
| `birefnet-general` | slow | best quality; available in recent rembg versions (~1 GB download) |

The first call downloads the weights and caches them in the Colab runtime.
"""
        ),
        code(
            """
MODEL_NAME = "u2net"   # u2net, u2netp, isnet-general-use, birefnet-general

session = new_session(MODEL_NAME)
print("Loaded rembg session:", MODEL_NAME)
"""
        ),
        md(
            """
## Helper functions

The next cell is `cutout.py` from this repository, embedded so the notebook
works on its own in Colab. It contains alpha-mask application, alpha bounding
boxes, trimming, compositing over colours/images, checkerboards, nearest
resizing and contact sheets, all in plain NumPy. The same file is unit-tested
in the repository (`python -m unittest discover -s tests -t .`).
"""
        ),
        code(
            "# --- cutout.py (embedded; tools/build_notebook.py keeps this in sync) ---\n"
            + helpers
            + "# --- end cutout.py ---"
        ),
        md(
            """
## Pick images

Run the next cell. With `USE_SAMPLE = True` it downloads the PyTorch demo dog
photo so you can see the whole flow immediately. Set `USE_SAMPLE = False` to
upload one or more of your own images instead.
"""
        ),
        code(
            """
USE_SAMPLE = True
SAMPLE_URL = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"

if USE_SAMPLE:
    IMAGE_PATH = "sample_dog.jpg"
    urllib.request.urlretrieve(SAMPLE_URL, IMAGE_PATH)
    paths = [IMAGE_PATH]
else:
    from google.colab import files

    uploaded = files.upload()
    paths = list(uploaded.keys())

print("Images:", paths)
"""
        ),
        md(
            """
## Remove the background

`remove()` returns an RGBA image where alpha is the predicted foreground mask.
`post_process_mask=True` cleans up small holes and specks. Set
`alpha_matting=True` for hair and fur (slower; requires `pip install pymatting`).
"""
        ),
        code(
            """
def remove_background(image):
    # image: PIL image -> RGBA PIL image
    return remove(
        image.convert("RGB"),
        session=session,
        alpha_matting=False,
        post_process_mask=True,
    )


first = paths[0]
t0 = time.perf_counter()
cutout_pil = remove_background(Image.open(first))
elapsed = time.perf_counter() - t0
rgba = np.asarray(cutout_pil.convert("RGBA"))
stats = cutout_stats(rgba)
print(f"{first}: removed background in {elapsed:.2f}s")
print(f"  size {stats['width']}x{stats['height']}, foreground coverage {stats['coverage']:.1%}")
print(f"  visible bounding box: {stats['bbox']}")
"""
        ),
        code(
            """
COMPOSITE_COLOR = (28, 78, 216)   # background colour for the preview / flattening

checker = make_checkerboard(rgba.shape[0], rgba.shape[1], cell=24)
on_checker = composite(rgba, checker)
on_color = composite(rgba, COMPOSITE_COLOR)

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
axes[0].imshow(Image.open(first).convert("RGB"))
axes[0].set_title("Original")
axes[1].imshow(on_checker)
axes[1].set_title("Cutout on checkerboard (transparency)")
axes[2].imshow(on_color)
axes[2].set_title(f"Cutout on RGB{COMPOSITE_COLOR}")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
"""
        ),
        md(
            """
## Trim and save

The cutout is trimmed to the visible pixels with a small transparent padding
(`TRIM_PAD`) so the subject is not glued to the image border.
"""
        )
        ,
        code(
            """
TRIM_PAD = 8

trimmed = trim_transparent(rgba, pad=TRIM_PAD)
out_path = f"cutout_{Path(first).stem}.png"
Image.fromarray(trimmed, mode="RGBA").save(out_path)
print(f"Saved {out_path}: {trimmed.shape[1]}x{trimmed.shape[0]} RGBA")
print("File size:", round(Path(out_path).stat().st_size / 1024, 1), "KB")
"""
        ),
        md(
            """
## Process all images

Every uploaded image becomes `cutout_<name>.png` (trimmed RGBA). The preview
is a contact sheet of the cutouts on a checkerboard.
"""
        ),
        code(
            """
outputs = []
previews = []
for name in paths:
    t0 = time.perf_counter()
    result = remove_background(Image.open(name))
    arr = np.asarray(result.convert("RGBA"))
    trimmed_arr = trim_transparent(arr, pad=TRIM_PAD)
    out = f"cutout_{Path(name).stem}.png"
    Image.fromarray(trimmed_arr, mode="RGBA").save(out)
    stats = cutout_stats(trimmed_arr)
    outputs.append(out)
    board = make_checkerboard(trimmed_arr.shape[0], trimmed_arr.shape[1], cell=16)
    previews.append(composite(trimmed_arr, board))
    print(
        f"{name} -> {out}  ({time.perf_counter() - t0:.2f}s, "
        f"{stats['width']}x{stats['height']}, coverage {stats['coverage']:.1%})"
    )

if previews:
    sheet = contact_sheet(previews, cols=4, cell=(256, 256), pad=8, background=(245, 245, 245))
    fig, ax = plt.subplots(figsize=(min(16, 4 * sheet.shape[1] / 100), 4 * sheet.shape[0] / sheet.shape[1] + 0.5))
    ax.imshow(sheet)
    ax.axis("off")
    ax.set_title(f"{len(previews)} cutout(s)")
    plt.tight_layout()
    plt.show()

zip_path = "cutouts.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for out in outputs:
        zf.write(out, arcname=out)
print(f"Wrote {zip_path} with {len(outputs)} file(s)")
"""
        ),
        md("## Save to Google Drive (optional)"),
        code(
            """
# from google.colab import drive
# import shutil
# drive.mount("/content/drive")
# for out in outputs:
#     shutil.copy(out, f"/content/drive/MyDrive/{out}")
# print("Copied cutouts to My Drive")
"""
        ),
        md(
            """
## Tips, troubleshooting and limits

**Getting better cutouts**

- **Hair and fur:** try `alpha_matting=True` in `remove_background` after
  running `%pip install -q pymatting`. It is slower but produces softer edges.
- **Sharper edges:** switch `MODEL_NAME` to `isnet-general-use` or
  `birefnet-general` (slower, larger download) and re-run the model and
  removal cells.
- **Small subjects / product shots:** crop loosely around the subject first;
  models work best when the subject fills a good part of the frame.
- **Many images:** loop over a folder instead of uploading. `remove()` accepts
  PIL images, numpy arrays and file paths.
- **Different background:** call `composite(rgba, (r, g, b))` with any colour,
  or pass an HxWx3 background image (for example a studio backdrop).

**Troubleshooting**

- `ModuleNotFoundError: rembg` -> run the `%pip install` cell again, then
  Runtime -> Restart session, then run from the top.
- Model download is slow or fails -> the weights come from GitHub releases.
  Retry the model cell; once cached in the runtime, later calls are instant.
- `Session.__init__() got an unexpected keyword argument` or unknown model ->
  your `rembg` version is older than the model name; update with the install
  cell or pick `u2net`.
- Colab disconnected -> everything in `/content` is lost. Save the zip to
  Drive with the optional cell.
- `onnxruntime-gpu` errors -> rembg works on plain CPU `onnxruntime`, which is
  what this notebook uses. A T4 is not needed.

**Limits**

- Transparent objects, glass, reflective surfaces, very fine hair and
  low-contrast subjects (white shirt on white wall) are hard for any
  automatic matting model.
- The output is a single foreground layer, not a full alpha matte. For
  professional compositing, refine edges in an image editor.
- Check the license of the model you pick before commercial use.
"""
        ),
    ]


def build_notebook() -> dict:
    return {
        "cells": build_cells(),
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render() -> str:
    return json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Colab notebook")
    parser.add_argument("--check", action="store_true", help="only check that the notebook is up to date")
    args = parser.parse_args()

    text = render()
    if args.check:
        if not NOTEBOOK.exists():
            print(f"{NOTEBOOK} is missing", file=sys.stderr)
            return 1
        if NOTEBOOK.read_text(encoding="utf-8") != text:
            print(f"{NOTEBOOK} is out of date; run python tools/build_notebook.py", file=sys.stderr)
            return 1
        print(f"{NOTEBOOK} is up to date")
        return 0

    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {NOTEBOOK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
