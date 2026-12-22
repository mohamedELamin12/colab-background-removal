# colab-background-removal

**Remove the background from photos in Google Colab and export transparent PNG cutouts.** No GPU needed — `rembg` runs on ONNX Runtime and is fast enough on CPU for a handful of images.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohamedELamin12/colab-background-removal/blob/main/notebooks/background_removal_colab.ipynb)
[![CI](https://github.com/mohamedELamin12/colab-background-removal/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamedELamin12/colab-background-removal/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](requirements.txt)

| Step | Tool |
| --- | --- |
| Background removal | [`rembg`](https://github.com/danielgatis/rembg) with the `u2net` model (ONNX Runtime) |
| Alpha compositing, trimming, checkerboard preview, contact sheet, stats | `cutout.py` (pure NumPy, unit-tested, embedded in the notebook) |

---

## Table of contents

- [Visual tour](#visual-tour)
- [What you get](#what-you-get)
- [Open in Colab](#open-in-colab)
- [Notebook walkthrough](#notebook-walkthrough)
- [Models](#models)
- [Settings](#settings)
- [How it works](#how-it-works)
  - [rembg and the u2net mask](#rembg-and-the-u2net-mask)
  - [The `cutout.py` helpers](#the-cutoutpy-helpers)
  - [Trimming and previews](#trimming-and-previews)
- [Outputs](#outputs)
- [Tips and troubleshooting](#tips-and-troubleshooting)
- [Local tests and development](#local-tests-and-development)
- [Regenerating the README visuals](#regenerating-the-readme-visuals)
- [Repository layout](#repository-layout)
- [Licenses](#licenses)
- [FAQ](#faq)
- [License](#license)

---

## Visual tour

### How it works

![Pipeline: image → rembg u2net → preview with cutout.py → trim → export PNG, contact sheet, zip](docs/architecture.svg)

### A real cutout (rembg u2net, run on CPU)

![Original dog photo, the cutout on a checkerboard and the cutout flattened on a blue background](docs/demo-cutout.png)

The PyTorch demo dog photo (1546×1213) run through the same `rembg` session (`u2net`, `post_process_mask=True`) and the same `cutout.py` helpers as the notebook: foreground coverage 35.7 %, visible bounding box `(163, 39, 1437, 1142)`.

### Trimming to the subject

![Left: the cutout on a checkerboard with the red alpha bounding box. Right: the trimmed 1290×1119 cutout with 8 px padding](docs/demo-trim.png)

`alpha_bbox()` finds the visible pixels; `trim_transparent(rgba, pad=8)` crops to them and keeps 8 transparent pixels of padding so the subject is not glued to the border. The 1274×1103 box becomes a 1290×1119 PNG.

### Four more cutouts from the rembg examples

![Contact sheet of four cutouts on a checkerboard: a dog, a car, a person and an anime character](docs/demo-contact-sheet.png)

Built with `contact_sheet(previews, cols=4, cell=(256, 256), pad=8)` from [`rembg`'s example photos](https://github.com/danielgatis/rembg/tree/main/examples) (animal-1, car-1, girl-1, anime-girl-1), each processed with `u2net` and trimmed with 8 px padding.

> All three images are **real local runs** of `rembg` + `cutout.py`, produced by [`tools/make_demo.py`](tools/make_demo.py) on CPU. The notebook does exactly the same on the images you give it.

---

## What you get

- **A self-contained Colab notebook** (`notebooks/background_removal_colab.ipynb`) that works on any Colab runtime — CPU is fine.
- **A transparent RGBA cutout** of the first image, trimmed to the subject: `cutout_<name>.png`.
- **A preview** on a checkerboard (to see transparency) and on a solid colour you choose.
- **Batch processing**: every uploaded image becomes `cutout_<name>.png`, with a contact sheet of all cutouts and a `cutouts.zip` archive.
- **Useful numbers**: timing, output size, foreground coverage and the visible bounding box for each image.
- **A pure-NumPy helper module** (`cutout.py`, embedded in the notebook) that is unit-tested locally without rembg or a GPU.

---

## Open in Colab

1. Click the badge above, or open:

   ```text
   https://colab.research.google.com/github/mohamedELamin12/colab-background-removal/blob/main/notebooks/background_removal_colab.ipynb
   ```

2. Run the cells from top to bottom. By default the notebook downloads the PyTorch demo dog photo so you can see the whole flow immediately.
3. To use your own photos, set `USE_SAMPLE = False` in the **Pick images** cell, run it and upload your files (PNG, JPG, WEBP…).
4. Adjust `MODEL_NAME`, `COMPOSITE_COLOR` or `TRIM_PAD` if you like, and re-run the cells below.

Any runtime type works (CPU or GPU). The first removal downloads the model weights (~170 MB for `u2net`) into the Colab runtime.

---

## Notebook walkthrough

| # | Section | What it does |
| --- | --- | --- |
| 1 | Title and overview | What the notebook produces, the model table and licenses. |
| 2 | Install | `%pip install -q -U rembg onnxruntime pillow numpy matplotlib`. |
| 3 | Imports | Imports `rembg`, numpy, PIL, matplotlib, `zipfile`, `time`. |
| 4 | **Load a model** | `MODEL_NAME = "u2net"`, `session = new_session(MODEL_NAME)`. The first call downloads and caches the weights. |
| 5 | **Helper functions** | The full `cutout.py` module embedded verbatim. |
| 6 | **Pick images** | With `USE_SAMPLE = True` downloads `sample_dog.jpg`; otherwise opens a Colab upload widget. Collects the file list `paths`. |
| 7 | **Remove the background** | Defines `remove_background(image)` → `rembg.remove(image, session=session, alpha_matting=False, post_process_mask=True)` and runs it on the first image, printing time, size, coverage and bbox. |
| 8 | Preview | Shows the original, the cutout on a checkerboard and the cutout flattened on `COMPOSITE_COLOR`. |
| 9 | **Trim and save** | `trim_transparent(rgba, pad=TRIM_PAD)` → saves `cutout_<stem>.png` (RGBA) and prints its size and file size. |
| 10 | **Process all images** | Loops over every path, saves a trimmed `cutout_<name>.png` per image, builds a checkerboard contact sheet and writes `cutouts.zip`. |
| 11 | **Save to Google Drive (optional)** | Commented cell that mounts Drive and copies the cutouts to `MyDrive/`. |
| 12 | **Tips, troubleshooting and limits** | How to improve edges, common errors, and what the models do not do well. |

---

## Models

| `MODEL_NAME` | Speed | Notes |
| --- | --- | --- |
| `u2net` (default) | fast | Solid general-purpose model, ~170 MB download. Used for every image in the visual tour above. |
| `u2netp` | fastest | Smaller, lower quality. |
| `isnet-general-use` | medium | Sharper edges on hair and fine detail. |
| `birefnet-general` | slow | Best quality; available in recent rembg versions (~1 GB download). |

Change `MODEL_NAME` in the **Load a model** cell and re-run it (and the cells after it). The first call for a model downloads its weights and caches them in the runtime.

---

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `MODEL_NAME` | `"u2net"` | rembg model to load. |
| `USE_SAMPLE` | `True` | Use the demo dog photo instead of uploading your own images. |
| `SAMPLE_URL` | PyTorch hub `dog.jpg` | The demo photo. |
| `COMPOSITE_COLOR` | `(28, 78, 216)` | Background colour for the flattened preview. |
| `TRIM_PAD` | `8` | Transparent padding kept around the trimmed subject. |

Inside `remove_background(image)`:

| Argument | Default | Meaning |
| --- | --- | --- |
| `alpha_matting` | `False` | Set `True` for softer hair/fur edges (slower; requires `pip install pymatting`). |
| `post_process_mask` | `True` | Cleans up small holes and specks in the predicted mask. |

---

## How it works

### rembg and the u2net mask

`rembg.remove(image, session=session, ...)` runs the `u2net` salient-object segmentation model through ONNX Runtime. It returns an RGBA image where **alpha is the predicted foreground mask** and RGB is the original photo. `post_process_mask=True` removes isolated specks and fills tiny holes so the mask is cleaner.

The result is converted with `np.asarray(cutout_pil.convert("RGBA"))` and handed to the `cutout.py` helpers.

### The `cutout.py` helpers

| Function | Purpose |
| --- | --- |
| `apply_alpha_mask(rgb, mask)` | Combine an RGB image and a boolean / 0..255 / 0..1 mask into RGBA `uint8`. |
| `alpha_bbox(alpha, threshold=0.01)` | Bounding box `(x1, y1, x2, y2)` of visible pixels (`x2`/`y2` exclusive). Returns `None` when the mask is empty. |
| `trim_transparent(rgba, threshold=0.01, pad=0)` | Crop an RGBA image to its visible bounding box, optionally keeping `pad` transparent pixels around it. |
| `composite(rgba, background=(255, 255, 255))` | Flatten RGBA over a solid colour (RGB or RGBA tuple) or an `H×W×3` background image, using proper alpha blending. |
| `make_checkerboard(height, width, cell=16, c1, c2)` | Grey/white checkerboard for previewing transparency. |
| `resize_nearest(image, (w, h))` | Nearest-neighbour resize used for thumbnails. |
| `contact_sheet(images, cols=4, cell=(256, 256), pad=8, background=(245, 245, 245))` | Letterboxed grid of thumbnails; RGBA inputs are flattened first. |
| `cutout_stats(rgba)` | Returns `width`, `height`, `coverage` (fraction of pixels with alpha > threshold), `solid_fraction` and the visible `bbox`. |

All helpers are pure NumPy, validate their inputs, and raise clear `ValueError`s on bad shapes or types.

### Trimming and previews

1. `alpha_bbox()` scans the alpha channel for pixels above `threshold = 0.01` and returns the tight box.
2. `trim_transparent()` slices that box and pads with transparent pixels (`TRIM_PAD = 8`).
3. For previews, `make_checkerboard()` + `composite()` show exactly what is transparent; `composite(rgba, COMPOSITE_COLOR)` shows the cutout on a solid colour.
4. For several images, each trimmed cutout is composited on a checkerboard, letterboxed into a 256×256 cell by `contact_sheet()` and shown as one figure.

---

## Outputs

```text
cutout_dog.png          trimmed RGBA cutout of the first image
cutout_<name>.png       one trimmed RGBA cutout per uploaded image
cutouts.zip             all cutouts in one archive
```

- **PNG with real transparency**: RGB from the original photo, alpha from the model.
- **Trimmed** to the subject with `TRIM_PAD` pixels of transparent padding.
- **Stats printed per image**: time, output width × height, foreground coverage.
- **Drive (optional)**: uncomment the last cell to copy every cutout to `MyDrive/`.

---

## Tips and troubleshooting

**Getting better cutouts**

- **Hair and fur:** set `alpha_matting=True` in `remove_background` after running `%pip install -q pymatting`. Slower, but softer edges.
- **Sharper edges:** switch `MODEL_NAME` to `isnet-general-use` or `birefnet-general` and re-run the model and removal cells.
- **Small subjects / product shots:** crop loosely around the subject first; models work best when the subject fills a good part of the frame.
- **Many images:** loop over a folder instead of uploading. `remove()` accepts PIL images, numpy arrays and file paths.
- **Different background:** call `composite(rgba, (r, g, b))` with any colour, or pass an `H×W×3` background image (for example a studio backdrop).

**Troubleshooting**

| Symptom | Fix |
| --- | --- |
| `ModuleNotFoundError: rembg` | Run the `%pip install` cell again, then Runtime → Restart session, then run from the top. |
| Model download is slow or fails | Weights come from GitHub releases. Retry the model cell; once cached in the runtime, later calls are instant. |
| `Session.__init__() got an unexpected keyword argument` or unknown model | Your `rembg` version is older than the model name; update with the install cell or use `u2net`. |
| Colab disconnected | Everything in `/content` is lost. Save `cutouts.zip` to Drive with the optional cell. |
| `onnxruntime-gpu` errors | rembg works on plain CPU `onnxruntime`, which is what this notebook uses. A T4 is not needed. |

**Limits**

- The mask is a prediction: fine hair, transparent objects, motion blur and low-contrast subjects can leave halos or missing pieces. Check each cutout before using it.
- Backgrounds that contain a second salient object (another animal, a busy prop) can be kept by mistake.
- Very large photos are processed at the model's working resolution, so edges are softer than the original pixel grid.

---

## Local tests and development

The helpers only need NumPy, so they can be tested without rembg or a GPU:

```bash
pip install numpy
python -m unittest discover -s tests -t . -v      # 19 tests
python tools/build_notebook.py --check            # notebook is in sync with cutout.py
```

`tools/build_notebook.py` rebuilds `notebooks/background_removal_colab.ipynb` and embeds `cutout.py` verbatim. After editing `cutout.py`, run:

```bash
python tools/build_notebook.py
```

The rembg cells (model download, background removal) are written for Colab and are not executed by the local test suite or CI.

---

## Regenerating the README visuals

The images in the visual tour were produced locally on CPU with the real model:

```bash
pip install numpy pillow matplotlib rembg onnxruntime
python tools/make_demo.py
```

What it does:

1. Loads the `u2net` session (`rembg.new_session("u2net")`) — the first run downloads ~170 MB of weights.
2. Downloads the PyTorch demo dog photo and four [rembg example photos](https://github.com/danielgatis/rembg/tree/main/examples) into a temporary folder.
3. Runs `rembg.remove(..., post_process_mask=True)` and the `cutout.py` helpers (`alpha_bbox`, `trim_transparent`, `composite`, `make_checkerboard`, `contact_sheet`, `cutout_stats`).
4. Writes `docs/demo-cutout.png`, `docs/demo-trim.png` and `docs/demo-contact-sheet.png`.

`docs/architecture.svg` is hand-written SVG.

---

## Repository layout

```text
colab-background-removal/
  cutout.py                                  pure-NumPy helpers (alpha, trim, composite, contact sheet, stats)
  notebooks/background_removal_colab.ipynb   the Colab notebook (self-contained, cutout.py embedded)
  tools/build_notebook.py                    rebuilds the notebook; `--check` verifies it is in sync
  tools/make_demo.py                         regenerates docs/ with real rembg runs
  tests/test_cutout.py                       19 unit tests for the helpers
  docs/                                      architecture.svg + demo-cutout.png, demo-trim.png, demo-contact-sheet.png
  requirements.txt                           Colab pip requirements and optional alpha matting
  .github/workflows/ci.yml                   unittest + build_notebook.py --check on Python 3.11
```

---

## Licenses

- This repository's code: [MIT](LICENSE).
- `rembg`: MIT.
- Model weights have their own licenses: `u2net` is Apache-2.0, BiRefNet is MIT. Check the others before commercial use.
- The demo photos belong to their original sources (PyTorch hub demo image, rembg examples) and are only downloaded at run time.

---

## FAQ

**Do I need a GPU?** No. ONNX Runtime on CPU is fast enough for a handful of images; any Colab runtime works.

**Why is my PNG transparent in some viewers and white in others?** The cutout is a real RGBA PNG. Viewers that ignore alpha (or flatten on white) show white where it is transparent. Use the checkerboard preview or an image editor to confirm.

**The background was not fully removed / part of the subject is missing.** Try another model (`isnet-general-use`, `birefnet-general`), crop closer to the subject, or enable `alpha_matting=True` for hair. Check the `coverage` printed by `cutout_stats` to spot obviously wrong masks.

**How do I put the cutout on a new background?** `composite(rgba, (r, g, b))` for a solid colour, or `composite(rgba, background_rgb_array)` for an `H×W×3` image of the same size.

**Can I use it without Colab?** Yes — install the packages from `requirements.txt` and run the same calls (`rembg.remove`, then the `cutout.py` helpers) in any Python environment. `tools/make_demo.py` is a complete local example.

**Do I need to clone the repo to use the notebook?** No. `cutout.py` is embedded in the notebook, so the Colab link is enough.

---

## License

[MIT](LICENSE)
