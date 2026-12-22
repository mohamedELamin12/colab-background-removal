# colab-background-removal

Remove the background from photos in Google Colab and export transparent PNG
cutouts.

| Step | Tool |
| --- | --- |
| Background removal | [`rembg`](https://github.com/danielgatis/rembg) with the `u2net` model (ONNX Runtime) |
| Alpha compositing, trimming, checkerboard preview, contact sheet | `cutout.py` (pure NumPy, unit-tested) |

`rembg` runs on ONNX Runtime, which is fast on CPU for a handful of images, so
a GPU is **not** required. Any Colab runtime works.

## Open in Colab

1. Push this repository to GitHub.
2. Open `notebooks/background_removal_colab.ipynb` in Colab. Direct link once
   pushed:

   ```text
   https://colab.research.google.com/github/<your-username>/colab-background-removal/blob/main/notebooks/background_removal_colab.ipynb
   ```

3. Run the cells from top to bottom. By default the notebook downloads a demo
   dog photo; set `USE_SAMPLE = False` to upload your own images.

## What the notebook does

1. Installs `rembg` and `onnxruntime`.
2. Loads a rembg session (`u2net` by default).
3. Removes the background of the first image and prints timing, size,
   foreground coverage and the visible bounding box.
4. Shows the cutout on a checkerboard (transparency) and on a solid colour.
5. Trims the transparent border and saves `cutout_<name>.png` (RGBA).
6. Processes every uploaded image, shows a contact sheet of cutouts and writes
   `cutouts.zip`.
7. Optional cell to copy the cutouts to Google Drive.

## Model options

| `MODEL_NAME` | Speed | Notes |
| --- | --- | --- |
| `u2net` (default) | fast | solid general-purpose model, ~170 MB download |
| `u2netp` | fastest | smaller, lower quality |
| `isnet-general-use` | medium | sharper edges on hair and fine detail |
| `birefnet-general` | slow | best quality; available in recent rembg versions (~1 GB) |

The first call downloads the weights and caches them in the Colab runtime.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `MODEL_NAME` | `"u2net"` | rembg model to load. |
| `USE_SAMPLE` | `True` | Use the demo dog photo instead of uploading. |
| `COMPOSITE_COLOR` | `(28, 78, 216)` | Colour used for the flattened preview. |
| `TRIM_PAD` | `8` | Transparent padding kept around the trimmed subject. |

For hair and fur, try `alpha_matting=True` in `remove_background` after
`%pip install -q pymatting` (slower, softer edges).

## What's in the helper module (`cutout.py`)

| Function | Purpose |
| --- | --- |
| `apply_alpha_mask(rgb, mask)` | Combine RGB and a boolean / 0..255 / 0..1 mask into RGBA uint8. |
| `alpha_bbox(alpha, threshold)` | Bounding box `(x1, y1, x2, y2)` of visible pixels (x2/y2 exclusive). |
| `trim_transparent(rgba, threshold, pad)` | Crop an RGBA image to its visible bounding box. |
| `composite(rgba, background)` | Flatten RGBA over a solid colour (RGB or RGBA) or an HxWx3 image. |
| `make_checkerboard(height, width, cell)` | Grey/white checkerboard for previewing transparency. |
| `resize_nearest(image, (w, h))` | Nearest-neighbour resize for thumbnails. |
| `contact_sheet(images, cols, cell, pad)` | Letterboxed grid of thumbnails; RGBA is flattened first. |
| `cutout_stats(rgba)` | Size, foreground coverage, solid fraction and visible bbox. |

## Licenses

- `rembg`: MIT.
- Model weights have their own licenses: u2net is Apache-2.0, BiRefNet is MIT.
  Check the others before commercial use.

## Repository layout

```text
colab-background-removal/
  cutout.py                            pure-NumPy helpers (alpha, trim, composite, contact sheet)
  notebooks/background_removal_colab.ipynb  the Colab notebook (self-contained)
  tools/build_notebook.py              rebuilds the notebook; embeds cutout.py verbatim
  tests/test_cutout.py                 unit tests for the helpers
  requirements.txt
```

The notebook embeds `cutout.py` so it works standalone in Colab. If you edit
`cutout.py`, rebuild the notebook:

```bash
python tools/build_notebook.py
```

## Local tests

The helpers only need NumPy, so they can be tested without rembg or a GPU:

```bash
pip install numpy
python -m unittest discover -s tests -t . -v
python tools/build_notebook.py --check
```

The rembg cells (model download, background removal) are written for Colab
and are not executed by the local test suite.

## License

[MIT](LICENSE)
