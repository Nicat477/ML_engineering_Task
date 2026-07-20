# Waverity Crack Detection Task — Practical Part

This project solves every bullet of the "Practical" section of the task:

1. `00_inspect_data.py` — point this at your raw data folder first; it
   auto-detects which subfolders are images vs. masks, checks resolutions,
   and reports how well filenames pair up, so you know exactly what to put
   in `IMAGES_DIR` / `MASKS_DIR` below.
2. `01_data_visualization.py` — load the dataset, visualize images/masks, basic stats.
2. `02_unet_model.py` — U-Net architecture (PyTorch) for crack segmentation.
3. `03_train_and_evaluate.py` — trains the U-Net, benchmarks on test data, reports
   accuracy/IoU/Dice, discusses room for improvement.
4. `04_crack_regression.py` — takes 3+ real mask samples and fits a mathematical
   equation (polynomial regression) to each crack's centerline, with interpretation.
5. `05_synthetic_cracks_generation.py` — generates 10 synthetic binary crack images
   using circle equations and sine functions (single and combined).
6. `06_inverse_fitting.py` — the inverse task: recovers the generating equation's
   coefficients from the synthetic images and compares them to ground truth.

## Data folder structure expected

Download and unzip the SharePoint data, then arrange it (or symlink it) like this:

```
data/
  images/   <- raw borehole images (e.g. .png, .jpg, .tif)
  masks/    <- binary masks, same filenames as images, 1 = crack, 0 = background
```

If your unzipped data uses different folder names (e.g. `train/`, `test/`,
`labels/`), just edit the `IMAGES_DIR` / `MASKS_DIR` constants at the top of each
script — everything else works unchanged. Filenames don't need to match exactly;
the loader also handles the common case where the mask has a suffix like
`_mask.png`.

## Setup

```bash
pip install -r requirements.txt
```

## Run order

```bash
python 01_data_visualization.py
python 03_train_and_evaluate.py      # imports 02_unet_model.py
python 04_crack_regression.py
python 05_synthetic_cracks_generation.py
python 06_inverse_fitting.py
```

Scripts 05 and 06 need **no real data** — they are self-contained and were already
run to verify correctness (see `outputs/` for sample results and figures you can
drop straight into your slides).

## Notes for the presentation

- Stage 2 (CNN): report pixel accuracy, IoU, and Dice score on the held-out test
  set; a confusion matrix or a few overlay images (prediction vs ground truth)
  make a strong slide. "Room for improvement" talking points are listed at the
  bottom of `03_train_and_evaluate.py` and echoed in this README's last section.
- Stage 3 (regression): for each of the 3 masks, show the mask, the extracted
  crack centerline points, and the fitted polynomial curve overlaid — plus the
  fitted coefficients and R².
- Stage 4/5 (synthetic + inverse): show 2–3 example generated images (circle-only,
  sine-only, combined), then the recovered vs. ground-truth coefficients in a
  small table. This is the easiest "wow" slide since the numbers should match
  almost exactly.

## Room for improvement (CNN), to mention in the talk

- More training data / augmentation (rotation, flips, elastic deformation,
  brightness jitter) since borehole images are rotation-invariant.
- Class imbalance handling (cracks are a small minority of pixels) via weighted
  BCE, Dice loss, or focal loss instead of plain BCE.
- Deeper/pretrained encoder (e.g. ResNet encoder + U-Net decoder) if data allows.
- Post-processing: morphological thinning/closing on predicted masks, or CRF
  refinement, to clean up fragmented crack predictions.
- Multi-scale training or patch-based training if source images are large.
- Better evaluation: report per-image IoU distribution, not just the mean, since
  crack detection is very sensitive to a few outlier images.
