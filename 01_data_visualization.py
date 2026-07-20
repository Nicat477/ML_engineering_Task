"""
Stage 1 — Basic data visualization and analysis.

Loads the crack image/mask dataset and produces:
  - A grid of sample image/mask pairs (overlay included).
  - Dataset-level stats: image count, resolution(s), crack pixel ratio (class
    imbalance), intensity histograms.

Edit IMAGES_DIR / MASKS_DIR to point at your unzipped Waverity dataset.
"""
import os
import glob
import numpy as np
import cv2
import matplotlib.pyplot as plt

IMAGES_DIR = r"C:\Users\user\Downloads\Conglomerate Concrete Crack Detection\Conglomerate Concrete Crack Detection\Train\images"
MASKS_DIR = r"C:\Users\user\Downloads\Conglomerate Concrete Crack Detection\Conglomerate Concrete Crack Detection\Train\masks"
OUT_DIR = "outputs"
N_SAMPLES_TO_SHOW = 6

os.makedirs(OUT_DIR, exist_ok=True)


def find_mask_for_image(image_path, masks_dir):
    """Match an image file to its mask, tolerating common naming conventions."""
    stem = os.path.splitext(os.path.basename(image_path))[0]
    candidates = [
        f"{stem}.png", f"{stem}.jpg", f"{stem}.tif",
        f"{stem}_mask.png", f"{stem}_label.png", f"{stem}_gt.png",
    ]
    for c in candidates:
        p = os.path.join(masks_dir, c)
        if os.path.exists(p):
            return p
    # fallback: any file in masks_dir containing the stem
    hits = glob.glob(os.path.join(masks_dir, f"*{stem}*"))
    return hits[0] if hits else None


def load_pairs(images_dir, masks_dir):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")
    image_paths = []
    for e in exts:
        image_paths.extend(glob.glob(os.path.join(images_dir, e)))
    pairs = []
    for ip in sorted(image_paths):
        mp = find_mask_for_image(ip, masks_dir)
        if mp is not None:
            pairs.append((ip, mp))
    return pairs


def main():
    pairs = load_pairs(IMAGES_DIR, MASKS_DIR)
    print(f"Found {len(pairs)} image/mask pairs.")
    if not pairs:
        print("No data found — check IMAGES_DIR / MASKS_DIR paths at the top "
              "of this script.")
        return

    sizes = []
    crack_ratios = []
    intensities = []

    for ip, mp in pairs:
        img = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        sizes.append(img.shape)
        bin_mask = (mask > 127).astype(np.uint8)
        crack_ratios.append(bin_mask.mean())
        intensities.append(img.mean())

    unique_sizes = sorted(set(sizes))
    print(f"Unique image resolutions: {unique_sizes[:10]} "
          f"{'...' if len(unique_sizes) > 10 else ''}")
    print(f"Mean crack-pixel ratio (class balance): "
          f"{np.mean(crack_ratios):.4f} "
          f"(i.e. cracks cover ~{np.mean(crack_ratios)*100:.2f}% of pixels on "
          f"average -> confirms strong class imbalance, relevant for choosing "
          f"the loss function in Stage 2)")
    print(f"Mean image intensity: {np.mean(intensities):.2f}")

    # --- Figure 1: sample grid ---
    n = min(N_SAMPLES_TO_SHOW, len(pairs))
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    for i in range(n):
        ip, mp = pairs[i]
        img = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        overlay[mask > 127] = [255, 60, 60]
        axes[i, 0].imshow(img, cmap="gray"); axes[i, 0].set_title("Image")
        axes[i, 1].imshow(mask, cmap="gray"); axes[i, 1].set_title("Mask")
        axes[i, 2].imshow(overlay); axes[i, 2].set_title("Overlay")
        for j in range(3):
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_sample_grid.png"), dpi=150)
    plt.close()

    # --- Figure 2: crack ratio histogram ---
    plt.figure(figsize=(6, 4))
    plt.hist(crack_ratios, bins=30)
    plt.xlabel("Crack pixel fraction per image")
    plt.ylabel("Count")
    plt.title("Class imbalance across dataset")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_crack_ratio_hist.png"), dpi=150)
    plt.close()

    print(f"Saved figures to {OUT_DIR}/01_sample_grid.png and "
          f"{OUT_DIR}/01_crack_ratio_hist.png")


if __name__ == "__main__":
    main()
