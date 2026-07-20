"""
Stage 0 — Inspect your raw data folder before touching any other script.

This scans a folder recursively and reports:
  - subfolder structure
  - file counts by extension, per subfolder
  - image dimensions found (sampling a few files)
  - a guess at which subfolder(s) hold "images" vs "masks", based on whether
    files are binary (0/255-ish) or grayscale/color photos
  - whether filenames look pairable (same stem in two different folders)

Usage:
    python 00_inspect_data.py /path/to/your/data/folder

Run this FIRST. Its printed report tells you exactly what to type into
IMAGES_DIR / MASKS_DIR (or TRAIN_.../TEST_...) at the top of the other
scripts — no guessing needed.
"""
import os
import sys
from collections import defaultdict
import numpy as np
import cv2

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def scan_folder(root):
    tree = defaultdict(lambda: defaultdict(int))
    all_files = defaultdict(list)  # folder -> list of file paths
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in IMAGE_EXTS:
                tree[dirpath][ext] += 1
                all_files[dirpath].append(os.path.join(dirpath, fn))
    return tree, all_files


def looks_binary(path, sample_max=200000):
    """Heuristic: masks are (near-)binary — mostly near-black or near-white
    pixels — even after JPEG compression blurs exact edge values. Raw images
    have a broad, continuous grayscale/color histogram."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    near_extreme = np.mean((img < 25) | (img > 230))
    return near_extreme > 0.9


def guess_role(dirpath, files):
    sample = files[: min(20, len(files))]
    binary_flags = [looks_binary(f) for f in sample]
    binary_flags = [b for b in binary_flags if b is not None]
    if not binary_flags:
        return "unknown (couldn't read any file)"
    frac_binary = sum(binary_flags) / len(binary_flags)
    if frac_binary > 0.7:
        return "MASKS (mostly binary images -> likely labels)"
    elif frac_binary < 0.3:
        return "IMAGES (grayscale/continuous intensities -> likely raw data)"
    else:
        return "MIXED / UNCLEAR (manually check a few files)"


def sample_dimensions(files, n=5):
    dims = set()
    for f in files[:n]:
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            dims.add(img.shape)
    return dims


def check_pairability(all_files):
    """For every pair of folders, check what fraction of stems match, after
    stripping common mask-naming suffixes (e.g. img01.png vs
    img01_mask.png)."""
    suffixes = ["_mask", "_label", "_labels", "_gt", "_seg", "_segmentation"]

    def norm_stem(path):
        stem = os.path.splitext(os.path.basename(path))[0]
        low = stem.lower()
        for s in suffixes:
            if low.endswith(s):
                return stem[: -len(s)]
        return stem

    folders = list(all_files.keys())
    results = []
    for i in range(len(folders)):
        for j in range(i + 1, len(folders)):
            f1, f2 = folders[i], folders[j]
            stems1 = {norm_stem(p) for p in all_files[f1]}
            stems2 = {norm_stem(p) for p in all_files[f2]}
            if not stems1 or not stems2:
                continue
            overlap = len(stems1 & stems2)
            frac = overlap / min(len(stems1), len(stems2))
            if frac > 0.3:  # worth reporting
                results.append((f1, f2, overlap, frac))
    return results


def main():
    if len(sys.argv) < 2:
        print("Usage: python 00_inspect_data.py /path/to/data/folder")
        sys.exit(1)
    root = sys.argv[1]
    if not os.path.isdir(root):
        print(f"'{root}' is not a folder.")
        sys.exit(1)

    tree, all_files = scan_folder(root)
    if not tree:
        print(f"No image files (extensions {IMAGE_EXTS}) found under {root}.")
        print("If your files use a different extension, tell me and I'll "
              "adjust IMAGE_EXTS.")
        return

    print(f"Scanned: {root}\n")
    print("=" * 70)
    print("FOLDER STRUCTURE")
    print("=" * 70)
    for folder, exts in tree.items():
        rel = os.path.relpath(folder, root)
        total = sum(exts.values())
        ext_str = ", ".join(f"{e}:{c}" for e, c in exts.items())
        print(f"  {rel:40s} {total:5d} files  ({ext_str})")

    print("\n" + "=" * 70)
    print("ROLE GUESS + SAMPLE DIMENSIONS PER FOLDER")
    print("=" * 70)
    for folder, files in all_files.items():
        rel = os.path.relpath(folder, root)
        role = guess_role(folder, files)
        dims = sample_dimensions(files)
        print(f"  {rel:40s} -> {role}")
        print(f"  {'':40s}    sample dimensions seen: {dims}")

    print("\n" + "=" * 70)
    print("LIKELY IMAGE<->MASK FOLDER PAIRINGS (by matching filename stems)")
    print("=" * 70)
    pairs = check_pairability(all_files)
    if not pairs:
        print("  No two folders share >30% matching filenames. Your images "
              "and masks might be named differently (e.g. img_01.png vs "
              "img_01_mask.png still counts as matching stems only if you "
              "strip suffixes — if this shows nothing, check filenames "
              "manually with: ls <folder> | head -20 for two folders you "
              "suspect are paired.")
    else:
        for f1, f2, overlap, frac in sorted(pairs, key=lambda x: -x[3]):
            print(f"  {os.path.relpath(f1, root)}  <->  "
                  f"{os.path.relpath(f2, root)}   "
                  f"({overlap} matching stems, {frac*100:.0f}% overlap)")

    print("\n" + "=" * 70)
    print("NEXT STEP")
    print("=" * 70)
    print("Take the folder(s) marked IMAGES and MASKS above and set:")
    print("  IMAGES_DIR = '<that path>'")
    print("  MASKS_DIR  = '<that path>'")
    print("at the top of 01_data_visualization.py, 03_train_and_evaluate.py, "
          "etc. If train/test are already split into separate subfolders, "
          "use the TRAIN_/TEST_ variants in 03_train_and_evaluate.py.")


if __name__ == "__main__":
    main()
