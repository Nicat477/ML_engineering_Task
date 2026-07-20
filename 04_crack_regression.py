"""
Stage 4 — Take (at least) three mask samples and describe each crack through a
mathematical equation via regression, then interpret the result.

Approach:
  1. Skeletonize the binary mask -> a 1-pixel-wide centerline of the crack.
  2. Order the skeleton pixels along the crack's dominant axis (PCA) so we get
     a clean 1D parametrization instead of a scattered point cloud.
  3. Fit a polynomial y = a_n x^n + ... + a_1 x + a_0 (degree chosen by
     cross-validated R^2, capped at 4) in the rotated (PCA) frame.
  4. Report the coefficients, R^2, and a plain-language interpretation
     (straightness, curvature direction, steepness).

If you don't have MASK_PATHS filled in yet with real files, running this file
directly falls back to a demo on synthetically generated crack masks (see
05_synthetic_cracks_generation.py) purely so you can see the method work
end-to-end before pointing it at your real data.
"""
import os
import numpy as np
import cv2
from skimage.morphology import skeletonize
import matplotlib.pyplot as plt

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

import glob
MASK_PATHS = glob.glob(
    r"C:\Users\user\Downloads\Conglomerate Concrete Crack Detection\Conglomerate Concrete Crack Detection\Train\masks\*"
)[:3]


def get_ordered_centerline(mask_bin):
    """Skeletonize + PCA-order the crack pixels into (u, v) coordinates where
    u is the position along the crack's principal axis and v is the lateral
    deviation — this is what we regress v = f(u) on."""
    skel = skeletonize(mask_bin.astype(bool))
    ys, xs = np.where(skel)
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    if len(pts) < 5:
        return None, None, None

    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, np.argmax(eigvals)]  # main direction of the crack

    u = centered @ principal
    perp = np.array([-principal[1], principal[0]])
    v = centered @ perp

    order = np.argsort(u)
    return u[order], v[order], mean


def fit_best_polynomial(u, v, max_degree=4):
    """Pick the polynomial degree (1..max_degree) with the best held-out R^2
    via a simple train/test split, to avoid overfitting a noisy skeleton."""
    n = len(u)
    idx = np.arange(n)
    rng = np.random.default_rng(0)
    rng.shuffle(idx)
    split = int(n * 0.8)
    train_idx, test_idx = idx[:split], idx[split:]

    best_deg, best_r2, best_coefs = 1, -np.inf, None
    for deg in range(1, max_degree + 1):
        if split <= deg + 1:
            continue
        coefs = np.polyfit(u[train_idx], v[train_idx], deg)
        pred = np.polyval(coefs, u[test_idx])
        ss_res = np.sum((v[test_idx] - pred) ** 2)
        ss_tot = np.sum((v[test_idx] - v[test_idx].mean()) ** 2) + 1e-9
        r2 = 1 - ss_res / ss_tot
        if r2 > best_r2:
            best_deg, best_r2, best_coefs = deg, r2, coefs

    # refit on all data at the chosen degree for the final reported equation
    final_coefs = np.polyfit(u, v, best_deg)
    pred_all = np.polyval(final_coefs, u)
    ss_res = np.sum((v - pred_all) ** 2)
    ss_tot = np.sum((v - v.mean()) ** 2) + 1e-9
    final_r2 = 1 - ss_res / ss_tot
    return best_deg, final_coefs, final_r2


def interpret(degree, coefs, r2):
    lines = [f"Degree-{degree} polynomial fit, R^2 = {r2:.4f}."]
    if degree == 1:
        slope = coefs[0]
        lines.append(f"Crack is essentially a straight line with slope "
                      f"{slope:.4f} in the PCA-aligned frame -> a near-linear "
                      f"(planar) fracture.")
    else:
        leading = coefs[0]
        curv_dir = "concave up" if leading > 0 else "concave down"
        lines.append(f"Leading coefficient {leading:.5f} ({curv_dir} in the "
                      f"PCA frame) -> the crack has measurable curvature, "
                      f"consistent with a curved/branching fracture rather "
                      f"than a straight one.")
    if r2 < 0.7:
        lines.append("Relatively low R^2 suggests the crack is irregular or "
                      "possibly branched/discontinuous — a single polynomial "
                      "in one axis is a simplification; consider a parametric "
                      "spline (u(t), v(t)) for such cases.")
    return " ".join(lines)


def process_mask(mask_path, name):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask_bin = (mask > 127).astype(np.uint8)
    u, v, mean = get_ordered_centerline(mask_bin)
    if u is None:
        print(f"[{name}] Not enough crack pixels found, skipping.")
        return None

    degree, coefs, r2 = fit_best_polynomial(u, v)
    equation = " + ".join(
        [f"({c:.5g})*u^{degree - i}" if degree - i > 0 else f"({c:.5g})"
         for i, c in enumerate(coefs)]
    )
    print(f"\n[{name}] Fitted equation (in PCA frame): v(u) = {equation}")
    print(f"[{name}] {interpret(degree, coefs, r2)}")

    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(mask_bin, cmap="gray")
    ax[0].set_title(f"{name} — mask")
    ax[0].axis("off")
    ax[1].scatter(u, v, s=2, label="skeleton points")
    u_line = np.linspace(u.min(), u.max(), 200)
    ax[1].plot(u_line, np.polyval(coefs, u_line), color="red",
               label=f"deg-{degree} fit")
    ax[1].set_title(f"Regression (R^2={r2:.3f})")
    ax[1].legend()
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"04_regression_{name}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[{name}] Saved figure to {out_path}")
    return degree, coefs, r2


def demo_mode():
    """Runs on synthetically generated cracks so the method can be verified
    without the real dataset."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "synth", "05_synthetic_cracks_generation.py")
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)

    demo_masks = [
        synth.generate_circle_crack(256, cx=90, cy=190, r=130,
                                     theta_range=(0.2, 1.8), thickness=2),
        synth.generate_sine_crack(256, amplitude=25, freq=0.03, phase=0.5,
                                   thickness=2),
        synth.generate_combined_crack(
            256,
            circle_params=dict(cx=80, cy=200, r=150),
            sine_params=dict(amplitude=15, freq=0.05, phase=1.0),
            thickness=2),
    ]
    names = ["demo_circle", "demo_sine", "demo_combined"]
    for mask, name in zip(demo_masks, names):
        path = os.path.join(OUT_DIR, f"{name}_mask.png")
        cv2.imwrite(path, mask * 255)
        process_mask(path, name)


if __name__ == "__main__":
    valid_paths = [p for p in MASK_PATHS if os.path.exists(p)]
    if len(valid_paths) >= 3:
        for p in valid_paths:
            process_mask(p, os.path.splitext(os.path.basename(p))[0])
    else:
        print("MASK_PATHS not filled in with 3+ real files — running DEMO "
              "mode on synthetic cracks so you can see the method work. "
              "Fill in MASK_PATHS with real dataset files to use on your "
              "actual data.")
        demo_mode()
