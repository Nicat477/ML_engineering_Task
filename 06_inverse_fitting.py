"""
Stage 6 — The inverse (backwards) task.

Given only the synthetic binary images from Stage 5 (no access to the
generating parameters), extract the crack pixel coordinates and fit:
  - a circle,   via the algebraic Kasa least-squares circle fit
  - a sine,     via scipy.optimize.curve_fit
whichever matches the "kind" recorded for that image (circle / sine /
combined / multi), then print recovered vs. ground-truth coefficients side by
side so the accuracy of the recovery can be judged directly.

Run 05_synthetic_cracks_generation.py first.
"""
import os
import json
import numpy as np
import cv2
from scipy.optimize import curve_fit

OUT_DIR = "outputs"


def load_crack_points(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(mask > 127)
    return xs.astype(float), ys.astype(float)


def fit_circle_kasa(xs, ys):
    """Algebraic (Kasa) least-squares circle fit:
    minimizes sum[(x-cx)^2+(y-cy)^2-r^2]^2 via a linear system.
    """
    A = np.stack([xs, ys, np.ones_like(xs)], axis=1)
    b = xs ** 2 + ys ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx = sol[0] / 2
    cy = sol[1] / 2
    r = np.sqrt(sol[2] + cx ** 2 + cy ** 2)
    return cx, cy, r


def sine_func(x, A, w, phi, y0):
    return A * np.sin(w * x + phi) + y0


def fit_sine(xs, ys):
    A0 = (ys.max() - ys.min()) / 2
    y0_0 = ys.mean()
    # rough frequency guess via zero-crossing count is unreliable for noisy
    # crack pixels, so we grid-search a small set of starting frequencies
    # and keep whichever converges with lowest residual.
    best = None
    for w0 in np.linspace(0.005, 0.15, 20):
        try:
            popt, _ = curve_fit(
                sine_func, xs, ys, p0=[A0, w0, 0.0, y0_0], maxfev=5000)
            resid = np.sum((sine_func(xs, *popt) - ys) ** 2)
            if best is None or resid < best[1]:
                best = (popt, resid)
        except Exception:
            continue
    return best[0]  # A, w, phi, y0


def fit_combined(xs, ys):
    """For a circle+sine combined crack: first fit a circle to get a
    baseline arc, then fit the residual (ys - y_circle_arc) as a sine."""
    cx, cy, r = fit_circle_kasa(xs, ys)
    dx = xs - cx
    inside = np.abs(dx) <= r
    xs_i, ys_i, dx_i = xs[inside], ys[inside], dx[inside]
    y_circle = cy - np.sqrt(np.maximum(r ** 2 - dx_i ** 2, 0))
    residual = ys_i - y_circle
    try:
        A, w, phi, y0 = fit_sine(xs_i, residual + residual.mean() * 0)
        # re-center y0 near 0 since residual should oscillate around ~0
    except Exception:
        A, w, phi, y0 = (np.nan,) * 4
    return dict(circle=(cx, cy, r), sine=(A, w, phi, y0))


def main():
    with open(os.path.join(OUT_DIR, "05_ground_truth.json")) as f:
        gt = json.load(f)

    print(f"{'file':30s} {'kind':10s} recovered vs. ground truth")
    print("-" * 90)

    for fname, info in gt.items():
        kind = info["kind"]
        params = info["params"]
        path = os.path.join(OUT_DIR, fname)
        xs, ys = load_crack_points(path)

        if kind == "circle":
            cx, cy, r = fit_circle_kasa(xs, ys)
            print(f"{fname:30s} {kind:10s} "
                  f"cx: fit={cx:8.2f} true={params['cx']:8.2f} | "
                  f"cy: fit={cy:8.2f} true={params['cy']:8.2f} | "
                  f"r: fit={r:8.2f} true={params['r']:8.2f}")

        elif kind == "sine":
            A, w, phi, y0 = fit_sine(xs, ys)
            print(f"{fname:30s} {kind:10s} "
                  f"A: fit={A:7.2f} true={params['amplitude']:7.2f} | "
                  f"w: fit={w:7.4f} true={params['freq']:7.4f} | "
                  f"y0: fit={y0:7.2f} true={params['y0']:7.2f}")
            # phase is only meaningful mod 2*pi and can absorb a sign flip
            # with frequency, so it's reported but not the headline metric.
            print(f"{'':30s} {'':10s} phi: fit={phi % (2*np.pi):7.4f} "
                  f"true={params['phase'] % (2*np.pi):7.4f} (mod 2*pi)")

        elif kind == "combined":
            result = fit_combined(xs, ys)
            cx, cy, r = result["circle"]
            A, w, phi, y0 = result["sine"]
            true_c = params["circle"]
            true_s = params["sine"]
            print(f"{fname:30s} {kind:10s} circle -> "
                  f"cx: fit={cx:7.2f} true={true_c['cx']:7.2f} | "
                  f"cy: fit={cy:7.2f} true={true_c['cy']:7.2f} | "
                  f"r: fit={r:7.2f} true={true_c['r']:7.2f}")
            print(f"{'':30s} {'':10s} sine   -> "
                  f"A: fit={A:7.2f} true={true_s['amplitude']:7.2f} | "
                  f"w: fit={w:7.4f} true={true_s['freq']:7.4f}")

        elif kind == "multi":
            # Separate the two cracks with connected-components, then fit
            # each with the appropriate model based on shape heuristics.
            mask = (cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            n_labels, labels = cv2.connectedComponents(mask, connectivity=8)
            print(f"{fname:30s} {kind:10s} found {n_labels - 1} components")
            for lbl in range(1, n_labels):
                ys_l, xs_l = np.where(labels == lbl)
                xs_l, ys_l = xs_l.astype(float), ys_l.astype(float)
                # heuristic: high curvature / short x-range -> circle-like;
                # else try sine. We just try both and keep the better R^2.
                cx, cy, r = fit_circle_kasa(xs_l, ys_l)
                # branch-independent residual: distance of each point to the
                # fitted center vs. the fitted radius (avoids assuming which
                # arc half — upper or lower — the crack sits on)
                dist_to_center = np.sqrt((xs_l - cx) ** 2 + (ys_l - cy) ** 2)
                circle_resid = np.sum((dist_to_center - r) ** 2)
                try:
                    A, w, phi, y0 = fit_sine(xs_l, ys_l)
                    sine_resid = np.sum((sine_func(xs_l, A, w, phi, y0) - ys_l) ** 2)
                except Exception:
                    sine_resid = np.inf
                if circle_resid < sine_resid:
                    print(f"{'':30s} {'':10s} component {lbl}: circle fit "
                          f"cx={cx:.2f} cy={cy:.2f} r={r:.2f}")
                else:
                    print(f"{'':30s} {'':10s} component {lbl}: sine fit "
                          f"A={A:.2f} w={w:.4f} y0={y0:.2f}")

    print("\nInterpretation: recovered coefficients should closely match the "
          "ground-truth generating parameters for pure circle/sine cracks "
          "(this validates the forward model). The combined and multi cases "
          "show where the inverse problem gets harder — component separation "
          "and residual decomposition introduce more error, which is worth "
          "discussing explicitly in the presentation.")


if __name__ == "__main__":
    main()
