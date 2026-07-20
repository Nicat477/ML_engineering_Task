"""
Stage 5 — Create 10 synthetic binary images where a line of 1s represents a
crack and 0 represents background, using:
  - the general circle equation:  (x - cx)^2 + (y - cy)^2 = r^2
  - a sine function:              y = A * sin(w * x + phi) + y0
  - combinations of both (single and multiple functions per image)

Ground-truth parameters used to generate each image are saved to
outputs/05_ground_truth.json so Stage 6 (inverse fitting) can compare its
recovered coefficients against them.
"""
import os
import json
import numpy as np
import cv2

SIZE = 256
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def _draw_points(mask, xs, ys, thickness=2):
    xs = np.round(xs).astype(int)
    ys = np.round(ys).astype(int)
    valid = (xs >= 0) & (xs < mask.shape[1]) & (ys >= 0) & (ys < mask.shape[0])
    xs, ys = xs[valid], ys[valid]
    for x, y in zip(xs, ys):
        cv2.circle(mask, (x, y), thickness // 2, 1, -1)
    return mask


def generate_circle_crack(size, cx, cy, r, theta_range=(0, np.pi), thickness=2):
    """A crack following an arc of a circle: (x-cx)^2+(y-cy)^2=r^2."""
    mask = np.zeros((size, size), dtype=np.uint8)
    theta = np.linspace(theta_range[0], theta_range[1], 2000)
    xs = cx + r * np.cos(theta)
    ys = cy + r * np.sin(theta)
    return _draw_points(mask, xs, ys, thickness)


def generate_sine_crack(size, amplitude, freq, phase, y0=None, thickness=2):
    """A crack following y = A*sin(w*x + phi) + y0."""
    mask = np.zeros((size, size), dtype=np.uint8)
    if y0 is None:
        y0 = size / 2
    xs = np.arange(0, size, 0.5)
    ys = amplitude * np.sin(freq * xs + phase) + y0
    return _draw_points(mask, xs, ys, thickness)


def generate_combined_crack(size, circle_params, sine_params, thickness=2):
    """A single crack: sine wave riding on top of a circular arc trajectory,
    y(x) = y_circle(x) + A*sin(w*x+phi)  — i.e. a genuine combination of both
    functions describing ONE crack (not just two separate cracks)."""
    mask = np.zeros((size, size), dtype=np.uint8)
    cx, cy, r = circle_params["cx"], circle_params["cy"], circle_params["r"]
    A = sine_params["amplitude"]
    w = sine_params["freq"]
    phi = sine_params["phase"]

    xs = np.arange(max(cx - r, 0), min(cx + r, size), 0.5)
    dx = xs - cx
    valid = np.abs(dx) <= r
    xs = xs[valid]
    dx = dx[valid]
    y_circle = cy - np.sqrt(np.maximum(r ** 2 - dx ** 2, 0))  # upper arc
    ys = y_circle + A * np.sin(w * xs + phi)
    return _draw_points(mask, xs, ys, thickness)


def generate_multi_function_crack(size, funcs, thickness=2):
    """Multiple independent cracks (each its own function) in one image."""
    mask = np.zeros((size, size), dtype=np.uint8)
    for kind, params in funcs:
        if kind == "circle":
            sub = generate_circle_crack(size, thickness=thickness, **params)
        elif kind == "sine":
            sub = generate_sine_crack(size, thickness=thickness, **params)
        else:
            raise ValueError(kind)
        mask = np.maximum(mask, sub)
    return mask


def _random_visible_circle(rng, size, min_pixels=200, max_tries=200):
    """Sample (cx, cy, r, theta_range) params for an arc that actually lands
    on the canvas with enough pixels to be fittable."""
    for _ in range(max_tries):
        cx = rng.uniform(0.1 * size, 0.9 * size)
        cy = rng.uniform(0.1 * size, 0.9 * size)
        r = rng.uniform(0.3 * size, 0.7 * size)
        t0 = rng.uniform(0, 2 * np.pi)
        t1 = t0 + rng.uniform(1.0, 2.2)
        params = dict(cx=cx, cy=cy, r=r, theta_range=(t0, t1))
        mask = generate_circle_crack(size, thickness=2, **params)
        if mask.sum() >= min_pixels:
            return params, mask
    raise RuntimeError("Could not sample a visible circle arc")


def main():
    rng = np.random.default_rng(42)
    dataset = []

    # 1-3: pure circle-arc cracks, varying r/center
    for i in range(3):
        params, mask = _random_visible_circle(rng, SIZE)
        dataset.append(("circle", params, mask))

    # 4-6: pure sine cracks, varying amplitude/frequency/phase
    for i in range(3):
        params = dict(
            amplitude=rng.uniform(10, 35),
            freq=rng.uniform(0.01, 0.08),
            phase=rng.uniform(0, 2 * np.pi),
            y0=rng.uniform(80, 176),
        )
        mask = generate_sine_crack(SIZE, thickness=2, **params)
        dataset.append(("sine", params, mask))

    # 7-8: combined single crack (circle arc + sine ripple on it)
    for i in range(2):
        for _ in range(200):
            circle_p = dict(cx=rng.uniform(0.1 * SIZE, 0.6 * SIZE),
                             cy=rng.uniform(0.5 * SIZE, 0.9 * SIZE),
                             r=rng.uniform(0.5 * SIZE, 0.9 * SIZE))
            sine_p = dict(amplitude=rng.uniform(8, 20),
                           freq=rng.uniform(0.02, 0.06),
                           phase=rng.uniform(0, 2 * np.pi))
            mask = generate_combined_crack(SIZE, circle_p, sine_p, thickness=2)
            if mask.sum() >= 200:
                break
        dataset.append(("combined", {"circle": circle_p, "sine": sine_p}, mask))

    # 9-10: multiple independent cracks in the same image
    for i in range(2):
        for _ in range(200):
            f1_params = dict(cx=rng.uniform(0.15 * SIZE, 0.45 * SIZE),
                              cy=rng.uniform(0.15 * SIZE, 0.45 * SIZE),
                              r=rng.uniform(0.2 * SIZE, 0.45 * SIZE),
                              theta_range=(0, rng.uniform(1.2, 2.5)))
            f1 = ("circle", f1_params)
            f2 = ("sine", dict(amplitude=rng.uniform(10, 25),
                                freq=rng.uniform(0.02, 0.06),
                                phase=rng.uniform(0, 2 * np.pi),
                                y0=rng.uniform(150, 220)))
            mask = generate_multi_function_crack(SIZE, [f1, f2], thickness=2)
            circ_only = generate_circle_crack(SIZE, thickness=2, **f1_params)
            if mask.sum() >= 200 and circ_only.sum() >= 100:
                break
        dataset.append(("multi", {"f1": f1, "f2": f2}, mask))

    ground_truth = {}
    for idx, (kind, params, mask) in enumerate(dataset, start=1):
        fname = f"synthetic_{idx:02d}_{kind}.png"
        cv2.imwrite(os.path.join(OUT_DIR, fname), mask * 255)
        ground_truth[fname] = {"kind": kind, "params": _jsonify(params)}
        print(f"Saved {fname}  (kind={kind})")

    with open(os.path.join(OUT_DIR, "05_ground_truth.json"), "w") as f:
        json.dump(ground_truth, f, indent=2)
    print(f"\nSaved ground-truth parameters to "
          f"{OUT_DIR}/05_ground_truth.json")


def _jsonify(obj):
    """Recursively convert numpy types to native Python for json.dump."""
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


if __name__ == "__main__":
    main()
