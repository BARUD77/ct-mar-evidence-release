"""Calibrate the metal-mask rule used for the 29 official AAPM cases, on TRAINING slices only.

Why: the challenge gives no metal mask. Our 29-case pipeline estimates it as
    binary_fill_holes(input >= T)   (T = 3072 HU so far, Dice ~0.79 vs the official masks)
and pastes metal back into that region. The official metal-integrity metric measures the metal in the output
(pixels above a per-case threshold near the implant), so the estimated mask is scored directly (Dice and volume).

Here every candidate rule  fill_holes(input >= T), then dilate/erode by k px  is compared with the TRUE metal
masks of randomly drawn training slices (grouped split v1 'train'; validation and test are not used). The
29 cases only supply their uncorrected inputs, to check that the metal values look like the training ones.

Pre-specified choice: the rule with the highest mean Dice (body and head weighted equally); ties within 0.002 ->
the smaller mean relative volume error.

Usage (repo root, cuda_test env, D: mounted):
    python calibrate_metal_mask.py
    python calibrate_metal_mask.py --self_test
"""
import argparse
import csv
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy import ndimage as ndi

REPO = os.path.dirname(os.path.abspath(__file__))
THRESHOLDS = (1500, 2000, 2500, 3000, 3072, 3500, 4000, 5000, 6000, 8000)
MORPH = (-1, 0, 1, 2)        # +k = erode k px, -1 = dilate 1 px, 0 = none (after hole filling)
CURRENT = (3072, 0)
STRUCT = ndi.generate_binary_structure(2, 1)


def estimate(ma_hu, t, k):
    m = ndi.binary_fill_holes(ma_hu >= t)
    if k > 0:
        m = ndi.binary_erosion(m, STRUCT, iterations=k)
    elif k < 0:
        m = ndi.binary_dilation(m, STRUCT, iterations=-k)
    return m


def scores(est, true):
    nt, ne = int(true.sum()), int(est.sum())
    inter = int((est & true).sum())
    dice = 2 * inter / (nt + ne) if nt + ne else 1.0
    vol = abs(1 - ne / nt) if nt else np.nan
    return dice, vol, ne > 0


def load2d(path):
    a = np.load(path).astype(np.float32)
    return a[..., 0] if a.ndim == 3 else a


def self_test():
    yy, xx = np.mgrid[:128, :128]
    true = ((xx - 64) ** 2 + (yy - 64) ** 2) <= 64                  # r = 8 px metal
    r = np.hypot(xx - 64, yy - 64)
    ma = np.where(true, 9000.0, 40.0 + 6000.0 * np.exp(-np.clip(r - 8, 0, None) / 1.0))   # blooming halo
    ok = True
    d_lo = scores(estimate(ma, 1500, 0), true)[0]
    d_hi = scores(estimate(ma, 8000, 0), true)[0]
    print(f"  blooming: low threshold Dice {d_lo:.3f} < high threshold Dice {d_hi:.3f}: "
          f"{'PASS' if d_lo < d_hi else 'FAIL'}")
    ok &= d_lo < d_hi
    good = scores(true, true)[0] == 1.0 and scores(estimate(ma, 8000, 1), true)[0] < 1.0
    print(f"  identical masks give Dice 1, erosion lowers it: {'PASS' if good else 'FAIL'}")
    ok &= good
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return ok


def load_29_inputs():
    class Np(pickle.Unpickler):
        ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}

        def find_class(self, module, name):
            if (module, name) in self.ALLOWED:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
    with open(os.path.join(REPO, "aapm_evaluation", "1_data_dicts", "wmetal.pkl"), "rb") as f:
        wm = Np(f).load()
    return {f"{i:02d}": np.asarray(wm[f"{i:02d}"], np.float32) for i in range(1, 30)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ma_dir", default=r"data_npy\input\MA_image")
    ap.add_argument("--mask_dir", default=r"data_npy\input\metal_mask")
    ap.add_argument("--split_file", default=os.path.join(REPO, "splits", "grouped_split_v1.csv"))
    ap.add_argument("--n_body", type=int, default=1500)
    ap.add_argument("--n_head", type=int, default=500)
    ap.add_argument("--out_dir", default=os.path.join(REPO, "evaluation_results_metal_mask"))
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(0 if self_test() else 1)

    rows = list(csv.DictReader(open(args.split_file)))
    rng = np.random.default_rng(0)
    picks = []
    for region, n in (("body", args.n_body), ("head", args.n_head)):
        ids = [int(r["id"]) for r in rows if r["region"] == region and r["split"] == "train"]
        picks += [(region, int(i)) for i in rng.choice(ids, size=min(n, len(ids)), replace=False)]
    print(f"training slices drawn: {len(picks)} (body {args.n_body}, head {args.n_head}); validation/test not used")

    rules = [(t, k) for t in THRESHOLDS for k in MORPH]
    res = {reg: {r: {"dice": [], "vol": [], "fp_empty": 0} for r in rules} for reg in ("body", "head")}
    n_empty = {"body": 0, "head": 0}
    metal_hu = {"body": [], "head": []}
    t0 = time.time()
    for n, (region, i) in enumerate(picks):
        ma = load2d(os.path.join(args.ma_dir, f"training_{region}_metalart_img{i}_512x512x1.npy"))
        true = load2d(os.path.join(args.mask_dir, f"training_{region}_metalonlymask_img{i}_512x512x1.npy")) > 0.5
        if not true.any():
            n_empty[region] += 1
        else:
            metal_hu[region].append(np.percentile(ma[true], [5, 50, 95]))
        for rule in rules:
            d, v, any_est = scores(estimate(ma, *rule), true)
            if true.any():
                res[region][rule]["dice"].append(d)
                res[region][rule]["vol"].append(v)
            elif any_est:
                res[region][rule]["fp_empty"] += 1
        if n % 250 == 0:
            print(f"  {n}/{len(picks)} ({time.time() - t0:.0f} s)", flush=True)

    # how do training metal values compare with the 29 inputs? (inputs only; no 29-case masks or GT used)
    inp = load_29_inputs()
    print("\nMetal values in TRAINING MA images (inside the true metal mask), median over slices of the "
          "5th / 50th / 95th percentile, HU:")
    for reg in ("body", "head"):
        a = np.array(metal_hu[reg])
        print(f"  {reg}: {np.median(a[:, 0]):.0f} / {np.median(a[:, 1]):.0f} / {np.median(a[:, 2]):.0f} "
              f"| slices without metal: {n_empty[reg]}")
    mx = np.array([v.max() for v in inp.values()])
    print(f"29 inputs: max HU per case median {np.median(mx):.0f} (min {mx.min():.0f}, max {mx.max():.0f}); "
          f"pixels >= 3072 HU per case: median {np.median([(v >= 3072).sum() for v in inp.values()]):.0f}")

    table = []
    for rule in rules:
        r = {"threshold_hu": rule[0], "morph": {-1: "dilate 1", 0: "none", 1: "erode 1", 2: "erode 2"}[rule[1]]}
        for reg in ("body", "head"):
            x = res[reg][rule]
            r[f"{reg}_dice"] = float(np.mean(x["dice"]))
            r[f"{reg}_vol_err"] = float(np.mean(x["vol"]))
            r[f"{reg}_fp_empty"] = x["fp_empty"]
        r["mean_dice"] = (r["body_dice"] + r["head_dice"]) / 2
        r["mean_vol_err"] = (r["body_vol_err"] + r["head_vol_err"]) / 2
        r["rule"] = rule
        table.append(r)
    best_d = max(r["mean_dice"] for r in table)
    best = min((r for r in table if r["mean_dice"] >= best_d - 0.002), key=lambda r: r["mean_vol_err"])
    cur = next(r for r in table if r["rule"] == CURRENT)

    print(f"\n{'threshold':>9} {'morph':>9} | {'body Dice':>9} {'vol err':>8} | {'head Dice':>9} {'vol err':>8} | "
          f"{'mean Dice':>9} {'vol err':>8}")
    for r in sorted(table, key=lambda r: -r["mean_dice"]):
        tag = "  <- chosen" if r is best else ("  <- current" if r is cur else "")
        print(f"{r['threshold_hu']:>9} {r['morph']:>9} | {r['body_dice']:>9.3f} {r['body_vol_err']:>8.3f} | "
              f"{r['head_dice']:>9.3f} {r['head_vol_err']:>8.3f} | {r['mean_dice']:>9.3f} {r['mean_vol_err']:>8.3f}{tag}")
    print(f"\nCHOSEN (pre-specified: max mean Dice, ties -> smaller volume error): threshold {best['threshold_hu']} HU, "
          f"{best['morph']} | mean Dice {best['mean_dice']:.3f} vs current {cur['mean_dice']:.3f}; "
          f"volume error {best['mean_vol_err']:.3f} vs {cur['mean_vol_err']:.3f}")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "calibration.json"), "w") as f:
        json.dump({"n_slices": len(picks), "chosen": {k: v for k, v in best.items() if k != "rule"},
                   "current": {k: v for k, v in cur.items() if k != "rule"},
                   "table": [{k: v for k, v in r.items() if k != "rule"} for r in table]}, f, indent=2)
    print(f"saved {os.path.join(args.out_dir, 'calibration.json')} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
