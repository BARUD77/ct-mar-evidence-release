"""Step-1 data audit on the REAL training data (run in Colab; CPU is enough). No models, no training.

Uses ONLY the train/val split built by baselines/common/data.py, i.e. the exact split of the reported runs.
The test set is never read.

It answers four questions:
  A. Noise. How noisy is the target (GT), and how much of its fine-scale content is shared with the MA input?
     Measured far from metal, in flat soft tissue of the GT, in distance-to-metal bands, on hp = high-pass
     (image minus Gaussian blur, sigma 2 px) with robust (MAD-based) variances. Model GT = S + n_gt,
     MA = S + n_ma (+ artifacts), S = content shared by both (e.g. noise/texture of the source scan):
       shared        cov  = (var hp GT + var hp MA - var hp(MA - GT)) / 2      (predictable from MA)
       unpredictable var hp GT - cov                                         (an irreducible error floor)
       corr(hp MA, hp GT) is also reported, at 2 px and 1 px high-pass.
  B. Flat-tissue SSIM limit. SSIM structure term of the best possible prediction (S) against the noisy target
     in a flat window, with the trainer's SSIM constants: (2 cov + C2) / (2 cov + unpredictable + C2).
     It isolates what target noise alone costs; edges and air are not included, so it is not a whole-image
     ceiling. The high-pass underestimates low-frequency noise, so the limit is optimistic.
  C. Coverage. Fraction of each image that is patient, per region.
  D. Leakage evidence (cannot prove absence: filenames carry no patient ID).
       - exact duplicate GT / MA arrays (md5)
       - nearest training neighbour of every validation target (NCC of 64x64 thumbnails), against a null of
         random same-region pairs
       - full-resolution check of the closest pairs: identical / same anatomy re-simulated / close / weak
       - do consecutive img IDs look like neighbouring slices? (consecutive-ID similarity vs the null)
       - candidate groups (union-find on near-duplicate edges) for a later grouped split

Outputs (in --out_dir): summary.json, per_slice.csv, nn_val_to_train.csv, groups.csv, neighbours.npz,
figures/*.png. The script prints a readable report at the end.

Usage (repo root, Colab):
  python colab/data_audit.py --ma_dir /content/data/MA/MA_image --gt_dir /content/data/GT/GT \
      --li_dir /content/data/LI/LI --mask_dir /content/data/mask/metal_mask --out_dir /content/data_audit
Quick trial on a random subset first:  add --max_slices 1500
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Must equal baselines/common/data.py (checked in main). Defined here so that worker processes, which
# re-import this module on Windows/macOS (spawn), do not import torch.
HU_MIN, HU_MAX = -1024.0, 3072.0

RX = re.compile(r'^(?:training|test)_(body|head)_metalart_img(\d+)_', re.IGNORECASE)

# distance-to-metal bands (pixels) for the noise measurement; the noise verdict uses the farthest usable band
BANDS = ((30, 60), (60, 100), (100, 150), (150, 100_000))
BAND_NAMES = ("30-60", "60-100", "100-150", ">=150")
MIN_PIX = 300             # minimum flat pixels in a band for a slice to contribute to that band
MIN_SLICES_VERDICT = 30   # minimum slices in a band for it to be used for the verdict
THUMB = 64                # thumbnail side for near-duplicate search
THUMB_WIN = (-400.0, 600.0)
SENS_THRESHOLDS = (0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995)

# dataviz reference palette
C_NULL, C_BLUE, C_ORANGE, C_GREEN = "#898781", "#2a78d6", "#eb6834", "#1baf7a"
C_REGION = {"body": C_BLUE, "head": C_ORANGE}


# ----------------------------------------------------------------------------- per-slice analysis
def load2d(path):
    a = np.load(path)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"Expected a 2D array, got {a.shape} in {path}")
    return a


def to_hu(a):
    return a.astype(np.float32)


def body_mask(gt):
    """Largest connected component above -500 HU (after light smoothing), holes filled."""
    b = ndi.gaussian_filter(gt, 2.0) > -500.0
    lab, n = ndi.label(b)
    if n == 0:
        return b
    sizes = ndi.sum(b, lab, index=np.arange(1, n + 1))
    return ndi.binary_fill_holes(lab == (1 + int(np.argmax(sizes))))


def flat_soft_tissue(gt, body, grad_thr):
    """Flat soft tissue of the GT: inside the eroded body, smoothed HU in (-150, 200), low gradient."""
    inner = ndi.binary_erosion(body, iterations=8)
    sm = ndi.gaussian_filter(gt, 3.0)
    grad = ndi.gaussian_gradient_magnitude(gt, 3.0)
    return inner & (sm > -150.0) & (sm < 200.0) & (grad < grad_thr)


def highpass(x, sigma=2.0):
    return x - ndi.gaussian_filter(x, sigma)


def robust_var(v):
    mad = np.median(np.abs(v - np.median(v)))
    return float((1.4826 * mad) ** 2)


def local_std(x, w=9):
    m = ndi.uniform_filter(x, w)
    m2 = ndi.uniform_filter(x * x, w)
    return np.sqrt(np.clip(m2 - m * m, 0.0, None))


def thumbnail(gt):
    g = np.clip(gt, *THUMB_WIN)
    f = g.shape[0] // THUMB
    g = g[:f * THUMB, :f * THUMB]
    return g.reshape(THUMB, f, THUMB, f).mean(axis=(1, 3)).astype(np.float32)


def md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def analyze_slice(task):
    idx, ma_path, gt_path, mask_path, grad_thr = task
    gt_raw, ma_raw = load2d(gt_path), load2d(ma_path)
    gt, ma = to_hu(gt_raw), to_hu(ma_raw)
    metal = load2d(mask_path) > 0
    body = body_mask(gt)
    flat = flat_soft_tissue(gt, body, grad_thr)
    dist = ndi.distance_transform_edt(~metal) if metal.any() else np.full(gt.shape, 1e6, np.float32)

    hp_gt, hp_ma = highpass(gt), highpass(ma)
    hp_d = hp_ma - hp_gt
    hp1_gt, hp1_ma = highpass(gt, 1.0), highpass(ma, 1.0)
    c2 = (0.03 * (HU_MAX - HU_MIN)) ** 2   # SSIM C2 (data_range 1 on the [HU_MIN, HU_MAX] window), in HU^2
    out = {"body_frac": float(body.mean()), "metal_px": int(metal.sum()), "flat_px": int(flat.sum())}
    for name, (lo, hi) in zip(BAND_NAMES, BANDS):
        sel = flat & (dist >= lo) & (dist < hi)
        n = int(sel.sum())
        out[f"n_{name}"] = n
        keys = ("vgt", "vma", "vd", "ratio", "corr", "corr1", "cov", "unpred", "frac_unpred", "ssimlim", "bias")
        if n < MIN_PIX:
            out.update({f"{k}_{name}": np.nan for k in keys})
            continue
        a, b, d = hp_gt[sel], hp_ma[sel], hp_d[sel]
        vg, vm, vd = robust_var(a), robust_var(b), robust_var(d)
        out[f"vgt_{name}"], out[f"vma_{name}"], out[f"vd_{name}"] = vg, vm, vd
        out[f"ratio_{name}"] = vd / vg if vg > 0 else np.nan
        out[f"corr_{name}"] = float(np.corrcoef(a, b)[0, 1])
        out[f"corr1_{name}"] = float(np.corrcoef(hp1_gt[sel], hp1_ma[sel])[0, 1])  # finer high-pass (1 px)
        # GT = S + n_gt, MA = S + n_ma (+ artifacts): cov = var(hp S) is shared (predictable from MA),
        # var(hp GT) - cov is the part of the target no prediction from MA can reproduce.
        cov = max(0.5 * (vg + vm - vd), 0.0)
        unpred = max(vg - cov, 0.0)
        out[f"cov_{name}"], out[f"unpred_{name}"] = cov, unpred
        out[f"frac_unpred_{name}"] = unpred / vg if vg > 0 else np.nan
        # SSIM structure term in a flat window for the best prediction (shared part S) vs the noisy target
        out[f"ssimlim_{name}"] = (2 * cov + c2) / (2 * cov + unpred + c2)
        out[f"bias_{name}"] = float(np.median((ma - gt)[sel]))  # low-frequency MA-GT offset (streak residue)

    far = flat & (dist >= 60)
    if far.sum() >= MIN_PIX:
        out["sigma_gt"] = float(np.median(local_std(gt)[far]))   # 9x9 local std, HU
        out["sigma_ma"] = float(np.median(local_std(ma)[far]))
    else:
        out["sigma_gt"] = out["sigma_ma"] = np.nan
    return idx, out, thumbnail(gt), md5(gt_raw), md5(ma_raw)


# ----------------------------------------------------------------------------- helpers
def norm01(hu):
    return (np.clip(hu, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)


def q(v, p):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, p)) if v.size else float("nan")


def noise_verdict(sigma_unpred, frac_unpred):
    if not np.isfinite(frac_unpred):
        return "UNDETERMINED (not enough flat tissue far from metal)"
    if np.isfinite(sigma_unpred) and sigma_unpred < 3.0:
        return "GT NEARLY NOISE-FREE beyond what MA shares (target noise cannot be the floor)"
    if frac_unpred < 0.2:
        return "MOSTLY SHARED (MA and GT carry the same fine texture/noise; target noise is not a floor)"
    if frac_unpred > 0.8:
        return "MOSTLY INDEPENDENT (target noise is unpredictable from the input: an irreducible error floor)"
    return ("PARTLY SHARED (a shared component, e.g. noise/texture of the source scan, plus independent "
            "simulation noise; the independent part is an irreducible floor)")


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _sim_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def topk_neighbours(T, regions, k, chunk=1024):
    """Top-k most similar slices (same region, excluding self) for every slice."""
    import torch
    dev = _sim_device()
    N = T.shape[0]
    nb_idx = np.full((N, k), -1, np.int64)
    nb_sim = np.full((N, k), np.nan, np.float32)
    for r in np.unique(regions):
        idx = np.where(regions == r)[0]
        kk = min(k, len(idx) - 1)
        if kk < 1:
            continue
        X = torch.from_numpy(T[idx]).to(dev)
        for s in range(0, len(idx), chunk):
            S = X[s:s + chunk] @ X.T
            rows = torch.arange(S.shape[0], device=dev)
            S[rows, s + rows] = -2.0
            v, j = S.topk(kk, dim=1)
            nb_idx[idx[s:s + chunk], :kk] = idx[j.cpu().numpy()]
            nb_sim[idx[s:s + chunk], :kk] = v.cpu().numpy()
    return nb_idx, nb_sim


def val_to_train_nn(T, regions, splits):
    """Nearest training slice (same region) of every validation slice."""
    import torch
    dev = _sim_device()
    val_idx = np.where(splits == "val")[0]
    nn_idx = np.full(len(val_idx), -1, np.int64)
    nn_sim = np.full(len(val_idx), np.nan, np.float32)
    for r in np.unique(regions):
        vi = np.where((splits == "val") & (regions == r))[0]
        ti = np.where((splits == "train") & (regions == r))[0]
        if len(vi) == 0 or len(ti) == 0:
            continue
        Tr = torch.from_numpy(T[ti]).to(dev)
        pos = np.searchsorted(val_idx, vi)
        for s in range(0, len(vi), 1024):
            S = torch.from_numpy(T[vi[s:s + 1024]]).to(dev) @ Tr.T
            v, j = S.max(dim=1)
            nn_idx[pos[s:s + 1024]] = ti[j.cpu().numpy()]
            nn_sim[pos[s:s + 1024]] = v.cpu().numpy()
    return val_idx, nn_idx, nn_sim


def compare_full_res(gt_a, gt_b):
    """Raw and low-passed (sigma 2 px) RMS difference of two targets over the union of their bodies (HU)."""
    body = body_mask(gt_a) | body_mask(gt_b)
    d = gt_a - gt_b
    lp = ndi.gaussian_filter(gt_a, 2.0) - ndi.gaussian_filter(gt_b, 2.0)
    return float(np.sqrt(np.mean(d[body] ** 2))), float(np.sqrt(np.mean(lp[body] ** 2)))


def classify_pair(sim, raw_rms, lp_rms, args):
    if np.isfinite(raw_rms) and raw_rms < 0.5:
        return "identical"
    if np.isfinite(lp_rms) and lp_rms < args.same_lp_hu:
        return "same_anatomy"
    if sim >= args.close_sim:
        return "close"
    if sim >= args.refine_min:
        return "weak"
    return "no_close_match"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ma_dir", required=True)
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--li_dir", required=True, help="needed only so the split matches the reported runs")
    ap.add_argument("--mask_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--max_slices", type=int, default=0, help="random subset for a quick trial (0 = all)")
    ap.add_argument("--grad_thr", type=float, default=12.0, help="HU/px gradient limit for 'flat' tissue")
    ap.add_argument("--ceiling_n", type=int, default=200, help="validation slices per region for part B")
    ap.add_argument("--refine_min", type=float, default=0.90,
                    help="val->train pairs with thumbnail similarity >= this get a full-resolution check")
    ap.add_argument("--close_sim", type=float, default=0.97, help="thumbnail similarity counted as 'close'")
    ap.add_argument("--same_lp_hu", type=float, default=10.0,
                    help="low-passed RMS difference (HU) below which two targets count as the same anatomy")
    ap.add_argument("--group_thr", type=float, default=0.97, help="edge threshold for candidate groups")
    ap.add_argument("--n_null", type=int, default=200_000, help="random same-region pairs for the null")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    fig_dir = os.path.join(args.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # ---- the exact split of the reported runs (all four directories, as in training)
    from baselines.common import data as common_data
    assert (common_data.HU_MIN, common_data.HU_MAX) == (HU_MIN, HU_MAX), "HU window differs from data.py"
    build_datasets = common_data.build_datasets
    train_ds, val_ds = build_datasets(args.ma_dir, args.gt_dir, li_dir=args.li_dir, mask_dir=args.mask_dir)
    rows = []
    for split, ds in (("train", train_ds), ("val", val_ds)):
        for t in ds.pairs:
            ma_f, gt_f, mask_f = t[0], t[1], t[2]
            if "metalonlymask" not in mask_f.lower():
                raise RuntimeError(f"Unexpected pair layout {t}: expected (MA, GT, MASK, LI)")
            m = RX.match(ma_f)
            rows.append({"split": split, "region": m.group(1).lower(), "id": int(m.group(2)),
                         "ma": os.path.join(args.ma_dir, ma_f), "gt": os.path.join(args.gt_dir, gt_f),
                         "mask": os.path.join(args.mask_dir, mask_f)})
    n_split = {"train": len(train_ds), "val": len(val_ds)}
    if args.max_slices and args.max_slices < len(rows):
        keep = np.sort(rng.choice(len(rows), args.max_slices, replace=False))
        rows = [rows[i] for i in keep]
        print(f"[audit] quick trial on a random subset of {len(rows)} slices")
    N = len(rows)
    splits = np.array([r["split"] for r in rows])
    regions = np.array([r["region"] for r in rows])
    ids = np.array([r["id"] for r in rows])

    # ---- part A/C + thumbnails + hashes (parallel)
    tasks = [(i, r["ma"], r["gt"], r["mask"], args.grad_thr) for i, r in enumerate(rows)]
    stats = [None] * N
    T = np.zeros((N, THUMB * THUMB), np.float32)
    h_gt, h_ma = [None] * N, [None] * N
    print(f"[audit] analysing {N} slices with {args.workers} workers ...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (i, out, th, hg, hm) in enumerate(ex.map(analyze_slice, tasks, chunksize=8)):
            stats[i], T[i], h_gt[i], h_ma[i] = out, th.ravel(), hg, hm
            if (k + 1) % 1000 == 0 or k + 1 == N:
                print(f"  {k + 1}/{N}  ({time.time() - t0:.0f} s)")

    import pandas as pd
    df = pd.DataFrame(stats)
    df.insert(0, "id", ids)
    df.insert(0, "region", regions)
    df.insert(0, "split", splits)
    df.to_csv(os.path.join(args.out_dir, "per_slice.csv"), index=False)

    summary = {"n_slices_analysed": N, "split_sizes_full": n_split, "args": vars(args),
               "note": "train/val only (baselines/common/data.py split); the test set is not read."}

    # ---- part A: noise
    noise = {}
    for r in ("body", "head"):
        d = df[df.region == r]
        if not len(d):
            continue
        res = {"n_slices": int(len(d)),
               "sigma_gt_hu_median": q(d.sigma_gt, 50), "sigma_gt_hu_iqr": [q(d.sigma_gt, 25), q(d.sigma_gt, 75)],
               "sigma_ma_hu_median": q(d.sigma_ma, 50), "bands": {}}
        for name in BAND_NAMES:
            ok = d[f"ratio_{name}"].notna()
            res["bands"][name] = {
                "n_slices": int(ok.sum()),
                "ratio_median": q(d[f"ratio_{name}"], 50),
                "ratio_iqr": [q(d[f"ratio_{name}"], 25), q(d[f"ratio_{name}"], 75)],
                "corr_median": q(d[f"corr_{name}"], 50),
                "corr_iqr": [q(d[f"corr_{name}"], 25), q(d[f"corr_{name}"], 75)],
                "corr_hp1px_median": q(d[f"corr1_{name}"], 50),
                "hp_sigma_gt_hu": float(np.sqrt(q(d[f"vgt_{name}"], 50))),
                "hp_sigma_ma_hu": float(np.sqrt(q(d[f"vma_{name}"], 50))),
                "hp_sigma_shared_hu": float(np.sqrt(q(d[f"cov_{name}"], 50))),
                "hp_sigma_gt_unpredictable_hu": float(np.sqrt(q(d[f"unpred_{name}"], 50))),
                "frac_gt_var_unpredictable_median": q(d[f"frac_unpred_{name}"], 50),
                "frac_gt_var_unpredictable_iqr": [q(d[f"frac_unpred_{name}"], 25), q(d[f"frac_unpred_{name}"], 75)],
                "flat_tissue_ssim_limit_median": q(d[f"ssimlim_{name}"], 50),
                "flat_tissue_ssim_limit_iqr": [q(d[f"ssimlim_{name}"], 25), q(d[f"ssimlim_{name}"], 75)],
                "median_bias_ma_minus_gt_hu": q(d[f"bias_{name}"], 50),
            }
        usable = [b for b in BAND_NAMES if res["bands"][b]["n_slices"] >= MIN_SLICES_VERDICT]
        vb = usable[-1] if usable else None
        res["verdict_band"] = vb
        res["verdict"] = (noise_verdict(res["bands"][vb]["hp_sigma_gt_unpredictable_hu"],
                                        res["bands"][vb]["frac_gt_var_unpredictable_median"]) if vb else
                          noise_verdict(np.nan, np.nan))
        noise[r] = res
    summary["A_noise"] = noise

    # ---- part C: coverage
    summary["C_coverage"] = {r: {"body_frac_median": q(df[df.region == r].body_frac, 50),
                                 "body_frac_iqr": [q(df[df.region == r].body_frac, 25),
                                                   q(df[df.region == r].body_frac, 75)]}
                             for r in ("body", "head") if (df.region == r).any()}

    # ---- part D: leakage evidence
    summary["D_leakage"] = leakage(rows, df, T, h_gt, h_ma, splits, regions, ids, args, rng, fig_dir)

    # ---- figures for A and C
    plot_noise(noise, os.path.join(fig_dir, "noise_by_distance.png"))
    plot_coverage(df, os.path.join(fig_dir, "body_fraction.png"))

    summary["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print_report(summary)
    print(f"\n[audit] done in {summary['runtime_s']} s -> {args.out_dir}")


# ----------------------------------------------------------------------------- part D
def leakage(rows, df, T, h_gt, h_ma, splits, regions, ids, args, rng, fig_dir):
    import pandas as pd
    N = len(rows)
    res = {}

    # exact duplicates
    for name, h in (("gt", h_gt), ("ma", h_ma)):
        groups = {}
        for i, v in enumerate(h):
            groups.setdefault(v, []).append(i)
        dup = [g for g in groups.values() if len(g) > 1]
        cross = [g for g in dup if len(set(splits[g])) > 1]
        res[f"exact_duplicate_{name}"] = {
            "n_groups": len(dup), "n_slices_in_groups": int(sum(len(g) for g in dup)),
            "n_groups_spanning_train_and_val": len(cross),
            "examples": [[f"{regions[i]}:{ids[i]}:{splits[i]}" for i in g] for g in dup[:10]]}

    # normalised thumbnails -> NCC by dot product
    Tn = T - T.mean(axis=1, keepdims=True)
    Tn /= np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-6

    # null: random same-region pairs
    null = {}
    for r in np.unique(regions):
        idx = np.where(regions == r)[0]
        if len(idx) < 2:
            continue
        a = rng.choice(idx, args.n_null)
        b = rng.choice(idx, args.n_null)
        ok = a != b
        null[r] = np.einsum("ij,ij->i", Tn[a[ok]], Tn[b[ok]])
    res["null_random_pairs"] = {r: {p: q(v, float(p[1:])) for p in ("p50", "p99", "p99.9", "p99.99")}
                                for r, v in null.items()}

    # consecutive IDs (does ID order follow slice order?)
    pos = {(regions[i], ids[i]): i for i in range(N)}
    consec = {}
    for r in np.unique(regions):
        sims = [float(Tn[pos[(r, k)]] @ Tn[pos[(r, k + 1)]]) for (rr, k) in pos if rr == r and (r, k + 1) in pos]
        consec[r] = np.array(sims)
    res["consecutive_ids"] = {
        r: {"n_pairs": int(len(v)), "median_sim": q(v, 50),
            "frac_above_null_p99.9": float(np.mean(v > res["null_random_pairs"][r]["p99.9"])) if len(v) else None,
            "frac_above_close_sim": float(np.mean(v >= args.close_sim)) if len(v) else None}
        for r, v in consec.items()}

    # all-vs-all top-5 (groups, ID gaps) and val -> train nearest neighbour
    nb_idx, nb_sim = topk_neighbours(Tn, regions, k=5)
    np.savez_compressed(os.path.join(args.out_dir, "neighbours.npz"), nb_idx=nb_idx, nb_sim=nb_sim,
                        region=regions, id=ids, split=splits)
    top1 = nb_idx[:, 0]
    has = top1 >= 0
    gap = np.abs(ids[has] - ids[top1[has]])
    rand_gap = np.abs(ids[has] - ids[rng.permutation(np.where(has)[0])])
    res["nearest_neighbour_id_gap"] = {"frac_gap_le_2": float(np.mean(gap <= 2)),
                                       "frac_gap_le_2_if_ids_were_random": float(np.mean(rand_gap <= 2)),
                                       "median_gap": q(gap, 50)}

    val_idx, nn_idx, nn_sim = val_to_train_nn(Tn, regions, splits)
    order = np.argsort(-nn_sim)
    refine = [k for k in order if nn_sim[k] >= args.refine_min]
    print(f"[audit] full-resolution check of {len(refine)} val->train pairs with similarity >= {args.refine_min}")
    raw_rms = np.full(len(val_idx), np.nan)
    lp_rms = np.full(len(val_idx), np.nan)
    for c, k in enumerate(refine):
        a, b = val_idx[k], nn_idx[k]
        raw_rms[k], lp_rms[k] = compare_full_res(to_hu(load2d(rows[a]["gt"])), to_hu(load2d(rows[b]["gt"])))
        if (c + 1) % 500 == 0:
            print(f"  {c + 1}/{len(refine)}")
    cls = np.array([classify_pair(nn_sim[k], raw_rms[k], lp_rms[k], args) for k in range(len(val_idx))])
    nn_df = pd.DataFrame({
        "region": regions[val_idx], "val_id": ids[val_idx], "train_id": ids[nn_idx], "sim_thumb": nn_sim,
        "id_gap": np.abs(ids[val_idx] - ids[nn_idx]), "raw_rms_hu": raw_rms, "lp_rms_hu": lp_rms, "class": cls})
    nn_df.to_csv(os.path.join(args.out_dir, "nn_val_to_train.csv"), index=False)
    res["val_to_train"] = {}
    for r in np.unique(regions[val_idx]):
        d = nn_df[nn_df.region == r]
        res["val_to_train"][r] = {
            "n_val": int(len(d)), "median_nn_sim": q(d.sim_thumb, 50),
            "class_counts": {c: int((d["class"] == c).sum()) for c in
                             ("identical", "same_anatomy", "close", "weak", "no_close_match")},
            "frac_nn_sim_above_null_p99.9": float(np.mean(d.sim_thumb > res["null_random_pairs"][r]["p99.9"])),
            "sensitivity": {f"{t:g}": float(np.mean(d.sim_thumb >= t)) for t in SENS_THRESHOLDS}}

    # candidate groups: union-find on top-5 edges >= threshold, plus exact GT duplicates
    def build_groups(thr):
        uf = UnionFind(N)
        for i in range(N):
            for j, s in zip(nb_idx[i], nb_sim[i]):
                if j >= 0 and s >= thr:
                    uf.union(i, j)
        for g in [g for g in _hash_groups(h_gt) if len(g) > 1]:
            for j in g[1:]:
                uf.union(g[0], j)
        return np.array([uf.find(i) for i in range(N)])

    sens = {}
    for t in SENS_THRESHOLDS:
        g = build_groups(t)
        uniq, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        has_tr = np.bincount(inv, weights=(splits == "train"), minlength=len(uniq)) > 0
        has_va = np.bincount(inv, weights=(splits == "val"), minlength=len(uniq)) > 0
        mixed = has_tr & has_va
        sens[f"{t:g}"] = {"n_groups": int(len(uniq)), "n_multi_slice_groups": int(np.sum(cnt > 1)),
                          "largest_group": int(cnt.max()), "n_groups_spanning_split": int(mixed.sum()),
                          "frac_val_in_spanning_groups": float(np.mean(mixed[inv][splits == "val"]))
                          if (splits == "val").any() else None}
    res["groups_sensitivity"] = sens
    g = build_groups(args.group_thr)
    pd.DataFrame({"region": regions, "id": ids, "split": splits, "group": g}).to_csv(
        os.path.join(args.out_dir, "groups.csv"), index=False)

    plot_similarity(null, consec, nn_df, args, os.path.join(fig_dir, "similarity_distributions.png"))
    plot_pairs(rows, nn_df, val_idx, nn_idx, rng, os.path.join(fig_dir, "pairs_by_similarity.png"))
    return res


def _hash_groups(h):
    groups = {}
    for i, v in enumerate(h):
        groups.setdefault(v, []).append(i)
    return list(groups.values())


# ----------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "font.size": 9})
    return plt


def plot_similarity(null, consec, nn_df, args, path):
    plt = _plt()
    regs = list(null)
    fig, axes = plt.subplots(1, len(regs), figsize=(5.2 * len(regs), 3.6), squeeze=False)
    for ax, r in zip(axes[0], regs):
        series = [("Random pairs (null)", null[r], C_NULL),
                  ("Consecutive img IDs", consec.get(r, np.array([])), C_ORANGE),
                  ("Val -> nearest train", nn_df[nn_df.region == r].sim_thumb.values, C_BLUE)]
        lo = min(0.0, np.floor(q(null[r], 1) * 10) / 10)
        bins = np.linspace(lo, 1.0, 121)
        for lab, v, c in series:
            if len(v):
                ax.hist(v, bins=bins, density=True, histtype="step", lw=2, color=c, label=f"{lab} (n={len(v)})")
        ax.axvline(args.close_sim, color=C_NULL, ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_title(f"{r.capitalize()}: target similarity")
        ax.set_xlabel("Thumbnail NCC (64x64 GT, -400..600 HU)")
        ax.set_ylabel("Density (log)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pairs(rows, nn_df, val_idx, nn_idx, rng, path):
    plt = _plt()
    bins = [(0.90, 0.95), (0.95, 0.97), (0.97, 0.98), (0.98, 0.99), (0.99, 0.995), (0.995, 1.01)]
    picks = []
    for lo, hi in bins:
        for r, n in (("body", 2), ("head", 1)):
            k = np.where((nn_df.region.values == r) & (nn_df.sim_thumb.values >= lo) & (nn_df.sim_thumb.values < hi))[0]
            picks += [int(x) for x in rng.choice(k, min(n, len(k)), replace=False)]
    if not picks:
        return
    picks = sorted(picks, key=lambda k: nn_df.sim_thumb.values[k])
    fig, axes = plt.subplots(len(picks), 3, figsize=(7.5, 2.5 * len(picks)), squeeze=False)
    win = dict(cmap="gray", vmin=-160, vmax=240)
    for row, k in zip(axes, picks):
        a = to_hu(load2d(rows[val_idx[k]]["gt"]))
        b = to_hu(load2d(rows[nn_idx[k]]["gt"]))
        d = np.abs(ndi.gaussian_filter(a, 2.0) - ndi.gaussian_filter(b, 2.0))
        row[0].imshow(a, **win)
        row[1].imshow(b, **win)
        row[2].imshow(d, cmap="magma", vmin=0, vmax=100)
        r = nn_df.iloc[k]
        row[0].set_title(f"val {r.region} img{r.val_id}", fontsize=8)
        row[1].set_title(f"train img{r.train_id}  sim={r.sim_thumb:.4f}", fontsize=8)
        lp = "n/a" if not np.isfinite(r.lp_rms_hu) else f"{r.lp_rms_hu:.1f} HU"
        row[2].set_title(f"|low-pass diff| 0-100 HU, rms={lp}\n{r['class']}", fontsize=8)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_noise(noise, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(BAND_NAMES))
    for off, (r, res) in zip((-0.08, 0.08), noise.items()):
        for ax, key in ((axes[0], "frac_gt_var_unpredictable"), (axes[1], "corr")):
            med = [res["bands"][b][f"{key}_median"] for b in BAND_NAMES]
            iqr = np.array([res["bands"][b][f"{key}_iqr"] for b in BAND_NAMES]).T
            ax.errorbar(x + off, med, yerr=[np.array(med) - iqr[0], iqr[1] - np.array(med)], fmt="o", ms=6,
                        lw=2, capsize=3, color=C_REGION.get(r, C_GREEN), label=r.capitalize())
    for ax, ttl, refs in ((axes[0], "Share of GT fine-scale variance not shared with MA",
                           ((0, "all shared"), (1, "all independent"))),
                          (axes[1], "corr(hp(MA), hp(GT))", ((1, "shared"), (0, "independent")))):
        for y, lab in refs:
            ax.axhline(y, color=C_NULL, ls="--", lw=1)
            ax.text(len(BAND_NAMES) - 0.55, y, lab, color="#5f5e5a", fontsize=8, va="bottom", ha="right")
        ax.set_xticks(x)
        ax.set_xticklabels(BAND_NAMES)
        ax.set_xlabel("Distance to metal (px), flat soft tissue")
        ax.set_title(ttl)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coverage(df, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    bins = np.linspace(0, 1, 51)
    for r in ("body", "head"):
        v = df[df.region == r].body_frac.values
        if len(v):
            ax.hist(v, bins=bins, histtype="step", lw=2, density=True, color=C_REGION[r],
                    label=f"{r.capitalize()} (median {np.median(v):.2f})")
    ax.set_xlabel("Fraction of the image that is patient")
    ax.set_ylabel("Density")
    ax.set_title("Patient coverage per image")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- report
def print_report(s):
    p = print
    p("\n" + "=" * 78 + "\nSTEP-1 DATA AUDIT (train/val only)\n" + "=" * 78)
    p(f"slices analysed: {s['n_slices_analysed']}  (full split: {s['split_sizes_full']})")
    p("\nA. NOISE (far from metal, flat soft tissue of the GT)")
    for r, res in s["A_noise"].items():
        p(f"  {r}: GT noise (9x9 local std) median {res['sigma_gt_hu_median']:.1f} HU "
          f"(IQR {res['sigma_gt_hu_iqr'][0]:.1f}-{res['sigma_gt_hu_iqr'][1]:.1f}); MA {res['sigma_ma_hu_median']:.1f} HU")
        for b in BAND_NAMES:
            d = res["bands"][b]
            p(f"     band {b:>8} px  n={d['n_slices']:>5}  corr={d['corr_median']:.2f} (1px: {d['corr_hp1px_median']:.2f})"
              f"  hp-sigma GT/MA={d['hp_sigma_gt_hu']:.1f}/{d['hp_sigma_ma_hu']:.1f} HU"
              f"  shared={d['hp_sigma_shared_hu']:.1f}  GT-unpredictable={d['hp_sigma_gt_unpredictable_hu']:.1f} HU"
              f" ({100 * d['frac_gt_var_unpredictable_median']:.0f}% of GT var)"
              f"  MA-GT offset={d['median_bias_ma_minus_gt_hu']:+.1f} HU")
        p(f"     -> VERDICT ({res['verdict_band']}): {res['verdict']}")
    p("\nB. FLAT-TISSUE SSIM LIMIT from the unpredictable target noise (trainer SSIM constants, data range 1 on"
      f" [{HU_MIN:.0f}, {HU_MAX:.0f}] HU)")
    p("   = SSIM structure term of the best possible prediction in a flat window; edges/air not included")
    for r, res in s["A_noise"].items():
        vb = res["verdict_band"]
        if vb:
            d = res["bands"][vb]
            p(f"  {r}: median {d['flat_tissue_ssim_limit_median']:.4f} (IQR {d['flat_tissue_ssim_limit_iqr'][0]:.4f}"
              f"-{d['flat_tissue_ssim_limit_iqr'][1]:.4f}), band {vb}")
    p("  compare the body/head difference with W&B val_body/ssim vs val_head/ssim")
    p("\nC. COVERAGE (fraction of the image that is patient)")
    for r, d in s["C_coverage"].items():
        p(f"  {r}: median {d['body_frac_median']:.2f} (IQR {d['body_frac_iqr'][0]:.2f}-{d['body_frac_iqr'][1]:.2f})")
    L = s["D_leakage"]
    p("\nD. LEAKAGE EVIDENCE (train vs val)")
    for k in ("gt", "ma"):
        d = L[f"exact_duplicate_{k}"]
        p(f"  exact duplicate {k.upper()} arrays: {d['n_groups']} groups ({d['n_slices_in_groups']} slices), "
          f"{d['n_groups_spanning_train_and_val']} spanning train/val")
    for r, d in L["val_to_train"].items():
        nl = L["null_random_pairs"][r]
        p(f"  {r}: null (random pairs) median {nl['p50']:.3f}, 99.9th pct {nl['p99.9']:.3f}")
        p(f"     val->nearest train: median {d['median_nn_sim']:.3f}; above null 99.9th pct: "
          f"{100 * d['frac_nn_sim_above_null_p99.9']:.1f}% of val")
        p(f"     classes: {d['class_counts']}")
        p("     share of val with nearest-train similarity >= t: " +
          ", ".join(f"{t}: {100 * v:.1f}%" for t, v in d["sensitivity"].items()))
    for r, d in L["consecutive_ids"].items():
        p(f"  {r}: consecutive img IDs ({d['n_pairs']} pairs): median sim {d['median_sim']:.3f}; "
          f"above null 99.9th pct: {100 * (d['frac_above_null_p99.9'] or 0):.1f}%")
    g = L["nearest_neighbour_id_gap"]
    p(f"  nearest neighbour has |ID gap| <= 2 for {100 * g['frac_gap_le_2']:.1f}% of slices "
      f"(random IDs would give {100 * g['frac_gap_le_2_if_ids_were_random']:.1f}%)")
    p("  candidate groups by threshold (groups spanning train/val, share of val inside them):")
    for t, d in L["groups_sensitivity"].items():
        p(f"     >= {t:<6} groups={d['n_groups']:>6}  multi-slice={d['n_multi_slice_groups']:>5}  "
          f"largest={d['largest_group']:>4}  spanning={d['n_groups_spanning_split']:>5}  "
          f"val inside={100 * (d['frac_val_in_spanning_groups'] or 0):.1f}%")


if __name__ == "__main__":
    main()
