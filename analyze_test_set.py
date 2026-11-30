"""Analyse the test-set evaluation (evaluation_results_test/) per evaluation_results_test/PROTOCOL.md.

Inputs : per_slice_parts.csv, per_slice_whole.csv (written by evaluate_test_set.py score).
Outputs: evaluation_results_test/summary_rmse.csv      pooled RMSE (HU) per method x region x part
         evaluation_results_test/summary_whole.csv     mean whole-image SSIM/PSNR/RMSE + adapted AAPM metrics
         evaluation_results_test/paired_vs_base_s1.csv paired deltas vs base_s1 with block-bootstrap 95% CI
         evaluation_results_test/ensemble_curve.csv    ensemble-size curve over subsets of base s1-s5
         evaluation_results_test/analysis.json         headline numbers

Statistics: block bootstrap, blocks of 20 consecutive test IDs per region, 4000 resamples, seed 0.
Run: python analyze_test_set.py [--self_test]
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "evaluation_results_test"
BLOCK, NBOOT, SEED = 20, 4000, 0
PARTS = ["air", "clean", "mild", "artifact", "d0-5", "d5-10", "d10-20", "d20-40", "d>=40"]
CLASS_PARTS = ["air", "clean", "mild", "artifact"]  # disjoint classes; their union is all valid pixels
WHOLE_COLS = ["ssim", "rmse", "psnr", "aapm_rmse_hu", "aapm_ssim", "aapm_bone_area_change", "aapm_bone_dice",
              "aapm_bone_hausdorff_px", "aapm_streak_amplitude_hu"]
REF = "base_s1"
SEEDS = [f"base_s{i}" for i in range(1, 6)]


def block_sums(parts, method, region, part):
    """(nblocks,) sse and n summed over each block of BLOCK consecutive ids."""
    d = parts[(parts.method == method) & (parts.region == region)]
    if part == "all":
        d = d[d.part.isin(CLASS_PARTS)]
    else:
        d = d[d.part == part]
    g = d.groupby("id")[["sse", "n"]].sum().sort_index()
    blk = (g.index.values - 1) // BLOCK
    s = g.groupby(blk).sum()
    return s.sse.values.astype(float), s.n.values.astype(float)


def boot_counts(nblocks, rng):
    idx = rng.integers(0, nblocks, size=(NBOOT, nblocks))
    c = np.zeros((NBOOT, nblocks))
    np.add.at(c, (np.arange(NBOOT)[:, None], idx), 1)
    return c


def pooled(sse, n):
    return float(np.sqrt(sse.sum() / max(n.sum(), 1)))


def paired_rmse(parts, a, b, region, part, counts):
    """RMSE(a) - RMSE(b) on pooled pixels, with block-bootstrap CI."""
    sa, na = block_sums(parts, a, region, part)
    sb, nb = block_sums(parts, b, region, part)
    d = pooled(sa, na) - pooled(sb, nb)
    ra = np.sqrt((counts @ sa) / np.maximum(counts @ na, 1))
    rb = np.sqrt((counts @ sb) / np.maximum(counts @ nb, 1))
    bd = ra - rb
    lo, hi = np.percentile(bd, [2.5, 97.5])
    p = 2 * min((bd <= 0).mean(), (bd >= 0).mean())
    return d, lo, hi, min(p, 1.0)


def paired_mean(whole, a, b, region, col, counts):
    """mean(a) - mean(b) of a per-slice metric, with block-bootstrap CI."""
    def bs(m):
        d = whole[(whole.method == m) & (whole.region == region)].sort_values("id")
        blk = (d.id.values - 1) // BLOCK
        g = pd.DataFrame({"v": d[col].values, "b": blk}).groupby("b").v
        return g.sum().values.astype(float), g.count().values.astype(float)
    va, na = bs(a)
    vb, nb = bs(b)
    d = va.sum() / na.sum() - vb.sum() / nb.sum()
    bd = (counts @ va) / (counts @ na) - (counts @ vb) / (counts @ nb)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    p = 2 * min((bd <= 0).mean(), (bd >= 0).mean())
    return d, lo, hi, min(p, 1.0)


def analyse(parts, whole, out):
    out.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(whole.method))
    regions = ["body", "head"]

    # pooled RMSE table
    agg = parts[parts.part.isin(PARTS)].groupby(["method", "region", "part"])[["sse", "n"]].sum()
    allp = parts[parts.part.isin(CLASS_PARTS)].groupby(["method", "region"])[["sse", "n"]].sum()
    allp["part"] = "all"
    allp = allp.reset_index().set_index(["method", "region", "part"])
    agg = pd.concat([agg, allp])
    agg["rmse_hu"] = np.sqrt(agg.sse / agg.n)
    rm = agg.rmse_hu.unstack("part").reset_index()
    rm = rm[["method", "region", "all"] + PARTS]
    rm["method"] = pd.Categorical(rm.method, methods, ordered=True)
    rm = rm.sort_values(["region", "method"])
    rm.to_csv(out / "summary_rmse.csv", index=False, float_format="%.3f")

    wm = whole.groupby(["method", "region"])[WHOLE_COLS].mean().reset_index()
    wm["method"] = pd.Categorical(wm.method, methods, ordered=True)
    wm.sort_values(["region", "method"]).to_csv(out / "summary_whole.csv", index=False, float_format="%.4f")

    # paired comparisons vs base_s1
    rng = np.random.default_rng(SEED)
    counts = {}
    for r in regions:
        nb = int(((parts[parts.region == r].id.max() - 1) // BLOCK) + 1)
        counts[r] = boot_counts(nb, rng)
    rows = []
    for m in methods:
        if m == REF:
            continue
        for r in regions:
            for part in ["artifact", "mild", "clean", "all", "d0-5", "d5-10", "d10-20"]:
                d, lo, hi, p = paired_rmse(parts, m, REF, r, part, counts[r])
                rows.append(dict(method=m, region=r, metric=f"rmse_{part}", delta=d, lo=lo, hi=hi, p=p))
            for col in ["ssim", "aapm_streak_amplitude_hu", "aapm_bone_dice"]:
                if whole[(whole.method == m)][col].notna().all():
                    d, lo, hi, p = paired_mean(whole, m, REF, r, col, counts[r])
                    rows.append(dict(method=m, region=r, metric=col, delta=d, lo=lo, hi=hi, p=p))
    pair = pd.DataFrame(rows)
    pair.to_csv(out / "paired_vs_base_s1.csv", index=False, float_format="%.5f")

    # seed spread and ensemble curve (artifact RMSE, body and head)
    res = {}
    rmi = rm.set_index(["method", "region"])
    for r in regions:
        seeds = rmi.loc[[(s, r) for s in SEEDS], "artifact"].values
        res[f"{r}_seed_artifact"] = dict(zip(SEEDS, seeds.round(3).tolist()))
        res[f"{r}_seed_delta_vs_s1"] = dict(zip(SEEDS[1:], (seeds[1:] - seeds[0]).round(3).tolist()))
        res[f"{r}_seed_sd"] = float(np.std(seeds, ddof=1))
    curve = []
    for k in range(1, 6):
        for sub in itertools.combinations(range(1, 6), k):
            m = f"base_s{sub[0]}" if k == 1 else "ens_" + "".join(map(str, sub))
            if m not in methods:
                continue
            for r in regions:
                curve.append(dict(k=k, method=m, region=r,
                                  artifact=rmi.loc[(m, r), "artifact"], all=rmi.loc[(m, r), "all"],
                                  ssim=wm.set_index(["method", "region"]).loc[(m, r), "ssim"]))
    cv = pd.DataFrame(curve)
    cv.to_csv(out / "ensemble_curve.csv", index=False, float_format="%.4f")
    res["ensemble_curve_mean"] = (cv.groupby(["region", "k"])[["artifact", "all", "ssim"]].mean()
                                  .round(4).reset_index().to_dict(orient="records"))
    (out / "analysis.json").write_text(json.dumps(res, indent=2))
    return rm, wm, pair, cv, res


def self_test():
    """Synthetic check: a method with half the error must show RMSE ratio 1/2 and a CI excluding 0."""
    rng = np.random.default_rng(1)
    rows, whole = [], []
    for m, scale in [("ma", 4.0), ("base_s1", 1.0), ("base_s2", 0.5)] + [(f"base_s{i}", 1.0) for i in (3, 4, 5)] + \
            [("ens_12", 0.7)]:
        for r, nid in [("body", 60), ("head", 40)]:
            for i in range(1, nid + 1):
                for part in PARTS + ["far_flat"]:
                    n = 100
                    e = rng.normal(0, scale * 10, n)
                    rows.append(dict(method=m, region=r, id=i, slice=i - 1, part=part, n_valid=400, n=n,
                                     sse=float((e ** 2).sum()), sse_lp=0, sse_hp=0, ssim_sum=0, bias_sum=0,
                                     hp_err_var=np.nan, hp_pred_var=np.nan))
                whole.append(dict(method=m, region=r, id=i, slice=i - 1, **{c: 1.0 / scale for c in WHOLE_COLS}))
    tmp = Path(__file__).resolve().parent / "_selftest_analysis"
    rm, wm, pair, cv, res = analyse(pd.DataFrame(rows), pd.DataFrame(whole), tmp)
    a = rm.set_index(["method", "region"])
    ratio = a.loc[("base_s2", "body"), "artifact"] / a.loc[("base_s1", "body"), "artifact"]
    assert abs(ratio - 0.5) < 0.05, ratio
    row = pair[(pair.method == "base_s2") & (pair.region == "body") & (pair.metric == "rmse_artifact")].iloc[0]
    assert row.hi < 0 and row.lo < row.delta < row.hi, row
    row = pair[(pair.method == "base_s3") & (pair.region == "body") & (pair.metric == "rmse_artifact")].iloc[0]
    assert row.lo < 0 < row.hi, row
    assert set(cv.k) == {1, 2}, cv.k.unique()
    import shutil
    shutil.rmtree(tmp)
    print("self-test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    else:
        parts = pd.read_csv(OUT / "per_slice_parts.csv")
        whole = pd.read_csv(OUT / "per_slice_whole.csv")
        analyse(parts, whole, OUT)
        print("wrote", OUT)
