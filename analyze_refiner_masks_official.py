"""Step B of evaluation_results_refiner_masks/PREDECLARATION.md: the mask-consistent refiner on the 29 official cases.

Reads aapm29_eval/all_models/summary_{estimated,official}_oofest.json (score_aapm29_all.py --tag oofest) and reports,
per mask condition, the effect of the existing averaged refiner (ref_oofavg) and of the mask-consistent averaged
refiner (ref_oofestavg) relative to their own base model, averaged over the five base seeds, with case-bootstrap
intervals (same procedure as analyze_masks.py), their paired difference, and the six low-density cases separately.
Output: evaluation_results_refiner_masks/stepB_summary.csv, stepB_per_seed.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
OUT = REPO / "evaluation_results_refiner_masks"
ALL = REPO / "aapm29_eval" / "all_models"
METS = ["rmse", "ssim", "noise", "sobel_rel_avg", "streakamplitude", "metal_geometry_comb", "bone_geometry_comb",
        "spr_maxdiff_rel"]
B = [f"base_s{i}" for i in range(1, 6)]
LOW = ["02", "04", "05", "12", "13", "14"]
REF = {"existing": "ref_oofavg", "mask-consistent": "ref_oofestavg"}
CONDS = ("estimated", "official")


def main():
    R = {c: json.load(open(ALL / f"summary_{c}_oofest.json")) for c in CONDS}
    full = {c: json.load(open(ALL / f"summary_{c}.json")) for c in CONDS}
    cases = sorted(R["estimated"]["methods"]["base_s1"]["per_case_scores"])
    for c in CONDS:                      # the rerun must reproduce the stored results of the unchanged methods
        for k in B + [f"ref_oofavg@{b}" for b in B]:
            a, o = R[c]["methods"][k], full[c]["methods"][k]
            if abs(a["final_score"] - o["final_score"]) > 1e-6 or abs(a["artifact_rmse_hu"] - o["artifact_rmse_hu"]) > 1e-3:
                raise SystemExit(f"{c}/{k} differs from the stored summary: {a['final_score']} vs {o['final_score']}")
    print("sanity: base models and existing refiner reproduce the stored summaries in both conditions")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(cases), (10000, len(cases)))

    def pcs(c, k, sub):
        p = R[c]["methods"][k]["per_case_scores"]
        return np.array([np.mean([p[x][m] for m in METS]) for x in sub])

    def sse_n(c, k, sub):
        m = R[c]["methods"][k]
        return np.array([m["artifact_sse"][x] for x in sub]), np.array([m["artifact_n"][x] for x in sub], float)

    def rm(sn, ix=slice(None)):
        return np.sqrt(sn[0][ix].sum() / sn[1][ix].sum())

    def effects(c, a_keys, b_keys, sub, boot=True):
        ds = np.mean([pcs(c, k, sub) for k in a_keys], 0) - np.mean([pcs(c, k, sub) for k in b_keys], 0)
        A, Bk = [sse_n(c, k, sub) for k in a_keys], [sse_n(c, k, sub) for k in b_keys]
        f = lambda ix=slice(None): np.mean([rm(s, ix) for s in A]) - np.mean([rm(s, ix) for s in Bk])
        out = dict(score=float(ds.mean()), art=float(f()))
        if boot:
            bs = ds[idx].mean(1)
            ba = np.array([f(ix) for ix in idx[:2000]])
            out.update(score_lo=np.percentile(bs, 2.5), score_hi=np.percentile(bs, 97.5),
                       art_lo=np.percentile(ba, 2.5), art_hi=np.percentile(ba, 97.5))
        return out

    rows, seeds = [], []
    for c in CONDS:
        base_art = np.mean([R[c]["methods"][b]["artifact_rmse_hu"] for b in B])
        base_sc = np.mean([R[c]["methods"][b]["final_score"] for b in B])
        for name, key in REF.items():
            ks = [f"{key}@{b}" for b in B]
            e = effects(c, ks, B, cases)
            e.update(condition=c, effect=f"{name} refiner vs base", base_art=base_art, base_score=base_sc,
                     seeds_better_art=sum(R[c]["methods"][k]["artifact_rmse_hu"] < R[c]["methods"][b]["artifact_rmse_hu"]
                                          for k, b in zip(ks, B)),
                     seeds_better_score=sum(R[c]["methods"][k]["final_score"] < R[c]["methods"][b]["final_score"]
                                            for k, b in zip(ks, B)))
            lo = effects(c, ks, B, LOW, boot=False)
            hi = effects(c, ks, B, [x for x in cases if x not in LOW], boot=False)
            e.update(art_low6=lo["art"], score_low6=lo["score"], art_other23=hi["art"], score_other23=hi["score"])
            rows.append(e)
            for k, b in zip(ks, B):
                seeds.append(dict(condition=c, refiner=name, base=b, base_score=R[c]["methods"][b]["final_score"],
                                  score=R[c]["methods"][k]["final_score"], base_art=R[c]["methods"][b]["artifact_rmse_hu"],
                                  art=R[c]["methods"][k]["artifact_rmse_hu"]))
        new, old = [f"ref_oofestavg@{b}" for b in B], [f"ref_oofavg@{b}" for b in B]
        e = effects(c, new, old, cases)
        e.update(condition=c, effect="mask-consistent vs existing refiner", base_art=np.nan, base_score=np.nan,
                 seeds_better_art=sum(R[c]["methods"][n]["artifact_rmse_hu"] < R[c]["methods"][o]["artifact_rmse_hu"]
                                      for n, o in zip(new, old)),
                 seeds_better_score=sum(R[c]["methods"][n]["final_score"] < R[c]["methods"][o]["final_score"]
                                        for n, o in zip(new, old)))
        rows.append(e)
    df = pd.DataFrame(rows)
    sd = pd.DataFrame(seeds)
    sd["d_score"], sd["d_art"] = sd.score - sd.base_score, sd.art - sd.base_art
    df.to_csv(OUT / "stepB_summary.csv", index=False, float_format="%.6f")
    sd.to_csv(OUT / "stepB_per_seed.csv", index=False, float_format="%.6f")
    pd.set_option("display.width", 250)
    show = ["condition", "effect", "art", "art_lo", "art_hi", "seeds_better_art", "score", "score_lo", "score_hi",
            "seeds_better_score", "art_low6", "art_other23", "score_low6", "score_other23"]
    print(df[show].round(3).to_string(index=False))
    print(sd.round(3).to_string(index=False))
    print("mask Dice vs official:", {c: round(float(np.mean(list(R[c]["mask_dice"].values()))), 3) for c in CONDS})


if __name__ == "__main__":
    main()
