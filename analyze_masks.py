"""Analysis of the mask-condition rerun on the 29 official cases (post hoc, 2026-11-24).

Reads aapm29_eval/all_models/summary_{estimated,official,percase}.json (score_aapm29_all.py) and the test-set
summaries. Writes evaluation_results_transfer/:
  masks_arms.csv     configuration means per mask condition: official score and artifact-pixel RMSE (network output)
  masks_effects.csv  paired effects with bootstrap CIs over the 29 cases (10,000 resamples), per condition:
                     official score and artifact-pixel RMSE, next to the in-distribution (test) effect
  masks_stats.json   seed SDs per condition, score components of the mask change, proportional slopes
Effects: independent configurations vs the mean of the five base seeds; ensembles vs the base seed mean; the averaged
refiner vs its own base model, averaged over the five base seeds.
Run: python analyze_masks.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
OUT = REPO / "evaluation_results_transfer"
METS = ["rmse", "ssim", "noise", "sobel_rel_avg", "streakamplitude", "metal_geometry_comb", "bone_geometry_comb",
        "spr_maxdiff_rel"]
B = [f"base_s{i}" for i in range(1, 6)]
ARMS = {"Base, C = 96": B, "Artifact-weighted loss": ["aw4_s1", "aw4_s2", "aw4_s3"],
        "C = 48": ["e48_s1", "e48_s2", "e48_s3"], "C = 72": ["e72_s1", "e72_s2"],
        "C = 126": ["e126_s1", "e126_s2", "e126_s3"], "ACDNet": ["gs_acdnet", "gs_acdnet_s43"],
        "OSCNet+": ["gs_oscnetplus", "gs_oscnetplus_s43"], "Ensemble of 5 base seeds": ["ens_12345"],
        "Ensemble of 2 wide seeds": ["ens_e126x2"]}
CONDS = ("estimated", "official", "percase")
NBOOT = 10000


def main():
    R = {c: json.load(open(REPO / "aapm29_eval" / "all_models" / f"summary_{c}.json")) for c in CONDS}
    cases = sorted(R["estimated"]["methods"]["base_s1"]["per_case_scores"])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(cases), (NBOOT, len(cases)))
    rm = pd.read_csv(REPO / "evaluation_results_test" / "summary_rmse.csv").set_index(["method", "region"])
    tart = lambda k: float(rm.loc[(k, "body"), "artifact"])

    def pcs(c, k):                       # per-case official score
        p = R[c]["methods"][k]["per_case_scores"]
        return np.array([np.mean([p[x][m] for m in METS]) for x in cases])

    def sse_n(c, k):
        m = R[c]["methods"][k]
        return np.array([m["artifact_sse"][x] for x in cases]), np.array([m["artifact_n"][x] for x in cases], float)

    def score_effect(c, a_keys, b_keys):
        d = np.mean([pcs(c, k) for k in a_keys], 0) - np.mean([pcs(c, k) for k in b_keys], 0)
        bo = d[idx].mean(1)
        return float(d.mean()), float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))

    def rmse_effect(c, a_keys, b_keys):
        A, Bk = [sse_n(c, k) for k in a_keys], [sse_n(c, k) for k in b_keys]
        f = lambda ix: (np.mean([np.sqrt(s[ix].sum() / n[ix].sum()) for s, n in A])
                        - np.mean([np.sqrt(s[ix].sum() / n[ix].sum()) for s, n in Bk]))
        bo = np.array([f(ix) for ix in idx[:2000]])
        return float(f(slice(None))), float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))

    arms, eff = [], []
    for name, ks in ARMS.items():
        rec = dict(arm=name, n=len(ks), test_artifact=float(np.mean([tart(k) for k in ks])))
        for c in CONDS:
            rec[f"score_{c}"] = float(np.mean([R[c]["methods"][k]["final_score"] for k in ks]))
            rec[f"art_{c}"] = float(np.mean([R[c]["methods"][k]["artifact_rmse_hu"] for k in ks]))
        arms.append(rec)
        if name != "Base, C = 96":
            e = dict(effect=name, vs="base seed mean", test_delta=rec["test_artifact"] - float(np.mean([tart(k) for k in B])))
            for c in CONDS:
                e[f"score_{c}"], e[f"score_{c}_lo"], e[f"score_{c}_hi"] = score_effect(c, ks, B)
                e[f"art_{c}"], e[f"art_{c}_lo"], e[f"art_{c}_hi"] = rmse_effect(c, ks, B)
            eff.append(e)
    # averaged refiner vs its own base, over the five base seeds (paired within seed, then averaged)
    pair = pd.read_csv(REPO / "evaluation_results_test" / "paired_vs_base_s1.csv")
    t_ref = float(pair[(pair.method == "ref_oofavg@base_s1") & (pair.region == "body") & (pair.metric == "rmse_artifact")].delta.iloc[0])
    for label, bases in [("Averaged refiner (on each of 5 base seeds)", B), ("Averaged refiner (on base seed 1)", ["base_s1"])]:
        e = dict(effect=label, vs="its own base model", test_delta=t_ref)
        for c in CONDS:
            rk = [f"ref_oofavg@{b}" for b in bases]
            e[f"score_{c}"], e[f"score_{c}_lo"], e[f"score_{c}_hi"] = score_effect(c, rk, bases)
            e[f"art_{c}"], e[f"art_{c}_lo"], e[f"art_{c}_hi"] = rmse_effect(c, rk, bases)
            e[f"seeds_better_score_{c}"] = int(sum(R[c]["methods"][f"ref_oofavg@{b}"]["final_score"]
                                                   < R[c]["methods"][b]["final_score"] for b in bases))
            e[f"seeds_better_art_{c}"] = int(sum(R[c]["methods"][f"ref_oofavg@{b}"]["artifact_rmse_hu"]
                                                 < R[c]["methods"][b]["artifact_rmse_hu"] for b in bases))
        eff.append(e)
    pd.DataFrame(arms).to_csv(OUT / "masks_arms.csv", index=False, float_format="%.6f")
    pd.DataFrame(eff).to_csv(OUT / "masks_effects.csv", index=False, float_format="%.6f")

    st = {"mask_dice": {c: float(np.mean(list(R[c]["mask_dice"].values()))) for c in CONDS},
          "base_seed_sd": {c: float(np.std([R[c]["methods"][b]["final_score"] for b in B], ddof=1)) for c in CONDS},
          "base_seed_sd_art": {c: float(np.std([R[c]["methods"][b]["artifact_rmse_hu"] for b in B], ddof=1)) for c in CONDS}}
    comp = {c: {m: float(np.mean([np.mean([R[c]["methods"][b]["per_case_scores"][x][m] for x in cases]) for b in B]))
                for m in METS} for c in CONDS}
    st["base_components"] = comp
    d = {m: comp["official"][m] - comp["estimated"][m] for m in METS}
    st["official_minus_estimated_components"] = d
    st["official_minus_estimated_final"] = float(np.mean(list(d.values())))
    st["share_metal_measure"] = float(d["metal_geometry_comb"] / sum(d.values()))
    a = pd.DataFrame(arms).set_index("arm")
    for c in ("estimated", "official"):
        x = np.array([a.loc[w, "test_artifact"] - a.loc["Base, C = 96", "test_artifact"] for w in ("C = 48", "C = 72", "C = 126")])
        ys = np.array([a.loc[w, f"score_{c}"] - a.loc["Base, C = 96", f"score_{c}"] for w in ("C = 48", "C = 72", "C = 126")])
        ya = np.array([a.loc[w, f"art_{c}"] - a.loc["Base, C = 96", f"art_{c}"] for w in ("C = 48", "C = 72", "C = 126")])
        st[f"slope_score_{c}"] = float((x * ys).sum() / (x * x).sum())
        st[f"slope_art_{c}"] = float((x * ya).sum() / (x * x).sum())
    (OUT / "masks_stats.json").write_text(json.dumps(st, indent=1))
    e = pd.DataFrame(eff)
    show = ["effect", "test_delta", "art_estimated", "art_estimated_lo", "art_estimated_hi", "art_official",
            "art_official_lo", "art_official_hi", "score_estimated", "score_official", "score_official_lo", "score_official_hi"]
    pd.set_option("display.width", 250)
    print(e[show].round(3).to_string(index=False))
    print(json.dumps({k: st[k] for k in ("mask_dice", "base_seed_sd", "base_seed_sd_art", "official_minus_estimated_components",
                                         "official_minus_estimated_final", "share_metal_measure", "slope_score_estimated",
                                         "slope_score_official", "slope_art_estimated", "slope_art_official")}, indent=1))
    r = e[e.effect.str.startswith("Averaged refiner (on each")].iloc[0]
    print({k: r[k] for k in e.columns if k.startswith("seeds_better")})


if __name__ == "__main__":
    main()
