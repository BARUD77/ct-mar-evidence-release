"""Analyses added after the second internal review (2026-11-30). Saved outputs only; no model is run, no image is read.

Reads aapm29_eval/all_models/summary_{estimated,official}[_oofest].json (per-case official scores),
evaluation_results_test/{summary_rmse,paired_vs_base_s1}.csv (test set). Writes evaluation_results_transfer/review2.json.

  slope        proportional-transfer slope (official score per HU, line through the origin over the four width means):
               case bootstrap with the slope re-estimated in every resample, observed - predicted intervals for the
               refiners and ensembles, and the slope range when one width or base run is left out
  welch        Welch (unequal-variance) 95% intervals for each configuration mean minus the base seed mean
  twoway       bootstrap over training runs AND cases for the key official-case contrasts
  primary      five primary official-case contrasts (named here, post hoc): percentile 95% and 99% and BCa 95%
               intervals, sign-flip permutation p-values (per-case differences), Holm adjustment
  strata       six vs 23 cases (the group whose metal-geometry score worsened by > 1.5 under the 5,000 HU rule),
               estimated and official masks, with case-bootstrap intervals
All official-case analyses are post hoc and exploratory. Percentile intervals unless stated.
Run: python analyze_review2.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent
A29 = REPO / "aapm29_eval" / "all_models"
OUT = REPO / "evaluation_results_transfer" / "review2.json"
METS = ["rmse", "ssim", "noise", "sobel_rel_avg", "streakamplitude", "metal_geometry_comb", "bone_geometry_comb",
        "spr_maxdiff_rel"]
B = [f"base_s{i}" for i in range(1, 6)]
ARMS = {"C=48": ["e48_s1", "e48_s2", "e48_s3"], "C=72": ["e72_s1", "e72_s2"], "C=96 (base)": B,
        "C=126": ["e126_s1", "e126_s2", "e126_s3"], "Weighted loss": ["aw4_s1", "aw4_s2", "aw4_s3"],
        "ACDNet": ["gs_acdnet", "gs_acdnet_s43"], "OSCNet+": ["gs_oscnetplus", "gs_oscnetplus_s43"],
        "Dictionary networks (4 runs)": ["gs_acdnet", "gs_acdnet_s43", "gs_oscnetplus", "gs_oscnetplus_s43"]}
WIDTH = ["C=48", "C=72", "C=96 (base)", "C=126"]
SIX = ("02", "04", "05", "12", "13", "14")
NBOOT, SEED = 10000, 0


def load(cond, tag=""):
    m = json.load(open(A29 / f"summary_{cond}{tag}.json"))["methods"]
    cases = sorted(m["base_s1"]["per_case_scores"])
    pc = {k: np.array([np.mean([v["per_case_scores"][c][x] for x in METS]) for c in cases]) for k, v in m.items()}
    for k, v in m.items():
        assert abs(pc[k].mean() - v["final_score"]) < 1e-9, k
    return cases, pc


def pct(a, q=95):
    lo = (100 - q) / 2
    return [float(np.percentile(a, lo)), float(np.percentile(a, 100 - lo))]


def main():
    rng = np.random.default_rng(SEED)
    cases, P = load("estimated")
    n = len(cases)
    idx = rng.integers(0, n, (NBOOT, n))
    rm = pd.read_csv(REPO / "evaluation_results_test" / "summary_rmse.csv").set_index(["method", "region"])
    t = lambda k: float(rm.loc[(k, "body"), "artifact"])
    td = pd.read_csv(REPO / "evaluation_results_test" / "paired_vs_base_s1.csv")
    td = td[(td.region == "body") & (td.metric == "rmse_artifact")].set_index("method").delta
    res = {"note": "post hoc, exploratory; percentile intervals unless stated", "n_cases": n}

    # ---------------------------------------------------------------- slope (major issue 4)
    def slope_from(arms, case_ix=slice(None)):
        bt = np.mean([t(k) for k in arms["C=96 (base)"]])
        bo = np.mean([P[k][case_ix].mean() for k in arms["C=96 (base)"]])
        x = np.array([np.mean([t(k) for k in arms[w]]) - bt for w in WIDTH])
        y = np.array([np.mean([P[k][case_ix].mean() for k in arms[w]]) - bo for w in WIDTH])
        return float((x * y).sum() / (x * x).sum())

    s0 = slope_from(ARMS)
    sb = np.array([slope_from(ARMS, ix) for ix in idx])
    loo = []
    for w in WIDTH:
        for k in ARMS[w]:
            a2 = {**ARMS, w: [r for r in ARMS[w] if r != k]}
            loo.append((k, slope_from(a2)))
    targets = ["ref_oofavg@base_s1", "ref_insample_s1@base_s1", "ref_oof_s1@base_s1", "ref_oof_s2@base_s1",
               "ref_oof_s3@base_s1", "ens_12", "ens_12345", "ens_e126x2"]
    pred = {}
    for k in targets:
        d = P[k] - P["base_s1"]
        obs_b = d[idx].mean(1)
        diff_b = obs_b - sb * td[k]
        pred[k] = dict(test_delta=float(td[k]), predicted=s0 * float(td[k]), observed=float(d.mean()),
                       obs_minus_pred=float(d.mean() - s0 * td[k]), obs_minus_pred_ci=pct(diff_b),
                       predicted_ci=pct(sb * td[k]))
    res["slope"] = dict(slope=s0, slope_ci=pct(sb), loo_min=min(v for _, v in loo), loo_max=max(v for _, v in loo),
                        loo=dict(loo), per_target=pred,
                        note="cases resampled, slope re-estimated per resample; test-set deltas held fixed")

    # ---------------------------------------------------------------- Welch (major issue 6)
    welch = {}
    for arm, ks in ARMS.items():
        if arm == "C=96 (base)":
            continue
        row = {}
        for lab, f in (("test", t), ("official", lambda k: float(P[k].mean()))):
            a, b = np.array([f(k) for k in ks]), np.array([f(k) for k in B])
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            hw = stats.t.ppf(0.975, df) * np.sqrt(va + vb)
            dlt = a.mean() - b.mean()
            row[lab] = dict(delta=float(dlt), ci=[float(dlt - hw), float(dlt + hw)], df=float(df))
        welch[arm] = row
    res["welch"] = welch

    # ---------------------------------------------------------------- two-way bootstrap (major issue 7)
    def twoway(arm_runs, base_runs, paired=False):
        """Resample runs within each group and cases jointly. paired=True: arm_runs[i] is applied to base_runs[i]."""
        out = np.empty(NBOOT)
        for i, ix in enumerate(idx):
            if paired:
                j = rng.integers(0, len(arm_runs), len(arm_runs))
                out[i] = np.mean([(P[arm_runs[r]] - P[base_runs[r]])[ix].mean() for r in j])
            else:
                ja = rng.integers(0, len(arm_runs), len(arm_runs))
                jb = rng.integers(0, len(base_runs), len(base_runs))
                out[i] = (np.mean([P[arm_runs[r]][ix].mean() for r in ja])
                          - np.mean([P[base_runs[r]][ix].mean() for r in jb]))
        return out

    tw = {}
    ref = [f"ref_oofavg@{b}" for b in B]
    for lab, (arm, base, paired) in {
            "averaged refiner vs its base (5 bases)": (ref, B, True),
            "weighted loss vs base": (ARMS["Weighted loss"], B, False),
            "C=126 vs base": (ARMS["C=126"], B, False),
            "dictionary networks (4) vs base": (ARMS["Dictionary networks (4 runs)"], B, False)}.items():
        est = (np.mean([(P[a] - P[b]).mean() for a, b in zip(arm, base)]) if paired
               else np.mean([P[k].mean() for k in arm]) - np.mean([P[k].mean() for k in base]))
        bo = twoway(arm, base, paired)
        d_cases = (np.mean([P[a] - P[b] for a, b in zip(arm, base)], 0) if paired
                   else np.mean([P[k] for k in arm], 0) - np.mean([P[k] for k in base], 0))
        tw[lab] = dict(estimate=float(est), ci_two_way=pct(bo), ci_cases_only=pct(d_cases[idx].mean(1)))
    # the 5-seed ensemble is defined by its members: only cases can be resampled; the seed side is shown by the
    # spread of the 2-seed ensemble gain over all ten pairs (ensemble minus the mean of its two members)
    pairs = [(i, j) for i in range(1, 6) for j in range(i + 1, 6)]
    g2 = [float((P[f"ens_{i}{j}"] - (P[f"base_s{i}"] + P[f"base_s{j}"]) / 2).mean()) for i, j in pairs]
    d5 = P["ens_12345"] - np.mean([P[b] for b in B], 0)
    tw["5-seed ensemble vs base seed mean"] = dict(estimate=float(d5.mean()), ci_cases_only=pct(d5[idx].mean(1)),
                                                   two_seed_gain_over_pairs=dict(mean=float(np.mean(g2)),
                                                                                 min=min(g2), max=max(g2)))
    res["twoway"] = tw

    # ---------------------------------------------------------------- primary contrasts (major issue 8)
    prim = {"averaged refiner vs its base (mean over 5 bases)": np.mean([P[f"ref_oofavg@{b}"] - P[b] for b in B], 0),
            "5-seed ensemble vs base seed mean": d5,
            "weighted loss (3) vs base seed mean": np.mean([P[k] for k in ARMS["Weighted loss"]], 0)
                                                    - np.mean([P[b] for b in B], 0),
            "C=126 (3) vs base seed mean": np.mean([P[k] for k in ARMS["C=126"]], 0) - np.mean([P[b] for b in B], 0),
            "dictionary networks (4) vs base seed mean": np.mean([P[k] for k in ARMS["Dictionary networks (4 runs)"]], 0)
                                                         - np.mean([P[b] for b in B], 0)}
    signs = rng.choice([-1.0, 1.0], size=(100000, n))
    pr = {}
    for lab, d in prim.items():
        bo = d[idx].mean(1)
        bca = stats.bootstrap((d,), np.mean, n_resamples=NBOOT, confidence_level=0.95, method="BCa",
                              random_state=np.random.default_rng(SEED)).confidence_interval
        perm = (signs * d).mean(1)
        p = float((np.sum(np.abs(perm) >= abs(d.mean()) - 1e-12) + 1) / (len(perm) + 1))
        pr[lab] = dict(estimate=float(d.mean()), ci95=pct(bo), ci99=pct(bo, 99), ci95_bca=[float(bca.low), float(bca.high)],
                       p_signflip=p)
    order = sorted(pr, key=lambda k: pr[k]["p_signflip"])
    m = len(order)
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pr[k]["p_signflip"]))
        pr[k]["p_holm"] = running
    res["primary"] = pr

    # ---------------------------------------------------------------- strata (major issues 9 and 10)
    strata = {}
    for cond in ("estimated", "official"):
        _, Q = load(cond)
        _, Qe = load(cond, "_oofest")
        six = np.array([c in SIX for c in cases])
        effects = {"averaged refiner vs its base (5 bases)": np.mean([Q[f"ref_oofavg@{b}"] - Q[b] for b in B], 0),
                   "retrained refiner (estimated masks) vs its base (5 bases)":
                       np.mean([Qe[f"ref_oofestavg@{b}"] - Qe[b] for b in B], 0),
                   "5-seed ensemble vs base seed mean": Q["ens_12345"] - np.mean([Q[b] for b in B], 0)}
        row = {}
        for lab, d in effects.items():
            r = {}
            for name, mask in (("six", six), ("other23", ~six)):
                dd = d[mask]
                ix = rng.integers(0, len(dd), (NBOOT, len(dd)))
                r[name] = dict(n=int(mask.sum()), estimate=float(dd.mean()), ci=pct(dd[ix].mean(1)))
            row[lab] = r
        strata[cond] = row
    res["strata"] = strata
    res["strata_definition"] = ("cases whose metal-geometry score for base seed 1 worsened by more than 1.5 when the "
                                "mask threshold was raised from 3,072 to 5,000 HU with 1-pixel erosion "
                                "(aapm29_eval/mask_calibration); next largest change 1.37 (case 08)")
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:200], "...\nwrote", OUT)


if __name__ == "__main__":
    main()
