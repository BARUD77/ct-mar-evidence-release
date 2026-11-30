"""Statistics for the transfer analysis (added 2026-11-24 after external review; post hoc, saved outputs only).

Reads the test-set summaries (evaluation_results_test/) and the 29-case summaries (aapm29_eval/); runs no model.
Outputs (evaluation_results_transfer/):
  official_paired.csv        every method vs base s1 and vs the mean of the five base seeds on the 29 official cases:
                             mean per-case difference with a paired bootstrap 95% CI over cases (10,000 resamples)
  official_components.csv    mean score per official measure, per method
  arm_means.csv              arms with >= 2 seeds vs the base (C=96) seed mean, on test (body artifact RMSE) and on the
                             official score, with a prediction half-width from the base seed SD (t, 4 d.o.f.)
  block_sensitivity.csv      test-set paired CI for a few comparisons with bootstrap blocks of 10 / 20 / 50 / 100 IDs
  stats.json                 seed SDs with chi-square CIs, prediction intervals, proportional-transfer slope from the
                             width arms and its predictions, correlations (with Fisher CIs), leave-one-case-out and
                             low-density-implant stratification
Run: python analyze_transfer.py [--skip_blocks]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent
OUT = REPO / "evaluation_results_transfer"
TEST = REPO / "evaluation_results_test"
A29 = REPO / "aapm29_eval"
METS = ["rmse", "ssim", "noise", "sobel_rel_avg", "streakamplitude", "metal_geometry_comb", "bone_geometry_comb",
        "spr_maxdiff_rel"]
BASES = [f"base_s{i}" for i in range(1, 6)]
LOW_DENSITY = ("02", "04", "05", "12", "13", "14")   # official metal thresholds 351-1901 HU (mask calibration study)
ARMS = {"C=96 (base)": BASES, "Weighted loss": ["aw4_s1", "aw4_s2", "aw4_s3"],
        "C=48": ["e48_s1", "e48_s2", "e48_s3"], "C=72": ["e72_s1", "e72_s2"], "C=126": ["e126_s1", "e126_s2", "e126_s3"],
        "ACDNet": ["gs_acdnet", "gs_acdnet_s43"], "OSCNet+": ["gs_oscnetplus", "gs_oscnetplus_s43"],
        "Dictionary networks (4 runs)": ["gs_acdnet", "gs_acdnet_s43", "gs_oscnetplus", "gs_oscnetplus_s43"]}
RENAME = {"ens_s1s2": "ens_12"}
NBOOT, SEED = 10000, 0


def load_official():
    S = {}
    for f in ["loss_ablation/summary_loss_ablation_wmetal.json", "refiner/summary_wmetal.json",
              "grouped_baselines/summary_wmetal.json", "ensembles/summary_wmetal.json", "summary_wmetal.json"]:
        m = json.load(open(A29 / f))
        m = m.get("methods", m)
        for k, v in m.items():
            if isinstance(v, dict) and "per_case_scores" in v:
                k = k.replace("_wmetal", "").replace("@best", "")
                S.setdefault(RENAME.get(k, k), v)
    return S


def sd_ci(x):
    x = np.asarray(x, float)
    n, sd = len(x), x.std(ddof=1)
    c = stats.chi2.ppf([0.975, 0.025], n - 1)
    return float(sd), float(sd * np.sqrt((n - 1) / c[0])), float(sd * np.sqrt((n - 1) / c[1]))


def fisher_ci(r, n):
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def main(skip_blocks=False):
    OUT.mkdir(exist_ok=True)
    S = load_official()
    cases = sorted(S["base_s1"]["per_case_scores"])
    pc = lambda k: np.array([np.mean([S[k]["per_case_scores"][c][m] for m in METS]) for c in cases])
    assert abs(pc("base_s1").mean() - S["base_s1"]["final_score"]) < 1e-9
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(cases), (NBOOT, len(cases)))
    seed_mean_pc = np.mean([pc(b) for b in BASES], 0)

    def paired(a, b):
        d = a - b
        bo = d[idx].mean(1)
        return float(d.mean()), float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))

    grouped = [k for k in S if not k.startswith(("input", "li", "old_", "acdnet", "oscnetplus", "adn", "unet", "swin_"))]
    rows = []
    for k in sorted(grouped):
        d1, dm = paired(pc(k), pc("base_s1")), paired(pc(k), seed_mean_pc)
        rows.append(dict(method=k, score=S[k]["final_score"], d_s1=d1[0], lo_s1=d1[1], hi_s1=d1[2],
                         d_mean=dm[0], lo_mean=dm[1], hi_mean=dm[2]))
    pd.DataFrame(rows).to_csv(OUT / "official_paired.csv", index=False, float_format="%.6f")
    comp = pd.DataFrame({k: {m: np.mean([S[k]["per_case_scores"][c][m] for c in cases]) for m in METS}
                         | {"final": S[k]["final_score"]} for k in S}).T
    comp.index.name = "method"
    comp.to_csv(OUT / "official_components.csv", float_format="%.6f")

    # ---- seed reference
    rm = pd.read_csv(TEST / "summary_rmse.csv").set_index(["method", "region"])
    art = lambda k, region="body": float(rm.loc[(k, region), "artifact"])
    t_seeds, o_seeds = [art(b) for b in BASES], [S[b]["final_score"] for b in BASES]
    sd_t, sd_o = sd_ci(t_seeds), sd_ci(o_seeds)
    tq = stats.t.ppf(0.975, 4)
    res = {"test_seed_sd": sd_t, "official_seed_sd": sd_o,
           "pi_one_vs_one_test": sd_t[0] * np.sqrt(2) * tq, "pi_one_vs_one_official": sd_o[0] * np.sqrt(2) * tq,
           "test_seed_mean": float(np.mean(t_seeds)), "official_seed_mean": float(np.mean(o_seeds))}
    arms = []
    for name, ks in ARMS.items():
        t, o, n = [art(k) for k in ks], [S[k]["final_score"] for k in ks], len(ks)
        hw = np.sqrt(1 / n + 1 / 5) * tq
        arms.append(dict(arm=name, n=n, test_mean=np.mean(t), test_diff=np.mean(t) - np.mean(t_seeds),
                         test_pi=sd_t[0] * hw, test_sd=np.std(t, ddof=1), head_mean=np.mean([art(k, "head") for k in ks]),
                         official_mean=np.mean(o), official_diff=np.mean(o) - np.mean(o_seeds),
                         official_pi=sd_o[0] * hw, official_sd=np.std(o, ddof=1)))
    pd.DataFrame(arms).to_csv(OUT / "arm_means.csv", index=False, float_format="%.6f")

    # ---- proportional transfer: official change per HU from the width arms (seed means)
    a = pd.DataFrame(arms).set_index("arm")
    x = np.array([a.loc[w, "test_diff"] for w in ("C=48", "C=72", "C=96 (base)", "C=126")])
    y = np.array([a.loc[w, "official_diff"] for w in ("C=48", "C=72", "C=96 (base)", "C=126")])
    slope = float((x * y).sum() / (x * x).sum())          # through the origin (the base arm is the reference)
    pair = pd.read_csv(TEST / "paired_vs_base_s1.csv")
    td = pair[(pair.region == "body") & (pair.metric == "rmse_artifact")].set_index("method").delta
    off = pd.DataFrame(rows).set_index("method")
    res["width_slope_per_hu"] = slope
    res["proportional_prediction"] = {
        k: dict(test_delta=float(td[k]), predicted=slope * float(td[k]), observed=float(off.loc[k, "d_s1"]),
                lo=float(off.loc[k, "lo_s1"]), hi=float(off.loc[k, "hi_s1"]))
        for k in ["ref_oofavg@base_s1", "ref_insample_s1@base_s1", "ref_oof_s1@base_s1", "ref_oof_s2@base_s1",
                  "ref_oof_s3@base_s1", "ens_12", "ens_12345", "ens_e126x2"]}

    # ---- correlations between test and official effects (all grouped-split runs with a test delta)
    ens_ok = ("ens_12", "ens_12345", "ens_e126x2", "ens_e48x3")      # other seed subsets are summarized by size
    both = [k for k in off.index if k in td.index and k not in ("base_s1", "ref_oof_s1@base_s2")
            and (not k.startswith("ens_") or k in ens_ok)]
    tx, oy = np.array([td[k] for k in both]), np.array([off.loc[k, "d_s1"] for k in both])
    sm = np.abs(tx) <= 5
    r_all, r_sm = float(np.corrcoef(tx, oy)[0, 1]), float(np.corrcoef(tx[sm], oy[sm])[0, 1])
    res["test_vs_official"] = dict(n=len(both), r=r_all, ci=fisher_ci(r_all, len(both)), n_small=int(sm.sum()),
                                   r_small=r_sm, ci_small=fisher_ci(r_sm, int(sm.sum())),
                                   spearman_small=float(stats.spearmanr(tx[sm], oy[sm])[0]))

    # ---- robustness on the official cases
    low = np.array([c in LOW_DENSITY for c in cases])
    rob = {}
    for k in ["ref_oofavg@base_s1", "ens_12345", "gs_acdnet", "e126_s2"]:
        d = pc(k) - pc("base_s1")
        loo = [(d.sum() - v) / (len(d) - 1) for v in d]
        rob[k] = dict(delta=float(d.mean()), loo_min=float(min(loo)), loo_max=float(max(loo)),
                      low_density=float(d[low].mean()), other=float(d[~low].mean()),
                      cases_better=int((d < 0).sum()))
    res["official_robustness"] = rob
    res["n_low_density"] = int(low.sum())
    (OUT / "stats.json").write_text(json.dumps(res, indent=2))

    # ---- test-set bootstrap: sensitivity to the block length
    if not skip_blocks:
        import analyze_test_set as ats
        parts = pd.read_csv(TEST / "per_slice_parts.csv", usecols=["method", "region", "id", "part", "sse", "n"])
        keep = ["base_s1", "base_s2", "base_s3", "base_s4", "base_s5", "ref_oofavg@base_s1", "ens_12345", "e126_s1", "gs_acdnet"]
        parts = parts[parts.method.isin(keep) & (parts.region == "body")]
        out = []
        for blk in (10, 20, 50, 100):
            ats.BLOCK = blk
            nb = int(((parts.id.max() - 1) // blk) + 1)
            counts = ats.boot_counts(nb, np.random.default_rng(0))
            for m in keep[1:]:
                d, lo, hi, _ = ats.paired_rmse(parts, m, "base_s1", "body", "artifact", counts)
                out.append(dict(block=blk, method=m, delta=d, lo=lo, hi=hi))
        ats.BLOCK = 20
        pd.DataFrame(out).to_csv(OUT / "block_sensitivity.csv", index=False, float_format="%.3f")
    print("wrote", OUT)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_blocks", action="store_true")
    r = main(ap.parse_args().skip_blocks)
    print(json.dumps({k: r[k] for k in ("test_seed_sd", "official_seed_sd", "pi_one_vs_one_test", "pi_one_vs_one_official",
                                        "width_slope_per_hu", "test_vs_official")}, indent=1))
