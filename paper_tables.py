"""Paper tables (IEEE Access) from saved evaluation outputs only; no model is run and no data is read.

Outputs (figures/paper/tables/):
  table_main.tex        main comparison (grouped-split models): test set (body, head) and the 29 official cases
  table_effects.tex     every run as a change vs base seed 1: validation, test (CI), official score (CI over cases)
  table_arms.tex        arm means vs the base seed mean with prediction bands; ensembles
  table_distance.tex    test RMSE by pixel class and distance from metal
  table_components.tex  official score per measure
  table_reference.tex   reference models trained on the per-slice split
  tables.md             all of them as Markdown (preview)

Sources: evaluation_results_test/*.csv, evaluation_results_transfer/*.csv (analyze_transfer.py), validation deltas via
paper_figures.val_deltas(), 29-case summaries in aapm29_eval/. LaTeX needs \\usepackage{booktabs}.
Run: python analyze_transfer.py; python paper_tables.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import paper_figures as pf

REPO = Path(__file__).resolve().parent
OUT = REPO / "figures" / "paper" / "tables"
TEST = REPO / "evaluation_results_test"
TRANSFER = REPO / "evaluation_results_transfer"
A29 = REPO / "aapm29_eval"
BASES = [f"base_s{s}" for s in range(1, 6)]
E126 = [f"e126_s{s}" for s in (1, 2, 3)]
E48 = [f"e48_s{s}" for s in (1, 2, 3)]
E72 = ["e72_s1", "e72_s2"]
AW = [f"aw4_s{s}" for s in (1, 2, 3)]
ACD = ["gs_acdnet", "gs_acdnet_s43"]
OSC = ["gs_oscnetplus", "gs_oscnetplus_s43"]
AVG_REF = "ref_oofavg@base_s1"

# trainable parameters (M), counted with model.parameters() on the built models (2026-11-22)
REFINER_M = 1.95
PARAMS = {"e48": 7.39, "e72": 15.87, "e96": 27.73, "e126": 47.32, "acdnet": 1.60, "oscnetplus": 1.28,
          "unet": 54.41, "adn": 11.30}


# ----------------------------------------------------------------------------- data
def load():
    rm = pd.read_csv(TEST / "summary_rmse.csv").set_index(["method", "region"])
    wm = pd.read_csv(TEST / "summary_whole.csv").set_index(["method", "region"])
    pair = pd.read_csv(TEST / "paired_vs_base_s1.csv")
    return rm, wm, pair


def scores29():
    """29-case final scores keyed by the test-set method names."""
    s = {}
    rename = {"input": "ma", "li": "li", "acdnet": "old_acdnet", "oscnetplus": "old_oscnetplus", "adn": "old_adn",
              "unet_ma": "old_unet_ma", "unet_ma_li": "old_unet_ma_li", "swin_v2_ma": "old_swin_ma",
              "swin_v2_ma_li": "old_swin_ma_li", "swin_spade_mask": "old_spade_mask",
              "swin_spade_soft": "old_spade_soft", "swin_wide": "old_swin_wide", "swin_dual_add": "old_dual_add",
              "swin_dual_gate": "old_dual_gate", "swin_dual_xattn_all": "old_dual_xattn_all",
              "ens_s1s2": "ens_12"}
    for f in ["summary_wmetal.json", "swin_dual/summary_swin_dual_wmetal.json",
              "loss_ablation/summary_loss_ablation_wmetal.json", "refiner/summary_wmetal.json",
              "grouped_baselines/summary_wmetal.json", "ensembles/summary_wmetal.json"]:
        if not (A29 / f).exists():
            continue
        m = json.load(open(A29 / f))
        m = m.get("methods", m)
        for k, v in m.items():
            if not (isinstance(v, dict) and "final_score" in v):
                continue
            k = k.replace("_wmetal", "").replace("@best", "")
            s[rename.get(k, k)] = float(v["final_score"])
    return s


# ----------------------------------------------------------------------------- formatting
def fnum(x, d):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{d}f}".replace("-", "−")


def fsigned(x, d):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    x = round(float(x), d)
    if x == 0:
        return fnum(0.0, d)
    return ("+" if x > 0 else "") + fnum(x, d)


def fci(lo, hi, d):
    return f"[{fnum(lo, d)}, {fnum(hi, d)}]"


def agg(vals, d, rng=True, signed=False):
    """Mean over runs; with three or more runs, mean ± SD (sample SD, n - 1) across the runs; with exactly two runs,
    both values ("a / b"), because an SD from two runs is only their difference / sqrt(2) (rng=False: mean only)."""
    vals = [float(v) for v in vals if v is not None and not np.isnan(v)]
    if not vals:
        return "—"
    f = fsigned if signed else fnum
    m = f(float(np.mean(vals)), d)
    if len(vals) == 1 or not rng:
        return m
    if len(vals) == 2:
        return f"{f(vals[0], d)} / {f(vals[1], d)}"
    return f"{m} ± {fnum(float(np.std(vals, ddof=1)), d)}"


def msd(vals, d, signed=False):
    return agg(vals, d, True, signed)


TEX_SUB = [(" ± ", "\\,$\\pm$\\,"),("|", "$|$"), ("−", "$-$"), ("–", "--"), ("×", "$\\times$"), ("≥", "$\\geq$"), ("†", "$^\\dagger$"),
           ("±", "$\\pm$"), ("%", "\\%"), ("&", "\\&"), ("_", "\\_"), ("Δ", "$\\Delta$"), ("‡", "$^\\ddagger$")]


def tex(s):
    for a, b in TEX_SUB:
        s = s.replace(a, b)
    return s


class Table:
    """Rows are lists of cells or ('group', title). Writes LaTeX (booktabs) and Markdown."""

    def __init__(self, name, caption, label, header, align, note, wide=True, header_top=None, size="footnotesize",
                 colsep=4):
        self.name, self.caption, self.label, self.header, self.align = name, caption, label, header, align
        self.note, self.wide, self.header_top, self.rows = note, wide, header_top, []
        self.size, self.colsep = size, colsep

    def add(self, *cells):
        self.rows.append(list(cells))

    def group(self, title):
        self.rows.append(("group", title))

    def latex(self):
        env = "table*" if self.wide else "table"
        n = len(self.header)
        L = [f"\\begin{{{env}}}[!t]", "\\centering", f"\\{self.size}", f"\\caption{{{tex(self.caption)}}}",
             f"\\label{{{self.label}}}", f"\\setlength{{\\tabcolsep}}{{{self.colsep}pt}}",
             f"\\begin{{tabular}}{{{self.align}}}",
             "\\toprule"]
        if self.header_top:
            cells, rules = [], []
            col = 1
            for title, span in self.header_top:
                cells.append(f"\\multicolumn{{{span}}}{{c}}{{{tex(title)}}}" if title else
                             ("" if span == 1 else f"\\multicolumn{{{span}}}{{c}}{{}}"))
                if title:
                    rules.append(f"\\cmidrule(lr){{{col}-{col + span - 1}}}")
                col += span
            L.append(" & ".join(cells) + " \\\\")
            L.append(" ".join(rules))
        L.append(" & ".join(tex(h) for h in self.header) + " \\\\")
        L.append("\\midrule")
        first = True
        for r in self.rows:
            if r[0] == "group":
                if not first:
                    L.append("\\midrule")
                L.append(f"\\multicolumn{{{n}}}{{l}}{{\\textit{{{tex(r[1])}}}}} \\\\")
            else:
                L.append(" & ".join(tex(c) for c in r) + " \\\\")
            first = False
        L += ["\\bottomrule", "\\end{tabular}"]
        if self.note:
            L.append(f"\\par\\vspace{{2pt}}\\parbox{{\\linewidth}}{{\\scriptsize {tex(self.note)}}}")
        L.append(f"\\end{{{env}}}")
        return "\n".join(L) + "\n"

    def markdown(self):
        n = len(self.header)
        top = ""
        if self.header_top:
            top = "Column groups: " + "; ".join(f"{t} ({s} col.)" for t, s in self.header_top if t) + "\n\n"
        L = [f"### {self.caption}", "", top + "| " + " | ".join(self.header) + " |", "|" + "---|" * n]
        for r in self.rows:
            L.append(f"| **{r[1]}** |" + " |" * (n - 1) if r[0] == "group" else "| " + " | ".join(r) + " |")
        if self.note:
            L += ["", self.note]
        return "\n".join(L) + "\n"

    def write(self):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{self.name}.tex").write_text(self.latex(), encoding="utf-8")
        return self.markdown()


# ----------------------------------------------------------------------------- tables
def _main_cells(rm, wm, s29, members, params):
    ba = [rm.loc[(m, "body"), "artifact"] for m in members]
    sc = [s29.get(m, np.nan) for m in members]
    return [params, str(len(members)),
            msd(ba, 1), msd([rm.loc[(m, "body"), "all"] for m in members], 1),
            msd([wm.loc[(m, "body"), "ssim"] for m in members], 4),
            msd([wm.loc[(m, "body"), "aapm_streak_amplitude_hu"] for m in members], 1),
            msd([rm.loc[(m, "head"), "artifact"] for m in members], 1),
            msd(sc, 3)]


MAIN_HEADER = ["Method", "Params (M)", "Runs", "Artifact RMSE", "All-pixel RMSE", "SSIM", "Streak amp.",
               "Artifact RMSE", "Final score"]
MAIN_TOP = [("", 3), ("Test, body (864 slices)", 4), ("Test, head† (136)", 1), ("29 official cases", 1)]


def table_main(rm, wm, s29):
    t = Table("table_main",
              "Models trained on the scan-grouped split: held-out test set (1,000 slices) and the 29 official "
              "AAPM CT-MAR cases",
              "tab:main", MAIN_HEADER, "lrr" + "c" * 6,
              "Test RMSE in HU, pooled over pixels; artifact pixels exclude metal dilated by 2 px. Rows with several "
              "runs give the mean ± sample standard deviation over training seeds; two-run rows give both run values "
              "(seed 42 / seed 43). Other rows are single evaluated models; an "
              "ensemble or refiner row is one model built from the listed number of trained networks. SSIM is "
              "whole-image; streak amplitude is adapted from the official scorer (not official). Official score: "
              "0 = ground truth, 4 = worst level of the scale; lower is better. †Head test patients also occur in training "
              "(seen patients).",
              header_top=MAIN_TOP, colsep=2)
    c = lambda members, params: _main_cells(rm, wm, s29, members, params)
    t.group("Inputs")
    t.add("Metal-affected input", "—", "—", *c(["ma"], "")[2:])
    t.add("Linear interpolation (LI)", "—", "—", *c(["li"], "")[2:])
    t.group("Swin-UNet")
    t.add("Base, C = 96", *c(BASES, fnum(PARAMS["e96"], 1)))
    t.add("Wide, C = 126", *c(E126, fnum(PARAMS["e126"], 1)))
    t.add("Ensemble of 5 base seeds", fnum(5 * PARAMS["e96"], 1), "5 nets", *c(["ens_12345"], "")[2:])
    t.add("Ensemble of 2 wide seeds", fnum(2 * PARAMS["e126"], 1), "2 nets", *c(["ens_e126x2"], "")[2:])
    t.add("Base seed 1 + averaged refiner", fnum(PARAMS["e96"] + 3 * REFINER_M, 1), "1 + 3 nets", *c([AVG_REF], "")[2:])
    t.group("Dictionary networks")
    t.add("ACDNet", *c(ACD, fnum(PARAMS["acdnet"], 1)))
    t.add("OSCNet+", *c(OSC, fnum(PARAMS["oscnetplus"], 1)))
    return t


def table_reference(rm, wm, s29):
    t = Table("table_reference",
              "Reference models trained on the per-slice split (one run each; not comparable with "
              "Table~\\ref{tab:main})",
              "tab:reference", MAIN_HEADER[:2] + MAIN_HEADER[3:], "lr" + "c" * 6,
              "Columns as in the main table. These models were trained on a split with train–validation leakage and "
              "a different set of training slices; they are listed as descriptive context only. †Seen patients.",
              header_top=[("", 2)] + MAIN_TOP[1:])
    for m, lab, p in [("old_unet_ma", "U-Net, MA input", "unet"), ("old_unet_ma_li", "U-Net, MA + LI input", "unet"),
                      ("old_adn", "ADN", "adn"),
                      ("old_acdnet", "ACDNet", "acdnet"), ("old_oscnetplus", "OSCNet+", "oscnetplus"),
                      ("old_swin_ma", "Swin-UNet, MA input", "e96"), ("old_swin_ma_li", "Swin-UNet, MA + LI input", "e96"),
                      ("old_spade_soft", "Swin-UNet, SPADE with soft artifact map", "e96"),
                      ("old_spade_mask", "Swin-UNet, SPADE with metal mask", "e96"),
                      ("old_dual_add", "Dual-encoder Swin-UNet, additive fusion", "e96"),
                      ("old_dual_gate", "Dual-encoder Swin-UNet, gated fusion", "e96"),
                      ("old_dual_xattn_all", "Dual-encoder Swin-UNet, cross-attention", "e96"),
                      ("old_swin_wide", "Swin-UNet, C = 126", "e126")]:
        if (m, "body") not in rm.index:
            continue
        cells = _main_cells(rm, wm, s29, [m], "")
        par = fnum(PARAMS[p], 1) if not ("SPADE" in lab or "Dual" in lab) else "—"
        t.add(lab, par, *cells[2:])
    return t


def table_effects(pair, s29):
    val = pf.val_deltas()
    val["ens_12"] = val.get("ens_s1s2", np.nan)
    p = pair[(pair.region == "body") & (pair.metric == "rmse_artifact")].set_index("method")
    off = pd.read_csv(TRANSFER / "official_paired.csv").set_index("method")
    st = json.load(open(TRANSFER / "stats.json"))
    t = Table("table_effects",
              "Every run as a change relative to base seed 1: body artifact-pixel RMSE (HU) on validation and test, "
              "and the official score on the 29 challenge cases",
              "tab:effects",
              ["Run", "Validation Δ", "Test Δ", "95% CI (slices)", "Score", "Δ vs seed 1", "95% CI (cases)",
               "Δ vs seed mean"],
              "l" + "c" * 7,
              "Each row is a single run or a single evaluated model, so no SD applies; configuration means ± SD are "
              "in Table~\\ref{tab:arms}. "
              f"Base seed 1: test body artifact RMSE 58.0 HU, official score {fnum(s29['base_s1'], 3)}; mean of the "
              f"five base seeds {fnum(st['official_seed_mean'], 3)}. Negative = better. Intervals are paired bootstraps "
              "(test: blocks of 20 slices; official: over the 29 cases) and cover sampling only, not training "
              "randomness. For two independently trained runs of one configuration, the 95% prediction band from the "
              f"five base seeds is ±{fnum(st['pi_one_vs_one_test'], 1)} HU and ±{fnum(st['pi_one_vs_one_official'], 3)} "
              "in official score. Base seed 1 is the best base seed on the official cases, so the last column gives "
              "the change relative to the base seed mean. — = not evaluated.",
              header_top=[("", 1), ("Body artifact RMSE", 3), ("29 official cases", 4)])
    groups = [("Other seeds of the base model (C = 96)", [(f"base_s{s}", f"Seed {s}") for s in (2, 3, 4, 5)]),
              ("Artifact-weighted loss", [(f"aw4_s{s}", f"Weighted loss, seed {s}") for s in (1, 2, 3)]
               + [("aw4lp1_s1", "Weighted + low-pass loss, seed 1")]),
              ("Model width", [(f"e48_s{s}", f"C = 48, seed {s}") for s in (1, 2, 3)]
               + [(f"e72_s{s}", f"C = 72, seed {s}") for s in (1, 2)]
               + [(f"e126_s{s}", f"C = 126, seed {s}") for s in (1, 2, 3)]),
              ("Ensembles (equal weight)", [("ens_12", "2 × C96 (seeds 1 + 2)"), ("ens_12345", "5 × C96"),
                                            ("ens_e48x3", "3 × C48"), ("ens_e126x2", "2 × C126")]),
              ("Near-metal refiner on base seed 1", [(f"ref_oof_s{s}@base_s1", f"Cross-fitted refiner {s}")
                                                    for s in (1, 2, 3)]
               + [("ref_insample_s1@base_s1", "In-sample refiner"), (AVG_REF, "Averaged refiner (mean of the 3 cross-fitted)")]),
              ("Dictionary networks", [("gs_acdnet", "ACDNet, seed 42"), ("gs_acdnet_s43", "ACDNet, seed 43"),
                                       ("gs_oscnetplus", "OSCNet+, seed 42"), ("gs_oscnetplus_s43", "OSCNet+, seed 43")])]
    for g, runs in groups:
        t.group(g)
        for k, lab in runs:
            r = p.loc[k] if k in p.index else None
            o = off.loc[k] if k in off.index else None
            t.add(lab, fsigned(val.get(k, np.nan), 2),
                  fsigned(r.delta, 2) if r is not None else "—",
                  fci(r.lo, r.hi, 2) if r is not None else "—",
                  fnum(o.score, 3) if o is not None else "—",
                  fsigned(o.d_s1, 3) if o is not None else "—",
                  fci(o.lo_s1, o.hi_s1, 3) if o is not None else "—",
                  fsigned(o.d_mean, 3) if o is not None else "—")
    return t


def table_arms(rm, s29):
    a = pd.read_csv(TRANSFER / "arm_means.csv").set_index("arm")
    t = Table("table_arms",
              "Configuration means relative to the mean of the five base seeds, with the prediction band for "
              "training randomness, and equal-weight ensembles",
              "tab:arms",
              ["Configuration", "Params (M)", "Runs", "Mean ± SD", "Δ", "Band", "Welch CI", "Mean ± SD", "Δ", "Band",
               "Welch CI"],
              "lrr" + "c" * 8,
              "Mean ± SD: mean and sample standard deviation of the configuration's own runs; for two-run "
              "configurations the mean and both run values. Δ: configuration mean minus the base seed mean. Band: 95% "
              "prediction half-width for that difference if the configuration had no effect, from the base seed "
              "standard deviation (t distribution, 4 degrees of freedom); it assumes the base model's seed variance and "
              "is a calibration for the base configuration only. Welch CI: 95% interval for Δ that uses each "
              "configuration's own variance (Welch–Satterthwaite degrees of freedom; very wide for two runs). The "
              "pooled dictionary row combines two architectures and is descriptive only. Ensembles are single "
              "evaluated models built from base seeds, so no band applies; 2 × C96 gives the mean ± SD over all ten "
              "seed pairs (the pairs share members, so this SD is not that of independent runs). Official-case "
              "comparisons are post hoc. — = not applicable.",
              header_top=[("", 3), ("Test body artifact RMSE (HU)", 4), ("Official score (29 cases)", 4)],
              size="scriptsize", colsep=3)
    w = json.load(open(TRANSFER / "review2.json"))["welch"]
    runs = {"C=96 (base)": BASES, "Weighted loss": AW, "C=48": E48, "C=72": E72, "C=126": E126, "ACDNet": ACD,
            "OSCNet+": OSC, "Dictionary networks (4 runs)": ACD + OSC}

    def mcell(vals, mean, sd, d):
        if len(vals) == 2:
            return f"{fnum(mean, d)} ({fnum(vals[0], d)} / {fnum(vals[1], d)})"
        return f"{fnum(mean, d)} ± {fnum(sd, d)}"
    par = {"C=96 (base)": "e96", "Weighted loss": "e96", "C=48": "e48", "C=72": "e72", "C=126": "e126",
           "ACDNet": "acdnet", "OSCNet+": "oscnetplus"}
    names = {"C=96 (base)": "Base, C = 96", "Weighted loss": "Artifact-weighted loss, C = 96", "C=48": "C = 48",
             "C=72": "C = 72", "C=126": "C = 126", "Dictionary networks (4 runs)": "ACDNet and OSCNet+ pooled"}
    t.group("Independent training runs")
    for arm in ["C=96 (base)", "Weighted loss", "C=48", "C=72", "C=126", "ACDNet", "OSCNet+",
                "Dictionary networks (4 runs)"]:
        r = a.loc[arm]
        base = arm == "C=96 (base)"
        tv = [float(rm.loc[(k, "body"), "artifact"]) for k in runs[arm]]
        ov = [float(s29[k]) for k in runs[arm]]
        assert abs(np.mean(tv) - r.test_mean) < 1e-4 and abs(np.mean(ov) - r.official_mean) < 1e-6, arm
        wt, wo = (None, None) if base else (w[arm]["test"], w[arm]["official"])
        t.add(names.get(arm, arm), fnum(PARAMS[par[arm]], 1) if arm in par else "—", str(int(r.n)),
              mcell(tv, r.test_mean, r.test_sd, 1), "—" if base else fsigned(r.test_diff, 1),
              "—" if base else "±" + fnum(r.test_pi, 1), "—" if base else fci(*wt["ci"], 1),
              mcell(ov, r.official_mean, r.official_sd, 3), "—" if base else fsigned(r.official_diff, 3),
              "—" if base else "±" + fnum(r.official_pi, 3), "—" if base else fci(*wo["ci"], 3))
    t.group("Ensembles of independently trained networks")
    tm, om = a.loc["C=96 (base)", "test_mean"], a.loc["C=96 (base)", "official_mean"]
    pairs = [f"ens_{i}{j}" for i in range(1, 6) for j in range(i + 1, 6)]
    for lab, members, params, n in [("3 × C48", ["ens_e48x3"], 3 * PARAMS["e48"], "3 nets"),
                                    ("2 × C96 (mean of 10 pairs)", pairs, 2 * PARAMS["e96"], "2 nets"),
                                    ("5 × C96", ["ens_12345"], 5 * PARAMS["e96"], "5 nets"),
                                    ("2 × C126", ["ens_e126x2"], 2 * PARAMS["e126"], "2 nets")]:
        tv = [float(rm.loc[(m, "body"), "artifact"]) for m in members]
        ov = [float(s29[m]) for m in members]
        te, of = float(np.mean(tv)), float(np.mean(ov))
        t.add(lab, fnum(params, 1), n, msd(tv, 1), fsigned(te - tm, 1), "—", "—", msd(ov, 3), fsigned(of - om, 3),
              "—", "—")
    return t


def table_primary():
    r = json.load(open(TRANSFER / "review2.json"))
    pr, tw = r["primary"], r["twoway"]
    t = Table("table_primary",
              "Five primary official-case contrasts (post hoc, exploratory): change in official score on the 29 cases",
              "tab:primary",
              ["Contrast", "Runs", "Δ score", "95% CI (cases)", "95% BCa", "99% CI", "95% CI (runs × cases)",
               "p (sign-flip)", "p (Holm)"],
              "lc" + "c" * 7,
              "Δ: negative = better. Intervals over cases are paired bootstraps over the 29 cases (10,000 resamples; "
              "percentile unless stated). Runs × cases: training runs and cases resampled jointly; for the averaged "
              "refiner the pairs (base seed, refiner on that base) are resampled; the five-seed ensemble is defined "
              "by its members, so only cases can be resampled. p: two-sided sign-flip permutation test on the "
              "per-case differences (100,000 permutations); Holm: adjusted over the five contrasts. The contrasts were "
              "named after the official cases had been scored.",
              header_top=None, size="scriptsize", colsep=3)
    rows = [("Averaged refiner vs its base", "5 bases", "averaged refiner vs its base (mean over 5 bases)",
             "averaged refiner vs its base (5 bases)"),
            ("5-seed ensemble vs base seed mean", "5 + 5", "5-seed ensemble vs base seed mean",
             "5-seed ensemble vs base seed mean"),
            ("Weighted loss vs base seed mean", "3 + 5", "weighted loss (3) vs base seed mean", "weighted loss vs base"),
            ("C = 126 vs base seed mean", "3 + 5", "C=126 (3) vs base seed mean", "C=126 vs base"),
            ("Dictionary networks vs base seed mean", "4 + 5", "dictionary networks (4) vs base seed mean",
             "dictionary networks (4) vs base")]
    for lab, runs, kp, kt in rows:
        p, w = pr[kp], tw[kt]
        two = fci(*w["ci_two_way"], 3) if "ci_two_way" in w else "—"
        t.add(lab, runs, fsigned(p["estimate"], 3), fci(*p["ci95"], 3), fci(*p["ci95_bca"], 3), fci(*p["ci99"], 3),
              two, f"{p['p_signflip']:.3f}".replace("0.000", "<0.001"), f"{p['p_holm']:.3f}".replace("0.000", "<0.001"))
    return t


def table_distance(rm):
    cols = ["artifact", "mild", "clean", "d0-5", "d5-10", "d10-20", "d20-40", "d>=40"]
    t = Table("table_distance",
              "Test RMSE (HU) by pixel class and by distance from metal",
              "tab:distance",
              ["Method", "Artifact", "Mild", "Clean", "0–5", "5–10", "10–20", "20–40", "≥40"],
              "l" + "c" * 8,
              "Pixel classes are set by the input artifact (smoothed |input − ground truth|) and are disjoint; distance "
              "bands (mm from metal) cover all patient pixels outside the dilated metal. Rows with several runs give "
              "the mean ± sample standard deviation over seeds; two-run rows give both run values; other rows are "
              "single evaluated models. "
              "†Seen patients.",
              header_top=[("", 1), ("Pixel class", 3), ("Distance from metal (mm)", 5)], size="scriptsize")
    rows = [("LI", ["li"]), ("Base, C = 96 (5 seeds)", BASES), ("Wide, C = 126 (3 seeds)", E126),
            ("Ensemble of 5 base seeds", ["ens_12345"]), ("Base seed 1 + averaged refiner", [AVG_REF]),
            ("ACDNet (2 seeds)", ACD), ("OSCNet+ (2 seeds)", OSC)]
    for region, title in [("body", "Body (864 slices)"), ("head", "Head† (136 slices)")]:
        t.group(title)
        for lab, members in rows:
            t.add(lab, *[msd([rm.loc[(m, region), c] for m in members], 1) for c in cols])
    return t


def table_components():
    c = pd.read_csv(TRANSFER / "official_components.csv").set_index("method").rename(index={"ens_s1s2": "ens_12"})
    cols = ["rmse", "ssim", "noise", "sobel_rel_avg", "streakamplitude", "metal_geometry_comb", "bone_geometry_comb",
            "spr_maxdiff_rel", "final"]
    t = Table("table_components",
              "Official score per measure on the 29 challenge cases (mean over cases; 0 = ground truth, "
              "4 = worst level)",
              "tab:components",
              ["Method", "CT number", "SSIM", "Noise", "Sharpness", "Streaks", "Metal geom.", "Bone geom.",
               "Proton range", "Final"],
              "l" + "c" * 9,
              "The final score is the mean of the eight measures. Rows with several runs give the mean ± sample "
              "standard deviation over seeds; two-run rows give both run values; other rows are single evaluated "
              "models. Scores are with the estimated metal masks.",
              header_top=None, size="scriptsize", colsep=2)
    rows = [("Metal-affected input", ["input"]), ("LI", ["li"]),
            ("Base, C = 96 (5 seeds)", BASES),
            ("Base seed 1", ["base_s1"]), ("Base seed 1 + in-sample refiner", ["ref_insample_s1@base_s1"]),
            ("Base seed 1 + averaged refiner", [AVG_REF]),
            ("Artifact-weighted loss (3 seeds)", AW), ("Wide, C = 126 (3 seeds)", E126),
            ("Ensemble of 5 base seeds", ["ens_12345"]), ("ACDNet (2 seeds)", ACD), ("OSCNet+ (2 seeds)", OSC)]
    for lab, members in rows:
        if all(m in c.index for m in members):
            t.add(lab, *[msd(c.loc[members, k].tolist(), 3) for k in cols])
    return t


def table_masks(rm):
    import analyze_masks as am
    e = pd.read_csv(TRANSFER / "masks_effects.csv").set_index("effect")
    a = pd.read_csv(TRANSFER / "masks_arms.csv").set_index("arm")
    st = json.load(open(TRANSFER / "masks_stats.json"))
    R = {c: json.load(open(A29 / "all_models" / f"summary_{c}.json"))["methods"] for c in ("estimated", "official")}
    members = dict(am.ARMS)
    members["Averaged refiner (on each of 5 base seeds)"] = None          # paired per base seed, see below

    def per_seed(k, c, field):
        """Per-run effects (vs the base seed mean; refiner: vs its own base seed) whose mean is the table's Δ."""
        if members[k] is None:
            return [R[c][f"ref_oofavg@{b}"][field] - R[c][b][field] for b in BASES]
        base = float(np.mean([R[c][b][field] for b in BASES]))
        return [R[c][m][field] - base for m in members[k]]

    def test_cell(k, r):
        if members[k] is None:
            return fsigned(r.test_delta, 1)                               # base seed 1 only
        base = float(np.mean([rm.loc[(b, "body"), "artifact"] for b in BASES]))
        return msd([rm.loc[(m, "body"), "artifact"] - base for m in members[k]], 1, signed=True)
    t = Table("table_masks",
              "The same interventions on the test set and on the 29 official cases, with the estimated and with the "
              "official metal masks: change in artifact-pixel RMSE (HU) and in official score",
              "tab:masks",
              ["Intervention", "Test Δ", "Δ RMSE", "Δ score", "Δ RMSE", "Δ score"],
              "lc" + "c" * 4,
              "Δ: change relative to the mean of the five base seeds (averaged refiner: relative to its own base model, "
              "mean over the five base seeds on the official cases; its test value is for base seed 1). With several runs, "
              "Δ is given as mean ± sample standard deviation of the per-run changes (averaged refiner: over the five "
              "base seeds it was applied to), or as both per-run changes for two-run rows; other rows are single "
              "evaluated models. "
              "RMSE is the paper's in-distribution metric applied to the official cases: "
              "network output before metal reinsertion, artifact pixels, official metal mask dilated by 2 px excluded in "
              "both conditions. Second line of each row: 95% CI of Δ, paired bootstrap over the 29 cases (sampling "
              "only). Base seeds (mean ± SD): test "
              f"{msd([rm.loc[(b, 'body'), 'artifact'] for b in BASES], 1)} HU; estimated mask "
              f"{msd([R['estimated'][b]['artifact_rmse_hu'] for b in BASES], 1)} HU and score "
              f"{msd([R['estimated'][b]['final_score'] for b in BASES], 3)}; official mask "
              f"{msd([R['official'][b]['artifact_rmse_hu'] for b in BASES], 1)} HU and score "
              f"{msd([R['official'][b]['final_score'] for b in BASES], 3)}. The estimated mask (threshold at 3,072 HU) is the "
              f"challenge-compliant pipeline (mean Dice against the official masks {fnum(st['mask_dice']['estimated'], 2)}); "
              "the official mask is a diagnostic that uses information unavailable at test time.",
              header_top=[("", 1), ("Test set", 1), ("Official cases, estimated mask", 2),
                          ("Official cases, official mask", 2)], colsep=6)
    rows = [("Model width", [("C = 48", "C = 48 (3 seeds)"), ("C = 72", "C = 72 (2 seeds)"), ("C = 126", "C = 126 (3 seeds)")]),
            ("Loss", [("Artifact-weighted loss", "Weighted loss (3 seeds)")]),
            ("Ensembles", [("Ensemble of 5 base seeds", "5 × C96"), ("Ensemble of 2 wide seeds", "2 × C126")]),
            ("Methods with the metal mask as a direct input",
             [("Averaged refiner (on each of 5 base seeds)", "Averaged refiner (5 base seeds)"),
              ("ACDNet", "ACDNet (2 seeds)"), ("OSCNet+", "OSCNet+ (2 seeds)")])]
    for g, items in rows:
        t.group(g)
        for k, lab in items:
            r = e.loc[k]
            cells, cis = [lab, test_cell(k, r)], ["", ""]
            for c in ("estimated", "official"):
                pa, ps = per_seed(k, c, "artifact_rmse_hu"), per_seed(k, c, "final_score")
                # the per-run mean must reproduce the stored effect
                assert abs(np.mean(ps) - r[f"score_{c}"]) < 1e-5 and abs(np.mean(pa) - r[f"art_{c}"]) < 1e-3, (k, c)
                cells += [msd(pa, 1, signed=True), msd(ps, 3, signed=True)]
                cis += [fci(r[f"art_{c}_lo"], r[f"art_{c}_hi"], 1), fci(r[f"score_{c}_lo"], r[f"score_{c}_hi"], 3)]
            t.add(*cells)
            t.add(*cis)                                                    # second line: case-bootstrap CIs
    return t


def leakage_per_seed(rm):
    """Per grouped-split seed: leakage and trained-on effects (their mean over seeds is the stored effect)."""
    from evaluate_leakage_effect import FAMILIES
    ps = pd.read_csv(REPO / "evaluation_results_leakage" / "per_slice.csv")
    ps = ps[ps.part == "artifact"]
    out = {}
    for region in ("body", "head"):
        for fam, (old, news) in FAMILIES.items():
            res = {}
            for subset in ("both", "mem"):
                s = ps[(ps.region == region) & (ps.subset == subset)].groupby("model")[["sse", "n"]].sum()
                r = lambda k: float(np.sqrt(s.loc[k, "sse"] / s.loc[k, "n"]))
                res[subset] = [(r(old) - r(k)) - (rm.loc[(old, region), "artifact"] - rm.loc[(k, region), "artifact"])
                               for k in news]
            out[(region, fam)] = res
    return out


def table_leakage(rm):
    d = pd.read_csv(REPO / "evaluation_results_leakage" / "summary.csv")
    d = d[d.part == "artifact"].set_index(["region", "family"])
    seeds = leakage_per_seed(rm)
    t = Table("table_leakage",
              "Effect of the per-slice split's leakage on artifact-pixel RMSE (HU): models trained on the per-slice "
              "split against models of the same architecture trained on the grouped split",
              "tab:leakage",
              ["Model family", "Leakage effect", "95% CI", "Trained-on effect", "Leakage effect", "95% CI",
               "Trained-on effect"],
              "l" + "c" * 6,
              "Leakage effect: difference between the per-slice-split model and the grouped-split runs on validation "
              "slices held out by both splits, minus the same difference on the test set (negative: the per-slice model "
              "benefits from related training slices). Trained-on effect: the same contrast on 300 grouped-validation "
              "slices that the per-slice model was trained on. Effects are mean ± sample standard deviation over the "
              "grouped-split seeds, each compared with the one per-slice-split run of its family; intervals are paired "
              "bootstraps over slices. The body slices come from 24 scan units; the 13 head slices (seen patients) all "
              "come from one unit, so the head intervals cover only the variation within that unit. Grouped-split runs: "
              "five (C = 96), three (C = 126) and two (dictionary networks) seeds.",
              wide=True,
              header_top=[("", 1), (f"Body ({int(d.loc[('body', 'ACDNet'), 'both_n'])} slices held out by both)", 3),
                          (f"Head ({int(d.loc[('head', 'ACDNet'), 'both_n'])} slices held out by both)", 3)])
    for fam in ["Swin-UNet, C = 96", "Swin-UNet, C = 126", "ACDNet", "OSCNet+"]:
        cells = [fam]
        for region in ("body", "head"):
            r, sd = d.loc[(region, fam)], seeds[(region, fam)]
            assert abs(np.mean(sd["both"]) - r.leakage_effect) < 2e-3 and abs(np.mean(sd["mem"]) - r.memorisation_effect) < 2e-3
            cells += [msd(sd["both"], 1, signed=True), fci(r.leakage_lo, r.leakage_hi, 1), msd(sd["mem"], 1, signed=True)]
        t.add(*cells)
    return t


def main():
    rm, wm, pair = load()
    s29 = scores29()
    md = ["# Paper tables (generated by paper_tables.py; do not edit by hand)", ""]
    for t in [table_main(rm, wm, s29), table_effects(pair, s29), table_arms(rm, s29), table_distance(rm),
              table_components(), table_masks(rm), table_leakage(rm), table_reference(rm, wm, s29), table_primary()]:
        md.append(t.write())
        print("wrote", OUT / f"{t.name}.tex")
    old = OUT / "table_capacity.tex"
    if old.exists():
        old.unlink()                      # replaced by table_arms.tex (2026-11-24)
    (OUT / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", OUT / "tables.md")


if __name__ == "__main__":
    main()
