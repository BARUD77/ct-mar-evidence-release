"""Paper figures (IEEE Access) from saved evaluation outputs only; no model is run and no new data is read
except the training-pool thumbnails in splits/thumbs.npz (ground truth, train/val only).

Figures (figures/paper/, PDF + PNG):
  fig_leakage           nearest-training-slice similarity: old per-slice split vs grouped split vs test set
  fig_transfer          validation vs test vs 29-case effects of every intervention (vs base s1)
  fig_capacity          error vs model width (seeds as dots), test set and 29 official cases
  fig_effects_forest    test-set effects with block-bootstrap CIs against the seed spread
  fig_refiner_distance  refiner effect by distance from metal (test set), against the seed spread per band

Palette: dataviz reference categorical slots blue / orange / aqua plus neutral gray, validated all-pairs
(CVD dE 9.2 protan/deutan worst, normal-vision 24.0); groups also differ by marker shape.
Run: python paper_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parent
OUT = REPO / "figures" / "paper"
TEST = REPO / "evaluation_results_test"

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
SINGLE, DOUBLE = 3.5, 7.16   # IEEE column widths (in)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.dpi": 300, "lines.linewidth": 1.5, "legend.frameon": False, "pdf.fonttype": 42,
})

# intervention groups: colour + marker (identity is never colour alone)
GROUPS = {
    "seed":     dict(color=GRAY,   marker="o", label="Other seed (base, C = 96)"),
    "loss":     dict(color=ORANGE, marker="s", label="Artifact-weighted loss"),
    "capacity": dict(color=BLUE,   marker="^", label="Model width (C = 48 / 72 / 126)"),
    "refiner":  dict(color=AQUA,   marker="D", label="Near-metal refiner"),
}
RUNS = (  # key, group, short label
    [(f"base_s{s}", "seed", f"seed {s}") for s in (2, 3, 4, 5)]
    + [(f"aw4_s{s}", "loss", f"weighted loss, s{s}") for s in (1, 2, 3)] + [("aw4lp1_s1", "loss", "weighted + low-pass, s1")]
    + [(f"e48_s{s}", "capacity", f"C48, s{s}") for s in (1, 2, 3)]
    + [(f"e72_s{s}", "capacity", f"C72, s{s}") for s in (1, 2)]
    + [(f"e126_s{s}", "capacity", f"C126, s{s}") for s in (1, 2, 3)]
    + [(f"ref_oof_s{s}@base_s1", "refiner", f"cross-fitted refiner {s}") for s in (1, 2, 3)]
    + [("ref_insample_s1@base_s1", "refiner", "in-sample refiner"), ("ref_oofavg@base_s1", "refiner", "averaged refiner")]
)
PARAMS_M = {"e48": 7.4, "e72": 15.9, "e96": 27.7, "e126": 47.3}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ----------------------------------------------------------------------------- data
def test_deltas(region="body", metric="rmse_artifact"):
    p = pd.read_csv(TEST / "paired_vs_base_s1.csv")
    p = p[(p.region == region) & (p.metric == metric)].set_index("method")
    return p[["delta", "lo", "hi"]]


def val_deltas():
    """Validation body artifact-pixel RMSE change vs base s1 (same metric as the test endpoint)."""
    out = {}
    eff = pd.read_csv(REPO / "evaluation_results_refiner" / "effects.csv")
    eff = eff[(eff.region == "body") & (eff.part == "artifact") & (eff.vs == "base_s1")].drop_duplicates("method")
    out.update(dict(zip(eff.method, eff.delta)))
    dec = json.load(open(REPO / "evaluation_results_loss_ablation" / "decision.json"))
    out.update({k.split("@")[0]: v["effect"][0] for k, v in dec.items() if "@" in k and isinstance(v, dict) and "effect" in v})
    return out


def aapm29_scores():
    out = {}
    m = json.load(open(REPO / "aapm29_eval" / "loss_ablation" / "summary_loss_ablation_wmetal.json"))["methods"]
    out.update({k.split("@")[0]: v["final_score"] for k, v in m.items()})
    m = json.load(open(REPO / "aapm29_eval" / "refiner" / "summary_wmetal.json"))
    m = m.get("methods", m)
    out.update({k: v["final_score"] for k, v in m.items() if isinstance(v, dict) and "final_score" in v})
    return out


# ----------------------------------------------------------------------------- figures
def fig_leakage():
    """ECDF of each evaluation slice's similarity to its most similar training slice."""
    ov = json.load(open(TEST / "test_overlap.json"))
    p999 = ov["null_random_pair_p99.9"]
    old = pd.read_csv(REPO / "evaluation_results_data_audit" / "nn_val_to_train.csv")
    tst = pd.read_csv(TEST / "test_overlap.csv")
    z = np.load(REPO / "splits" / "thumbs.npz")
    split = pd.read_csv(REPO / "splits" / "grouped_split_v1.csv")
    sp = {(r, int(i)): s for r, i, s in zip(split.region, split.id, split.split)}
    is_val = np.array([sp[(r, int(i))] == "val" for r, i in zip(z["region"], z["id"])])
    X = z["thumb"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), sharey=True)
    for ax, r in zip(axes, ("body", "head")):
        reg = z["region"] == r
        Q, R = X[reg & is_val], X[reg & ~is_val]
        grouped = np.concatenate([(Q[s:s + 512] @ R.T).max(1) for s in range(0, len(Q), 512)])
        sets = [("Per-slice split (val)", old[old.region == r].sim_thumb.values, ORANGE, "-"),
                ("Grouped split (val)", grouped, BLUE, "-"),
                ("Test set", tst[tst.region == r].nn_sim_grouped.values, AQUA, "--")]
        ns = []
        for lab, v, c, ls in sets:
            v = np.sort(v)
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, ls=ls, lw=1.6,
                    label=lab if r == "body" else None)
            ns.append(f"{lab.split(' (')[0].split(',')[0]}: n = {len(v)}")
        ax.axvline(p999[r], color=INK2, lw=0.8, ls=":")
        ax.text(p999[r], 0.04, " random-pair\n 99.9th pct", color=INK2, fontsize=6.5, ha="right", va="bottom")
        ax.set_xlim(0.55, 1.0)
        ax.set_title(f"{'a' if r == 'body' else 'b'}  {r.capitalize()} slices", loc="left", color=INK)
        ax.set_xlabel("Similarity to most similar training slice (NCC)")
        ax.text(0.565, 0.97, "\n".join(ns), va="top", fontsize=6.5, color=INK2)
    axes[0].set_ylabel("Cumulative fraction of slices")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig_leakage")


def fig_transfer():
    """Validation vs test vs official effects of every grouped-split run (vs base seed 1). Panels b and c include the
    ensembles and dictionary networks (no validation value) and the proportional-transfer line from the width arms
    (evaluation_results_transfer/stats.json, written by analyze_transfer.py)."""
    val, tst, s29 = val_deltas(), test_deltas(), aapm29_scores()
    val["ens_12"] = val.get("ens_s1s2")
    off = pd.read_csv(REPO / "evaluation_results_transfer" / "official_paired.csv").set_index("method").d_s1
    st_json = json.load(open(REPO / "evaluation_results_transfer" / "stats.json"))
    slope = st_json["width_slope_per_hu"]
    extra = ([(k, "ens", l) for k, l in [("ens_12", "2 × C96"), ("ens_12345", "5 × C96"), ("ens_e48x3", "3 × C48"),
                                         ("ens_e126x2", "2 × C126")]]
             + [(k, "dict", l) for k, l in [("gs_acdnet", "ACDNet s42"), ("gs_acdnet_s43", "ACDNet s43"),
                                            ("gs_oscnetplus", "OSCNet+ s42"), ("gs_oscnetplus_s43", "OSCNet+ s43")]])
    rows = [dict(key=k, group=g, label=l, val=val.get(k), test=tst.delta.get(k), d29=off.get(k))
            for k, g, l in list(RUNS) + extra]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fig_transfer_data.csv", index=False) if OUT.exists() else None
    styles = dict(GROUPS, ens=dict(color=INK2, marker="P", label="Equal-weight ensemble"),
                  dict=dict(color=INK, marker="X", label="Dictionary network"))
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.55))
    panels = [(axes[0], "val", "test", "Validation Δ (HU)", "Test Δ (HU)", None, "a  Validation → test"),
              (axes[1], "test", "d29", "Test Δ (HU)", "Official score Δ", None, "b  Test → 29 official cases"),
              (axes[2], "test", "d29", "Test Δ (HU)", "Official score Δ", 5.0, "c  Panel b, |test Δ| ≤ 5 HU")]
    for ax, x, y, xl, yl, lim, title in panels:
        d = df.dropna(subset=[x, y])
        if lim is not None:
            d = d[d[x].abs() <= lim]
        for g, st in styles.items():
            sub = d[d.group == g]
            ax.scatter(sub[x], sub[y], s=22, c=st["color"], marker=st["marker"], edgecolors="white", linewidths=0.6,
                       label=st["label"], zorder=3)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        r = np.corrcoef(d[x], d[y])[0, 1]
        txt = f"r = {r:.3f} (n = {len(d)})"
        if y == "d29":
            xx = np.array([d[x].min(), d[x].max()])
            ax.plot(xx, slope * xx, color=INK2, lw=0.8, ls="--", zorder=2)
        tx, ha, ty = (0.97, "right", 0.10) if y == "d29" else (0.03, "left", 0.97)
        ax.text(tx, ty, txt, transform=ax.transAxes, va="bottom" if y == "d29" else "top", ha=ha, fontsize=6.8,
                color=INK2)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title, loc="left")
    lo, hi = df[["val", "test"]].min().min() - 1, df[["val", "test"]].max().max() + 1
    axes[0].plot([lo, hi], [lo, hi], color=INK2, lw=0.7, ls=":", zorder=1)
    rr = df[df.key == "ref_oofavg@base_s1"].iloc[0]
    axes[2].annotate("averaged\nrefiner", (rr.test, rr.d29), xytext=(3, -8), ha="center", va="top",
                     textcoords="offset points", fontsize=6.3, color=INK2, linespacing=0.9)
    rr = df[df.key == "e48_s3"].iloc[0]
    axes[1].annotate(rr.label, (rr.test, rr.d29), xytext=(-5, 0), ha="right", va="center", textcoords="offset points",
                     fontsize=6.5, color=INK2)
    axes[1].text(0.03, 0.97, "dashed: proportional\ntransfer (width arms)", transform=axes[1].transAxes,
                 va="top", ha="left", fontsize=6.5, color=INK2)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    save(fig, "fig_transfer")
    return df


def fig_capacity():
    rm = pd.read_csv(TEST / "summary_rmse.csv")
    rm = rm[rm.region == "body"].set_index("method").artifact
    s29 = aapm29_scores()
    seeds = {"e48": [1, 2, 3], "e72": [1, 2], "e96": [1, 2, 3, 4, 5], "e126": [1, 2, 3]}
    key = lambda w, s: f"base_s{s}" if w == "e96" else f"{w}_s{s}"
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.4))
    for ax, src, yl, title in [(axes[0], rm, "Body artifact-pixel RMSE (HU)", "a  Test set (body)"),
                               (axes[1], s29, "Official final score", "b  29 official cases")]:
        xs, means = [], []
        for w, ss in seeds.items():
            v = np.array([src[key(w, s)] for s in ss if key(w, s) in src])
            x = PARAMS_M[w]
            jitter = np.linspace(-0.035, 0.035, len(v)) if len(v) > 1 else [0]
            ax.scatter(x * np.exp(jitter), v, s=14, c=BLUE, alpha=0.55, edgecolors="white", linewidths=0.5, zorder=3,
                       label="Single seed" if w == "e48" else None)
            xs.append(x)
            means.append(v.mean())
        ax.plot(xs, means, color=BLUE, lw=1.6, marker="o", ms=4, zorder=4, label="Mean over seeds")
        ax.set_xscale("log")
        ax.set_xticks(list(PARAMS_M.values()))
        ax.set_xticklabels([f"{v:g}\nC = {w[1:]}\n{len(seeds[w])} seeds" for w, v in PARAMS_M.items()], fontsize=7)
        ax.minorticks_off()
        ax.set_xlabel("Parameters (millions, log scale)")
        ax.set_ylabel(yl)
        ax.set_title(title, loc="left")
        ax.margins(y=0.18)
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fig_capacity")


def fig_effects_forest():
    tst = test_deltas()
    seeds = [0.0] + [tst.delta[f"base_s{s}"] for s in (2, 3, 4, 5)]
    rows = [(k, g, l) for k, g, l in RUNS if g != "seed"]
    ens = [("ens_12", "2 × C96 (s1 + s2)"), ("ens_12345", "5 × C96"), ("ens_e48x3", "3 × C48"), ("ens_e126x2", "2 × C126")]
    dic = [(k, l) for k, l in [("gs_acdnet", "ACDNet s42"), ("gs_acdnet_s43", "ACDNet s43"),
                               ("gs_oscnetplus", "OSCNet+ s42"), ("gs_oscnetplus_s43", "OSCNet+ s43")] if k in tst.index]
    order = ([(k, "seed", l) for k, g, l in RUNS if g == "seed"] + rows[:4] + rows[4:12] + [(k, "ens", l) for k, l in ens]
             + rows[12:] + [(k, "dict", l) for k, l in dic])
    XMAX = 12.0
    fig, ax = plt.subplots(figsize=(SINGLE, 4.5))
    band = json.load(open(REPO / "evaluation_results_transfer" / "stats.json"))["pi_one_vs_one_test"]
    ax.axvspan(-band, band, color=GRAY, alpha=0.18, lw=0, zorder=0)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    ylab = []
    for i, (k, g, l) in enumerate(order):
        y = len(order) - 1 - i
        d, lo, hi = tst.loc[k, ["delta", "lo", "hi"]]
        st = GROUPS.get(g, dict(color=INK, marker="X") if g == "dict" else dict(color=INK2, marker="P"))
        if d > XMAX:
            ax.annotate(f"{d:+.1f} →", (XMAX, y), xytext=(-2, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=6.5, color=INK2)
        else:
            ax.plot([lo, min(hi, XMAX)], [y, y], color=st["color"], lw=1.4, solid_capstyle="round", zorder=2)
            ax.scatter([d], [y], s=20, c=st["color"], marker=st["marker"], edgecolors="white", linewidths=0.6, zorder=3)
        ylab.append(l)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(ylab[::-1], fontsize=7)
    ax.set_xlim(-9.5, XMAX)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in body artifact-pixel RMSE\nvs base seed 1 (HU)")
    ax.text(-band + 0.15, len(order) - 0.3, f"±{band:.1f} HU band", ha="left", va="bottom", fontsize=6.5,
            color=INK2, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_ylim(-0.7, len(order) + 0.4)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=v["color"], marker=v["marker"], lw=1.4, ms=4.5, label=v["label"]) for v in GROUPS.values()]
    hs.append(Line2D([], [], color=INK2, marker="P", lw=1.4, ms=4.5, label="Equal-weight ensemble"))
    hs.append(Line2D([], [], color=INK, marker="X", lw=1.4, ms=4.5, label="Dictionary network"))
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.35, -0.16), ncol=2, fontsize=6.3)
    save(fig, "fig_effects_forest")


def fig_refiner_distance():
    rm = pd.read_csv(TEST / "summary_rmse.csv").set_index(["method", "region"])
    bands = ["d0-5", "d5-10", "d10-20", "d20-40", "d>=40"]
    names = ["0–5", "5–10", "10–20", "20–40", "≥40"]
    x = np.arange(len(bands))
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.4))
    for ax, r in zip(axes, ("body", "head")):
        base = rm.loc[("base_s1", r), bands].values.astype(float)
        sd = np.array([rm.loc[(f"base_s{s}", r), bands].values.astype(float) - base for s in (2, 3, 4, 5)] + [0 * base])
        ax.fill_between(x, sd.min(0), sd.max(0), color=GRAY, alpha=0.22, lw=0, label="Range of base seeds 2–5")
        ax.axvspan(1.5, 2.5, color=AQUA, alpha=0.07, lw=0)
        top = r == "head"
        ax.text(2, 0.97 if top else 0.03, "gate ramp", transform=ax.get_xaxis_transform(), ha="center",
                va="top" if top else "bottom", fontsize=6.5, color=INK2)
        for s in (1, 2, 3):
            v = rm.loc[(f"ref_oof_s{s}@base_s1", r), bands].values.astype(float) - base
            ax.plot(x, v, color=GRAY, lw=1.0, marker="o", ms=2.5, label="Single cross-fitted refiner" if s == 1 else None)
        v = rm.loc[("ref_oofavg@base_s1", r), bands].values.astype(float) - base
        ax.plot(x, v, color=AQUA, lw=2.0, marker="D", ms=4, label="Averaged refiner (mean of 3)")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_xlabel("Distance from metal (mm)")
        ax.set_title(f"{'a' if r == 'body' else 'b'}  {r.capitalize()} test slices" +
                     (" (seen patients)" if r == "head" else ""), loc="left")
    axes[0].set_ylabel("RMSE change vs base seed 1 (HU)")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig_refiner_distance")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_leakage()
    df = fig_transfer()
    fig_capacity()
    fig_effects_forest()
    fig_refiner_distance()
    print(df.round(3).to_string(index=False))
