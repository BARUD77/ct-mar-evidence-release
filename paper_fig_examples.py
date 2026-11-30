"""Example-image figure (test set): input, LI, Swin-UNet e96 s1, R9, ACDNet (grouped s42), ground truth.

Slice selection (fixed before any image was looked at; uses only the scored per-slice table):
  pool   = test slices of one region whose artifact-pixel count is in the top quartile of that region
           (so the artifact is large enough to see)
  rows   = body "typical": pool slice whose base s1 artifact RMSE is closest to the pool median
           head "typical": same rule on the head pool
           body "hard"   : pool slice closest to the 90th percentile of base s1 artifact RMSE
Every panel's artifact RMSE is recomputed here and asserted equal to evaluation_results_test/per_slice_parts.csv,
so the figure shows exactly the predictions that were scored.

Phases:
  python paper_fig_examples.py --phase extract   needs D: (test data + cached predictions) and preferably a GPU;
                                                 writes figures/paper/fig_examples_data.npz (HU, 3 slices)
  python paper_fig_examples.py                   plots from the npz only -> figures/paper/fig_examples.{pdf,png}
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
OUT = REPO / "figures" / "paper"
NPZ = OUT / "fig_examples_data.npz"
PARTS_CSV = REPO / "evaluation_results_test" / "per_slice_parts.csv"
CACHE = Path(r"cache\test_preds")
OOF = ["refiner_oof_s1.pt", "refiner_oof_s2.pt", "refiner_oof_s3.pt"]

COLS = [  # key in npz / per_slice_parts method, column title
    ("ma", "Metal-affected input"), ("li", "LI"), ("base_s1", "Swin-UNet (base)"),
    ("ref_oofavg@base_s1", "Base + avg. refiner"), ("gs_acdnet", "ACDNet"), ("gt", "Ground truth"),
]
ROWS = [("body", 0.5, "Body, typical"), ("head", 0.5, "Head, typical"), ("body", 0.9, "Body, hard")]
WINDOW = {"body": (-160.0, 240.0), "head": (-60.0, 140.0)}   # HU display windows (W400/L40, W200/L40)
ERR_MAX = 150.0                                              # |error| display range (HU)


# ----------------------------------------------------------------------------- selection
def per_slice_artifact():
    p = pd.read_csv(PARTS_CSV, usecols=["method", "region", "id", "slice", "part", "n", "sse"])
    p = p[(p.part == "artifact") & p.method.isin([k for k, _ in COLS if k != "gt"])]
    p = p.assign(rmse=np.sqrt(p.sse / p.n.clip(lower=1)))
    w = p.pivot_table(index=["region", "id", "slice"], columns="method", values="rmse").reset_index()
    n = p[p.method == "base_s1"].set_index(["region", "id"]).n
    w["n_art"] = w.set_index(["region", "id"]).index.map(n).values
    return w


def select(w):
    rows = []
    for region, q, label in ROWS:
        d = w[w.region == region]
        pool = d[d.n_art >= d.n_art.quantile(0.75)]
        target = pool.base_s1.quantile(q)
        best = pool.iloc[np.argmin((pool.base_s1 - target).abs().values)]
        rows.append(dict(region=region, label=label, q=q, id=int(best.id), slice=int(best["slice"]),
                         target=float(target), pool=len(pool)))
    return rows


# ----------------------------------------------------------------------------- extraction (D: + GPU)
def extract():
    import torch
    import evaluate_test_set as ets
    import evaluate_capacity_decomposition as cd
    from baselines.common.data import HU_MAX, HU_MIN, unpack_batch
    from models.near_metal_refiner import PX_MM, distance_mm, load_refiner

    span = HU_MAX - HU_MIN
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    w = per_slice_artifact()
    rows = select(w)
    ds = ets.test_dataset()
    sel, regions, ids = ets.slice_index(ds, 0)
    refs = [load_refiner(ets.REF_DIR / f, dev)[0] for f in OOF]
    cache = {k: np.load(CACHE / f"{k}.npy", mmap_mode="r") for k in ("base_s1", "gs_acdnet")}
    out = {}
    with torch.no_grad():
        for r, row in enumerate(rows):
            j = row["slice"]
            assert regions[j] == row["region"] and ids[j] == row["id"], (row, regions[j], ids[j])
            it = unpack_batch(ds[int(sel[j])], has_mask=True, has_li=True)
            ma, gt, li = (it[n][None].to(dev) for n in ("ma", "gt", "li"))
            metal = (it["mask"][None].to(dev) > 0.5)
            metal_np = metal[0, 0].cpu().numpy()
            base = torch.from_numpy(np.array(cache["base_s1"][j])[None, None]).to(dev)
            dist = torch.from_numpy(distance_mm(metal_np, PX_MM[row["region"]])[None, None]).to(dev)
            r9 = torch.stack([f(ma, li, base, dist, metal.float()) for f in refs]).mean(0)
            preds = {"ma": ma, "li": li, "base_s1": base, "ref_oofavg@base_s1": r9,
                     "gs_acdnet": torch.from_numpy(np.array(cache["gs_acdnet"][j])[None, None]).to(dev)}
            hu = {k: v[0, 0].clamp(0, 1).cpu().numpy() * span + HU_MIN for k, v in preds.items()}
            gt_hu = gt[0, 0].cpu().numpy() * span + HU_MIN
            ma_hu = ma[0, 0].cpu().numpy() * span + HU_MIN   # masks use the unclamped MA, as in scoring
            masks, _, _, _ = cd.slice_masks(gt_hu, ma_hu, metal_np, row["region"])
            art = masks["artifact"]
            ref = w[(w.region == row["region"]) & (w.id == row["id"])].iloc[0]
            for k, v in hu.items():
                e = float(np.sqrt(((v - gt_hu)[art] ** 2).mean()))
                assert abs(e - ref[k]) < 0.05, (row, k, e, ref[k])
                out[f"r{r}_{k}"] = v.astype(np.float32)
                out[f"r{r}_rmse_{k}"] = np.float32(e)
            out[f"r{r}_gt"] = gt_hu.astype(np.float32)
            out[f"r{r}_metal"] = metal_np
            out[f"r{r}_artifact"] = art
            out[f"r{r}_body"] = ~masks["air"] & ~metal_np   # patient pixels (air outside the body is not shown)
            print(f"row {r} {row['label']}: id {row['id']} (pool {row['pool']}, target {row['target']:.1f} HU) "
                  + ", ".join(f"{k} {out[f'r{r}_rmse_{k}']:.1f}" for k in hu))
    meta = np.array([f"{x['region']}|{x['label']}|{x['id']}|{x['q']}" for x in rows])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ, meta=meta, **out)
    print("wrote", NPZ)


# ----------------------------------------------------------------------------- plot (npz only)
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    import paper_figures as pf  # noqa: F401  (shared rcParams and palette)

    z = np.load(NPZ)
    meta = [m.split("|") for m in z["meta"]]
    # single-hue sequential ramp for |error|: dark -> palette orange -> pale (lightness monotone)
    err_cmap = LinearSegmentedColormap.from_list("err", ["#000000", "#7a2e10", pf.ORANGE, "#fde3d6"])
    metal_cmap = ListedColormap([pf.BLUE])
    nr, nc = len(meta), len(COLS)
    W = pf.DOUBLE
    cell = W / (nc + 0.32)
    fig = plt.figure(figsize=(W, cell * 2 * nr + 0.55))
    gs = fig.add_gridspec(2 * nr, nc, left=0.32 / (nc + 0.32), right=1.0, top=1 - 0.22 / (cell * 2 * nr + 0.55),
                          bottom=0.35 / (cell * 2 * nr + 0.55), wspace=0.03, hspace=0.03)
    for r, (region, label, sid, q) in enumerate(meta):
        lo, hi = WINDOW[region]
        gt = z[f"r{r}_gt"]
        metal = z[f"r{r}_metal"]
        art = z[f"r{r}_artifact"]
        body = z[f"r{r}_body"] | metal
        for c, (k, title) in enumerate(COLS):
            ax_img = fig.add_subplot(gs[2 * r, c])
            ax_err = fig.add_subplot(gs[2 * r + 1, c])
            img = z[f"r{r}_{k}"]
            ax_img.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="none")
            if k == "gt":
                # where the artifact RMSE is computed (pixel class "artifact"), drawn over the dimmed GT
                ax_err.set_facecolor("black")
                ax_err.imshow(gt, cmap="gray", vmin=lo, vmax=hi, alpha=0.45, interpolation="none")
                ov = np.ma.masked_where(~art, np.ones_like(gt))
                ax_err.imshow(ov, cmap=ListedColormap([pf.AQUA]), alpha=0.85, interpolation="none")
                ax_err.text(0.03, 0.97, "scored\npixels", transform=ax_err.transAxes, ha="left", va="top",
                            fontsize=6.5, color="white", linespacing=0.95,
                            bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.6))
            else:
                err = np.ma.masked_where(~body, np.abs(img - gt))
                ax_err.set_facecolor("black")
                ax_err.imshow(err, cmap=err_cmap, vmin=0, vmax=ERR_MAX, interpolation="none")
                ax_err.imshow(np.ma.masked_where(~metal, np.ones_like(gt)), cmap=metal_cmap, interpolation="none")
                ax_err.text(0.03, 0.97, f"{float(z[f'r{r}_rmse_{k}']):.1f}", transform=ax_err.transAxes,
                            ha="left", va="top", fontsize=7, color="white",
                            bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.6))
            for ax in (ax_img, ax_err):
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
            if r == 0:
                ax_img.set_title(title, fontsize=7.5, pad=3)
            if c == 0:
                ax_img.set_ylabel(f"{label}\nW{hi - lo:.0f}/L{(hi + lo) / 2:.0f}", fontsize=7, labelpad=3)
                ax_err.set_ylabel("|error|", fontsize=7, labelpad=3)
    # colour bar for the error rows
    cax = fig.add_axes([0.32 / (nc + 0.32) + 0.02, 0.12 / (cell * 2 * nr + 0.55), 0.28, 0.1 / (cell * 2 * nr + 0.55)])
    sm = plt.cm.ScalarMappable(cmap=err_cmap, norm=plt.Normalize(0, ERR_MAX))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.set_ticks([0, 50, 100, 150])
    fig.text(0.32 / (nc + 0.32) + 0.31, 0.17 / (cell * 2 * nr + 0.55),
             "|prediction − ground truth| (HU), patient only; number = artifact-pixel RMSE (HU); blue = metal",
             fontsize=6.5, va="center", ha="left", color=pf.INK2)
    pf.save(fig, "fig_examples")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("extract", "plot"), default="plot")
    a = ap.parse_args()
    extract() if a.phase == "extract" else plot()
