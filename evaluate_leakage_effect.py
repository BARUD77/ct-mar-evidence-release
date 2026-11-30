"""Does the per-slice split's leakage change measured performance? (post hoc, added 2026-11-24 after external review)

Design. Take the slices that are in the validation part of BOTH splits ("held out by both"). For these slices
  * models trained on the per-slice split never saw the slice, but saw its neighbours from the same scan
    (and possibly re-simulated twins) in training;
  * models trained on the scan-grouped split saw neither.
The same pairs of models are also compared on the held-out test set (evaluation_results_test/), where no model has
related training slices. The leakage effect is the difference-in-differences

    [RMSE_perslice - RMSE_grouped](held out by both)  -  [RMSE_perslice - RMSE_grouped](test set)

As an upper reference, the same contrast is computed on grouped-validation slices that were TRAINING slices of the
per-slice split (the per-slice model was trained on them directly; a random sample of --n_mem slices).

Model families (same architecture and recipe within a family):
  Swin-UNet C=96, MA+LI   per-slice: old_swin_ma_li   grouped: base_s1..s5
  Swin-UNet C=126         per-slice: old_swin_wide    grouped: e126_s1..s3
  ACDNet                  per-slice: old_acdnet       grouped: gs_acdnet, gs_acdnet_s43
  OSCNet+                 per-slice: old_oscnetplus   grouped: gs_oscnetplus, gs_oscnetplus_s43

Metric: pooled RMSE (HU) on artifact pixels and on all patient pixels, classes as in the test-set evaluation
(evaluate_capacity_decomposition.slice_masks). Training-pool data only; the test set is not read.
Outputs: evaluation_results_leakage/per_slice.csv, summary.csv, summary.json
Usage:   python evaluate_leakage_effect.py [--n_mem 300] [--max_slices 0] ; python evaluate_leakage_effect.py --analyze
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
for _p in (REPO, REPO / "colab"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
OUT = REPO / "evaluation_results_leakage"
FAMILIES = {"Swin-UNet, C = 96": ("old_swin_ma_li", [f"base_s{i}" for i in range(1, 6)]),
            "Swin-UNet, C = 126": ("old_swin_wide", [f"e126_s{i}" for i in (1, 2, 3)]),
            "ACDNet": ("old_acdnet", ["gs_acdnet", "gs_acdnet_s43"]),
            "OSCNet+": ("old_oscnetplus", ["gs_oscnetplus", "gs_oscnetplus_s43"])}
DATA = dict(ma_dir=r"data_npy\input\MA_image", gt_dir=r"data_npy\GT", li_dir=r"data_npy\input\LI",
            mask_dir=r"data_npy\input\metal_mask")
PARTS = ["artifact", "mild", "clean", "d0-5", "d5-10"]


def subsets():
    """(region, id) -> subset label for the grouped-validation slices."""
    old = pd.read_csv(REPO / "evaluation_results_data_audit" / "groups.csv")[["region", "id", "split"]]
    new = pd.read_csv(REPO / "splits" / "grouped_split_v1.csv")[["region", "id", "split"]]
    m = new.merge(old, on=["region", "id"], suffixes=("_grouped", "_perslice"))
    v = m[m.split_grouped == "val"]
    return {(r.region, int(r.id)): ("both" if r.split_perslice == "val" else "mem") for r in v.itertuples()}


def run(args):
    import torch
    import evaluate_test_set as ets
    import evaluate_capacity_decomposition as cd
    from baselines.common.data import HU_MAX, HU_MIN, build_datasets, unpack_batch

    span = HU_MAX - HU_MIN
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sub = subsets()
    _, val_ds = build_datasets(split_file=str(REPO / "splits" / "grouped_split_v1.csv"), **DATA)
    names = [os.path.basename(val_ds.pairs[i][0]) for i in range(len(val_ds))]
    reg = ["head" if "_head_" in s.lower() else "body" for s in names]
    ids = [int(re.search(r"img(\d+)", s).group(1)) for s in names]
    lab = [sub.get((r, i)) for r, i in zip(reg, ids)]
    assert all(x is not None for x in lab), "validation slice missing from the split tables"
    both = [i for i, x in enumerate(lab) if x == "both"]
    mem = [i for i, x in enumerate(lab) if x == "mem"]
    rng = np.random.default_rng(0)
    mem = sorted(rng.choice(mem, size=min(args.n_mem, len(mem)), replace=False).tolist())
    sel = both + mem
    if args.max_slices:
        sel = both[:args.max_slices] + mem[:args.max_slices]
    print(f"grouped validation {len(val_ds)} slices: held out by both {len(both)} "
          f"(body {sum(reg[i] == 'body' for i in both)}), memorised sample {len(mem)}; evaluating {len(sel)}", flush=True)

    # data and scoring masks once
    items = {}
    for i in sel:
        it = unpack_batch(val_ds[i], has_mask=True, has_li=True)
        metal = (it["mask"][0] > 0.5).numpy()
        gt_hu, ma_hu = it["gt"][0].numpy() * span + HU_MIN, it["ma"][0].numpy() * span + HU_MIN
        masks, _, _, _ = cd.slice_masks(gt_hu, ma_hu, metal, reg[i])
        masks["patient"] = masks["clean"] | masks["mild"] | masks["artifact"]
        items[i] = (it, gt_hu, masks)
    models = [m for old, new in FAMILIES.values() for m in [old] + new]
    zoo = ets.load_zoo()
    rows = []
    OUT.mkdir(exist_ok=True)
    for k in models:
        t0 = time.time()
        net, fwd = ets.build_single(k, dev, zoo)
        with torch.no_grad():
            for i in sel:
                it, gt_hu, masks = items[i]
                ma, li, mk = (it[n][None].to(dev) for n in ("ma", "li", "mask"))
                p = fwd(net, ma, li, mk).float()[0, 0].clamp(0, 1).cpu().numpy() * span + HU_MIN
                e2 = (p - gt_hu) ** 2
                for part in PARTS + ["patient"]:
                    rows.append(dict(model=k, region=reg[i], id=ids[i], subset=lab[i], part=part,
                                     sse=float(e2[masks[part]].sum()), n=int(masks[part].sum())))
        del net
        torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(OUT / "per_slice.csv", index=False)
        print(f"  {k:<20} done ({time.time() - t0:.0f} s)", flush=True)


def analyze():
    d = pd.read_csv(OUT / "per_slice.csv")
    test = pd.read_csv(REPO / "evaluation_results_test" / "summary_rmse.csv").set_index(["method", "region"])
    rng = np.random.default_rng(0)
    out, js = [], {}
    for region in ("body", "head"):
        for part, tcol in (("artifact", "artifact"), ("patient", None)):
            for fam, (old, news) in FAMILIES.items():
                rec = dict(region=region, part=part, family=fam)
                for subset in ("both", "mem"):
                    s = d[(d.region == region) & (d.part == part) & (d.subset == subset)]
                    piv_s = s.pivot_table(index="id", columns="model", values="sse")
                    piv_n = s.pivot_table(index="id", columns="model", values="n")
                    if old not in piv_s or len(piv_s) == 0:
                        continue
                    rm = lambda col, ix=slice(None): np.sqrt(piv_s[col].values[ix].sum() / max(piv_n[col].values[ix].sum(), 1))
                    o, g = rm(old), float(np.mean([rm(k) for k in news]))
                    idx = rng.integers(0, len(piv_s), (2000, len(piv_s)))
                    bo = np.array([rm(old, ix) - np.mean([rm(k, ix) for k in news]) for ix in idx])
                    rec.update({f"{subset}_n": len(piv_s), f"{subset}_perslice": o, f"{subset}_grouped": g,
                                f"{subset}_diff": o - g, f"{subset}_lo": float(np.percentile(bo, 2.5)),
                                f"{subset}_hi": float(np.percentile(bo, 97.5))})
                if tcol is not None:
                    to = float(test.loc[(old, region), tcol])
                    tg = float(np.mean([test.loc[(k, region), tcol] for k in news]))
                    rec.update(test_perslice=to, test_grouped=tg, test_diff=to - tg)
                    if "both_diff" in rec:
                        rec["leakage_effect"] = rec["both_diff"] - rec["test_diff"]
                        rec["leakage_lo"], rec["leakage_hi"] = rec["both_lo"] - rec["test_diff"], rec["both_hi"] - rec["test_diff"]
                    if "mem_diff" in rec:
                        rec["memorisation_effect"] = rec["mem_diff"] - rec["test_diff"]
                out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(OUT / "summary.csv", index=False, float_format="%.3f")
    b = df[(df.region == "body") & (df.part == "artifact")]
    js["body_artifact"] = b.set_index("family").to_dict(orient="index")
    (OUT / "summary.json").write_text(json.dumps(js, indent=1))
    cols = ["family", "both_n", "both_perslice", "both_grouped", "both_diff", "test_diff", "leakage_effect", "leakage_lo",
            "leakage_hi", "memorisation_effect"]
    for region in ("body", "head"):
        print(f"\n{region}, artifact pixels (HU):")
        print(df[(df.region == region) & (df.part == "artifact")][[c for c in cols if c in df]].round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_mem", type=int, default=300)
    ap.add_argument("--max_slices", type=int, default=0, help="smoke test: this many slices per subset")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if not a.analyze:
        run(a)
    analyze()
