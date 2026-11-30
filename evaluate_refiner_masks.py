"""Does the refiner's mask dependence show up in distribution? (post hoc, 2026-11-24; validation data only)

The refiner was trained with the exact metal masks of the training data. On the official cases the mask is estimated
with the rule fill_holes(input >= 3072 HU). This script applies that rule to the VALIDATION slices (grouped split v1)
and scores the refiners with
  true       the dataset's metal mask for the gate, the distance map and the mask channel (as trained)
  estimated  the estimated mask for those three inputs
The base model and its LI input are unchanged (LI from the true mask), so only the refiner's direct use of the mask
differs. Scoring always uses the TRUE mask (pixel classes, 2-px dilation), as in every other evaluation.

Purpose: if the official-case failure is reproduced here, validation can be used to develop a mask-consistent refiner
without looking at the official cases again.
Outputs: evaluation_results_refiner_masks/per_slice.csv, summary.csv
Usage:   python evaluate_refiner_masks.py [--max_slices 0] [--refiners refiner_oof_s1.pt,...] [--tag name]
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parent
for _p in (REPO, REPO / "colab"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from baselines.common.data import HU_MAX, HU_MIN, build_datasets, unpack_batch  # noqa: E402
from models.swin_unet_dual.load import load_swin  # noqa: E402
from models.near_metal_refiner import PX_MM, distance_mm, load_refiner  # noqa: E402
import evaluate_capacity_decomposition as cd  # noqa: E402

OUT = REPO / "evaluation_results_refiner_masks"
DATA = dict(ma_dir=r"data_npy\input\MA_image", gt_dir=r"data_npy\GT", li_dir=r"data_npy\input\LI",
            mask_dir=r"data_npy\input\metal_mask")
CK = Path(r"checkpoints\Models_artifact weighted")
BASE = CK / "best_loss_base_e96_s1.pt"
CFG = REPO / "models" / "swin_unet_v2" / "config.yaml"
OOF = ["refiner_oof_s1.pt", "refiner_oof_s2.pt", "refiner_oof_s3.pt"]
PARTS = ["artifact", "d0-5", "d5-10", "d10-20", "d20-40"]
SPAN = HU_MAX - HU_MIN


def estimate_mask(ma_norm):
    """Test-time rule of the official-case pipeline: fill_holes(input >= 3072 HU). The dataset clips at 3072 HU, so
    'input >= 3072' is 'clipped input at its maximum'."""
    return ndi.binary_fill_holes(ma_norm >= 1.0 - 1e-6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max_slices", type=int, default=0)
    ap.add_argument("--refiners", default=",".join(OOF), help="files in refiner_runs/ whose corrections are averaged")
    ap.add_argument("--ref_dir", default=str(REPO / "refiner_runs"))
    ap.add_argument("--tag", default="oofavg")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _, val = build_datasets(split_file=str(REPO / "splits" / "grouped_split_v1.csv"), **DATA)
    n = len(val) if not a.max_slices else min(a.max_slices, len(val))
    idx = np.arange(len(val)) if not a.max_slices else np.unique(np.linspace(0, len(val) - 1, n).astype(int))
    base, _ = load_swin("swinunet_v2", str(CFG), str(BASE), device=dev)
    files = a.refiners.split(",")
    refs = [load_refiner(Path(a.ref_dir) / f, dev)[0] for f in files]
    T = lambda x: torch.from_numpy(np.asarray(x, np.float32))[None, None].to(dev)
    rows, t0 = [], time.time()
    with torch.no_grad():
        for k, i in enumerate(idx):
            name = os.path.basename(val.pairs[i][0])
            region = "head" if "_head_" in name.lower() else "body"
            sid = int(re.search(r"img(\d+)", name).group(1))
            it = unpack_batch(val[int(i)], has_mask=True, has_li=True)
            ma, gt, li = (it[x][None].to(dev) for x in ("ma", "gt", "li"))
            m_true = (it["mask"][0] > 0.5).numpy()
            m_est = estimate_mask(it["ma"][0].numpy())
            b = base(torch.cat([ma, li], 1)).float()
            gt_hu, ma_hu = gt[0, 0].cpu().numpy() * SPAN + HU_MIN, ma[0, 0].cpu().numpy() * SPAN + HU_MIN
            masks, _, _, _ = cd.slice_masks(gt_hu, ma_hu, m_true, region)     # scoring: TRUE mask
            preds = {"base": b}
            for cond, m in (("true", m_true), ("estimated", m_est)):
                d = T(distance_mm(m, PX_MM[region]))
                preds[f"{a.tag}@{cond}"] = torch.stack([r(ma, li, b, d, T(m)) for r in refs]).mean(0)
            inter = (m_true & m_est).sum()
            dice = 2 * inter / max(m_true.sum() + m_est.sum(), 1)
            for key, p in preds.items():
                e2 = (p[0, 0].clamp(0, 1).cpu().numpy() * SPAN + HU_MIN - gt_hu) ** 2
                for part in PARTS:
                    rows.append(dict(method=key, region=region, id=sid, part=part, sse=float(e2[masks[part]].sum()),
                                     n=int(masks[part].sum()), dice=float(dice), area_true=int(m_true.sum()),
                                     area_est=int(m_est.sum())))
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(idx)} ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"per_slice_{a.tag}.csv", index=False)
    summarize(d, a.tag)


def summarize(d, tag):
    rng = np.random.default_rng(0)
    out = []
    for region in ("body", "head"):
        for part in PARTS:
            s = d[(d.region == region) & (d.part == part)]
            ps, pn = s.pivot_table(index="id", columns="method", values="sse"), s.pivot_table(index="id", columns="method", values="n")
            rm = lambda c, ix=slice(None): np.sqrt(ps[c].values[ix].sum() / max(pn[c].values[ix].sum(), 1))
            idx = rng.integers(0, len(ps), (2000, len(ps)))
            rec = dict(region=region, part=part, n_slices=len(ps), base=rm("base"))
            for cond in ("true", "estimated"):
                c = f"{tag}@{cond}"
                bo = np.array([rm(c, ix) - rm("base", ix) for ix in idx])
                rec.update({f"{cond}": rm(c), f"{cond}_delta": rm(c) - rm("base"), f"{cond}_lo": float(np.percentile(bo, 2.5)),
                            f"{cond}_hi": float(np.percentile(bo, 97.5))})
            out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(OUT / f"summary_{tag}.csv", index=False, float_format="%.3f")
    m = d[d.method == "base"].drop_duplicates(["region", "id"])
    for region in ("body", "head"):
        mm = m[m.region == region]
        print(f"{region}: {len(mm)} slices; estimated vs true mask: mean Dice {mm.dice.mean():.3f}, "
              f"area ratio {mm.area_est.sum() / max(mm.area_true.sum(), 1):.2f}")
    pd.set_option("display.width", 220)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
