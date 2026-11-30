"""Estimated-mask inputs for the refiner training regions (post hoc, 2026-11-24; see
evaluation_results_refiner_masks/PREDECLARATION.md).

For every region file written by collect_crops.py (modes oof / val) this computes, from the FULL input image,
the estimated metal mask fill_holes(MA >= 3072 HU) and the distance to it, crops both to the region's box and
saves them as <out_root>/<mode>_est/<region>_<id>.npz (metal uint8, dist float16). Base predictions are not
recomputed. The test set is not used.

Usage: python refiner/collect_est_masks.py --mode oof     (then --mode val)
"""
import argparse
import os
import re
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from baselines.common.data import build_datasets, unpack_batch  # noqa: E402
from models.near_metal_refiner import PX_MM, distance_mm, estimate_metal_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["oof", "val"], required=True)
    ap.add_argument("--ma_dir", default=r"data_npy\input\MA_image")
    ap.add_argument("--gt_dir", default=r"data_npy\GT")
    ap.add_argument("--li_dir", default=r"data_npy\input\LI")
    ap.add_argument("--mask_dir", default=r"data_npy\input\metal_mask")
    ap.add_argument("--split_file", default=os.path.join(REPO, "splits", "grouped_split_v1.csv"))
    ap.add_argument("--out_root", default=r"data_npy\refiner_crops")
    ap.add_argument("--max_slices", type=int, default=0, help="for testing")
    ap.add_argument("--shard", default="0/1", help="k/n: process every n-th slice starting at k (parallel runs)")
    a = ap.parse_args()
    train_ds, val_ds = build_datasets(a.ma_dir, a.gt_dir, li_dir=a.li_dir, mask_dir=a.mask_dir,
                                      split_file=a.split_file)
    ds = val_ds if a.mode == "val" else train_ds
    rx = re.compile(r"_(body|head)_metalart_img(\d+)_", re.I)
    keys = [(m.group(1).lower(), int(m.group(2))) for m in (rx.search(os.path.basename(p[0])) for p in ds.pairs)]
    src, out = os.path.join(a.out_root, a.mode), os.path.join(a.out_root, a.mode + "_est")
    os.makedirs(out, exist_ok=True)
    n = len(keys) if not a.max_slices else min(a.max_slices, len(keys))
    sel = np.arange(len(keys)) if n == len(keys) else np.linspace(0, len(keys) - 1, n).astype(int)
    k, nsh = (int(v) for v in a.shard.split("/"))
    sel = sel[k::nsh]
    st = dict(saved=0, no_region=0, empty_est=0, mask_mismatch=0, dice=[], area_true=0, area_est=0, est_outside=0,
              no_gate_in_box=0)
    t0 = time.time()
    for c, i in enumerate(sel):
        region, idx = keys[i]
        f = os.path.join(src, f"{region}_{idx}.npz")
        if not os.path.exists(f):                       # slice without metal: no region was collected
            st["no_region"] += 1
            continue
        z = np.load(f)
        y0, y1, x0, x1 = (int(v) for v in z["box"])
        it = unpack_batch(ds[int(i)], has_mask=True, has_li=True)
        m_true = it["mask"][0].numpy() > 0.5
        if not np.array_equal(m_true[y0:y1, x0:x1], z["metal"] > 0):
            st["mask_mismatch"] += 1                    # the region file must belong to this slice
        m_est = estimate_metal_mask(it["ma"][0].numpy())
        d = distance_mm(m_est, PX_MM[region])
        st["empty_est"] += int(not m_est.any())
        st["dice"].append(2 * (m_true & m_est).sum() / max(m_true.sum() + m_est.sum(), 1))
        st["area_true"] += int(m_true.sum())
        st["area_est"] += int(m_est.sum())
        st["est_outside"] += int(m_est.sum() - m_est[y0:y1, x0:x1].sum())
        st["no_gate_in_box"] += int(not (d[y0:y1, x0:x1] <= 20.0).any())
        np.savez(os.path.join(out, f"{region}_{idx}.npz"),
                 metal=np.ascontiguousarray(m_est[y0:y1, x0:x1]).astype(np.uint8),
                 dist=np.ascontiguousarray(np.minimum(d, 1000.0)[y0:y1, x0:x1]).astype(np.float16),
                 box=np.array([y0, y1, x0, x1]))
        st["saved"] += 1
        if c % 1000 == 0:
            print(f"  {c + 1}/{len(sel)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"mode {a.mode}: saved {st['saved']} -> {out} | slices without region {st['no_region']} | "
          f"region/slice mask mismatches {st['mask_mismatch']} (must be 0)")
    print(f"  estimated vs true mask: mean Dice {np.mean(st['dice']):.3f}, area ratio "
          f"{st['area_est'] / max(st['area_true'], 1):.2f}; estimated mask empty in {st['empty_est']} slices; "
          f"{100 * st['est_outside'] / max(st['area_est'], 1):.2f}% of estimated-mask pixels outside the region box; "
          f"{st['no_gate_in_box']} regions without any gated pixel ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
