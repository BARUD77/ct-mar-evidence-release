"""Test-set overlap check: how close is each TEST slice's anatomy to its most similar TRAINING-POOL slice?

Run once, with the user's permission (2026-11-20), before any model is evaluated on the test set.
Same measure as the data audit and build_grouped_split.py: 64x64 GT thumbnails, window [-400, 600] HU, NCC.
Only ground-truth (metal-free) images are read; no model, no metric.

Reference sets:
  * pool   = all 14,000 training-pool slices (the old per-slice split trained on a random 90% of them)
  * grouped = the training part of grouped_split_v1 (what the new models were trained on)
For comparison, the same numbers for the grouped-split VALIDATION slices are recomputed.

Outputs (evaluation_results_test/):
  test_overlap.csv   one row per test slice: region, id, nn_sim_pool, nn_id_pool, nn_sim_grouped, nn_id_grouped
  test_overlap.json  per-region summaries (median nearest-neighbour similarity, share above the random-pair p99.9,
                     share at twin level >= 0.999)
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "colab"))
from data_audit import load2d, thumbnail  # noqa: E402

TEST_GT = r"data_npy/test\Target"
RX = re.compile(r"^test_(body|head)_nometal_img(\d+)_", re.IGNORECASE)
OUT = os.path.join(REPO, "evaluation_results_test")
TWIN = 0.999


def ncc_rows(T):
    T = T - T.mean(axis=1, keepdims=True)
    return (T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def nearest(Q, R, dev):
    Rt = torch.from_numpy(R).to(dev)
    sims, idx = [], []
    for s in range(0, len(Q), 1024):
        m = torch.from_numpy(Q[s:s + 1024]).to(dev) @ Rt.T
        v, i = m.max(1)
        sims.append(v.cpu().numpy())
        idx.append(i.cpu().numpy())
    return np.concatenate(sims), np.concatenate(idx)


def summary(nn, p999):
    return {"n": int(len(nn)), "median_nn_sim": float(np.median(nn)), "p90_nn_sim": float(np.percentile(nn, 90)),
            "frac_above_null_p99.9": float(np.mean(nn > p999)), "frac_twin_level_0.999": float(np.mean(nn >= TWIN))}


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(os.path.join(HERE, "thumbs.npz"))
    regions, ids, X = z["region"], z["id"].astype(int), z["thumb"]
    split = pd.read_csv(os.path.join(HERE, "grouped_split_v1.csv"))
    sp = {(r, int(i)): s for r, i, s in zip(split.region, split.id, split.split)}
    is_val = np.array([sp[(r, i)] == "val" for r, i in zip(regions, ids)])
    audit = json.load(open(os.path.join(REPO, "evaluation_results_data_audit", "summary.json")))
    p999 = {r: v["p99.9"] for r, v in audit[next(k for k in audit if "leakage" in k)]["null_random_pairs"].items()}

    files = sorted(f for f in os.listdir(TEST_GT) if RX.match(f))
    t0 = time.time()
    tr = np.array([RX.match(f).group(1).lower() for f in files])
    ti = np.array([int(RX.match(f).group(2)) for f in files])
    TQ = ncc_rows(np.stack([thumbnail(load2d(os.path.join(TEST_GT, f)).astype(np.float32)).ravel() for f in files]))
    print(f"{len(files)} test GT thumbnails ({time.time() - t0:.0f} s)")

    rows, rep = [], {"null_random_pair_p99.9": p999, "twin_level": TWIN}
    for r in ("body", "head"):
        q = np.where(tr == r)[0]
        pool = np.where(regions == r)[0]
        grp = np.where((regions == r) & ~is_val)[0]
        val = np.where((regions == r) & is_val)[0]
        s_pool, i_pool = nearest(TQ[q], X[pool], dev)
        s_grp, i_grp = nearest(TQ[q], X[grp], dev)
        s_val, _ = nearest(X[val], X[grp], dev)
        rep[r] = {"test_vs_pool": summary(s_pool, p999[r]), "test_vs_grouped_train": summary(s_grp, p999[r]),
                  "grouped_val_vs_grouped_train (reference)": summary(s_val, p999[r])}
        rows += [dict(region=r, id=int(ti[a]), nn_sim_pool=float(s_pool[k]), nn_id_pool=int(ids[pool][i_pool[k]]),
                      nn_sim_grouped=float(s_grp[k]), nn_id_grouped=int(ids[grp][i_grp[k]])) for k, a in enumerate(q)]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "test_overlap.csv"), index=False)
    with open(os.path.join(OUT, "test_overlap.json"), "w") as f:
        json.dump(rep, f, indent=2)
    for r in ("body", "head"):
        print(f"\n=== {r} ===")
        for k, v in rep[r].items():
            print(f"  {k:<42} n {v['n']:5d} | median NN {v['median_nn_sim']:.3f} | p90 {v['p90_nn_sim']:.3f} | "
                  f"> null p99.9 {v['frac_above_null_p99.9']:.1%} | twin-level {v['frac_twin_level_0.999']:.1%}")


if __name__ == "__main__":
    main()
