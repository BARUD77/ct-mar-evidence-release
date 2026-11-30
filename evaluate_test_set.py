"""Test-set evaluation of every model, under the protocol fixed in evaluation_results_test/PROTOCOL.md.

Phase 1 (--phase predict): every single model is run once on the 1,000 test slices. Its normalized float32
prediction is cached in CACHE_DIR/<key>.npy (memmap 1000 x 512 x 512). Cached models are skipped.
Phase 2 (--phase score): every method is scored per slice, with the same code as the validation analysis:
  * pixel classes and distance bands: evaluate_capacity_decomposition.slice_masks / slice_stats
  * whole-image SSIM / RMSE / PSNR: baselines/common/eval_utils.evaluate_predictions
  * AAPM metrics, ADAPTED (not official): aapm_metrics.compute_aapm_from_norm
  A method is a single model, an equal-weight average of cached models (ensembles), or a refiner (or the mean of
  several refiners, R9) applied on top of a cached global model. Methods already in the output CSVs are skipped,
  so pending checkpoints can be added later with the same code.

Data: CTMetalArtifactDataset(split="test", **DATASET_KWARGS) (baselines/common/data.py window and options).
Outputs (evaluation_results_test/): per_slice_parts.csv, per_slice_whole.csv, methods.json.

usage:  python evaluate_test_set.py --phase predict      [--max_slices 6 --out_dir <tmp> --cache_dir <tmp>]
        python evaluate_test_set.py --phase score
"""
import argparse
import gc
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml  # noqa: F401  (used by the builders exec'd from eval_aapm29.ipynb)

REPO = Path(__file__).resolve().parent
for _p in (REPO, REPO / "colab"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from aapm_dataset import CTMetalArtifactDataset  # noqa: E402
from baselines.common.data import DATASET_KWARGS, HU_MAX, HU_MIN, unpack_batch  # noqa: E402
from baselines.common.eval_utils import evaluate_predictions  # noqa: E402
from aapm_metrics import AAPM_KEYS, compute_aapm_from_norm  # noqa: E402
from models.swin_unet_dual.load import load_swin  # noqa: E402
from models.near_metal_refiner import PX_MM, distance_mm, load_refiner  # noqa: E402
import evaluate_capacity_decomposition as cd  # noqa: E402

TEST = r"data_npy/test"
SPAN = HU_MAX - HU_MIN
DL = Path(r"checkpoints")
CK = DL / "Models_artifact weighted"
V2_CFG = REPO / "models" / "swin_unet_v2" / "config.yaml"
WIDE_CFG = REPO / "models" / "swin_unet_dual" / "config_wide.yaml"
SPADE_CFG = REPO / "models" / "swin_unet_v2_SPADE_multiscale_soft_art_map" / "config.yaml"
REF_DIR = REPO / "refiner_runs"

# ---------------------------------------------------------------- single models (phase 1)
# kind "swin": models/swin_unet_dual/load.load_swin with [MA, LI] input (grouped-split runs, dual encoders, wide)
# kind "zoo":  builders and forward passes of eval_aapm29.ipynb (old-split baselines), executed from that notebook
SINGLE = {}
for s in (1, 2, 3, 4, 5):
    SINGLE[f"base_s{s}"] = dict(kind="swin", model="swinunet_v2", cfg=V2_CFG, ckpt=CK / f"best_loss_base_e96_s{s}.pt",
                                split="grouped")
for s in (1, 2, 3):
    SINGLE[f"aw4_s{s}"] = dict(kind="swin", model="swinunet_v2", cfg=V2_CFG, ckpt=CK / f"best_loss_aw4_e96_s{s}.pt",
                               split="grouped")
    SINGLE[f"e126_s{s}"] = dict(kind="swin", model="swin_wide", cfg=WIDE_CFG, ckpt=CK / f"best_size_e126_s{s}.pt",
                                split="grouped")
    SINGLE[f"e48_s{s}"] = dict(kind="swin", model="swinunet_v2", cfg=REPO / "models" / "swin_unet_v2" / "config_e48.yaml",
                               ckpt=CK / f"best_size_e48_s{s}.pt", split="grouped")
SINGLE["aw4lp1_s1"] = dict(kind="swin", model="swinunet_v2", cfg=V2_CFG, ckpt=CK / "best_loss_aw4lp1_e96_s1.pt",
                           split="grouped")
for s in (1, 2):
    SINGLE[f"e72_s{s}"] = dict(kind="swin", model="swinunet_v2", cfg=REPO / "models" / "swin_unet_v2" / "config_e72.yaml",
                               ckpt=CK / f"best_size_e72_s{s}.pt", split="grouped")
# dictionary baselines retrained on grouped split v1 (Nov 21; same trainers and recipe as the old-split runs)
SINGLE["gs_acdnet"] = dict(kind="zoo", zoo="acdnet", ckpt=CK / "best_gs_acdnet.pt", split="grouped")
SINGLE["gs_acdnet_s43"] = dict(kind="zoo", zoo="acdnet", ckpt=CK / "best_gs_acdnet_s43.pt", split="grouped")
SINGLE["gs_oscnetplus"] = dict(kind="zoo", zoo="oscnetplus", ckpt=CK / "best_gs_oscnetplus.pt", split="grouped")
SINGLE["gs_oscnetplus_s43"] = dict(kind="zoo", zoo="oscnetplus", ckpt=CK / "best_gs_oscnetplus_s43.pt",
                                  split="grouped")
S1, DS = DL / "MODELS_seed1", DL / "MODELS_dual_swin"
SINGLE.update({
    "old_swin_ma":         dict(kind="zoo", zoo="swin_v2_ma", cfg=V2_CFG, ckpt=S1 / "best_alpha_swin_v2_ma.pt"),
    "old_swin_ma_li":      dict(kind="zoo", zoo="swin_v2_ma_li", cfg=V2_CFG, ckpt=S1 / "best_beta_swin_v2_mali.pt"),
    "old_spade_mask":      dict(kind="zoo", zoo="swin_spade_mask", cfg=SPADE_CFG,
                                ckpt=S1 / "best_alpha_swin_spade_hard_mask.pt"),
    "old_spade_soft":      dict(kind="zoo", zoo="swin_spade_soft", cfg=SPADE_CFG, ckpt=S1 / "best_delta_swin_spade_soft.pt"),
    "old_unet_ma":         dict(kind="zoo", zoo="unet_ma", ckpt=S1 / "best_beta_unet_ma.pt"),
    "old_unet_ma_li":      dict(kind="zoo", zoo="unet_ma_li", ckpt=S1 / "best_delta_unet_mali.pt"),
    "old_acdnet":          dict(kind="zoo", zoo="acdnet", ckpt=DL / "baseline_methods" / "best_alpha_acdnet.pt"),
    "old_oscnetplus":      dict(kind="zoo", zoo="oscnetplus", ckpt=DL / "baseline_methods" / "best_beta_oscnetplus.pt"),
    "old_adn":             dict(kind="zoo", zoo="adn", ckpt=DL / "baseline_methods" / "best_alpha_adn.pt"),
    "old_dual_add":        dict(kind="swin", model="swin_dual_add", cfg=V2_CFG, ckpt=DS / "best_alpha_swin_dual_add.pt"),
    "old_dual_gate":       dict(kind="swin", model="swin_dual_gate", cfg=V2_CFG, ckpt=DS / "best_beta_swin_dual_gate.pt"),
    "old_dual_xattn_all":  dict(kind="swin", model="swin_dual_xattn", cfg=V2_CFG,
                                ckpt=DS / "best_gamma_swin_dual_xattn_all.pt", model_kwargs={"fuse_stages": [1, 2, 3, 4]}),
    "old_swin_wide":       dict(kind="swin", model="swin_wide", cfg=WIDE_CFG, ckpt=DS / "best_delta_swin_wide.pt"),
})
for k, v in SINGLE.items():
    v.setdefault("split", "old")

# ---------------------------------------------------------------- scored methods (phase 2)
# members: cached single models averaged (1 = the model itself); refiner: file or list (corrections averaged)
# aapm: compute the adapted AAPM metrics (skipped for the many ensemble subsets to save time)
METHODS = {"ma": dict(ref="ma", aapm=True), "li": dict(ref="li", aapm=True)}
METHODS.update({k: dict(members=[k], aapm=True) for k in SINGLE})
BASES = [f"base_s{s}" for s in (1, 2, 3, 4, 5)]
for n in (2, 3, 4, 5):                                   # E4: every subset of base s1-s5
    for sub in itertools.combinations(BASES, n):
        key = "ens_" + "".join(b[-1] for b in sub)      # e.g. ens_12 = mean(base_s1, base_s2)
        METHODS[key] = dict(members=list(sub), aapm=(n == 5 or sub == ("base_s1", "base_s2")))
METHODS["ens_e48x3"] = dict(members=["e48_s1", "e48_s2", "e48_s3"], aapm=True)
METHODS["ens_e126x2"] = dict(members=["e126_s1", "e126_s2"], aapm=True)
OOF = ["refiner_oof_s1.pt", "refiner_oof_s2.pt", "refiner_oof_s3.pt"]
METHODS.update({
    "ref_oof_s1@base_s1": dict(members=["base_s1"], refiner=OOF[0], aapm=True),
    "ref_oof_s2@base_s1": dict(members=["base_s1"], refiner=OOF[1], aapm=True),
    "ref_oof_s3@base_s1": dict(members=["base_s1"], refiner=OOF[2], aapm=True),
    "ref_insample_s1@base_s1": dict(members=["base_s1"], refiner="refiner_insample_s1.pt", aapm=True),
    "ref_oofavg@base_s1": dict(members=["base_s1"], refiner=OOF, aapm=True),      # R9
    "ref_oof_s1@base_s2": dict(members=["base_s2"], refiner=OOF[0], aapm=True),
})


def ref_files(m):
    f = m.get("refiner")
    return [] if not f else ([f] if isinstance(f, str) else list(f))


# ---------------------------------------------------------------- helpers
def load_zoo():
    """Builders + forward passes from eval_aapm29.ipynb (the code used for every earlier 29-case score)."""
    nb = json.load(open(REPO / "eval_aapm29.ipynb", encoding="utf-8"))
    src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "MODEL_REGISTRY = {" in
               "".join(c["source"]))
    ns = {"torch": torch, "yaml": yaml, "np": np}
    exec(src, ns)
    return ns["MODEL_REGISTRY"]


def build_single(key, device, zoo):
    s = SINGLE[key]
    if s["kind"] == "swin":
        m, _ = load_swin(s["model"], str(s["cfg"]), str(s["ckpt"]), s.get("model_kwargs"), attn_bf16=True,
                         device=device)
        return m, (lambda mm, ma, li, k: mm(torch.cat([ma, li], 1)))
    build, fwd = zoo[s["zoo"]]
    m = build({"ckpt": s["ckpt"], "cfg": s.get("cfg")}).to(device).eval()
    return m, fwd


def test_dataset():
    return CTMetalArtifactDataset(ma_dir=os.path.join(TEST, "Baseline"), gt_dir=os.path.join(TEST, "Target"),
                                  li_dir=os.path.join(TEST, "LI"), mask_dir=os.path.join(TEST, "Mask"),
                                  split="test", **DATASET_KWARGS)


def slice_index(ds, max_slices):
    import re
    n = len(ds)
    sel = np.arange(n) if not max_slices else np.unique(np.linspace(0, n - 1, max_slices).astype(int))
    names = [os.path.basename(ds.pairs[i][0]) for i in sel]
    regions = np.array(["head" if "_head_" in s.lower() else "body" for s in names])
    ids = np.array([int(re.search(r"img(\d+)", s).group(1)) for s in names])
    return sel, regions, ids


# ---------------------------------------------------------------- phase 1
def predict(args, device):
    ds = test_dataset()
    sel, regions, ids = slice_index(ds, args.max_slices)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    meta = {"n": int(len(sel)), "slices": sel.tolist(), "regions": regions.tolist(), "ids": ids.tolist()}
    mp = cache / "index.json"
    if mp.exists():
        assert json.load(open(mp)) == meta, f"{mp} was written for a different slice selection"
    else:
        json.dump(meta, open(mp, "w"))
    zoo = None
    for key, s in SINGLE.items():
        out = cache / f"{key}.npy"
        if out.exists():
            continue
        if not Path(s["ckpt"]).exists():
            print(f"skip {key}: no checkpoint {s['ckpt']}")
            continue
        if s["kind"] == "zoo" and zoo is None:
            zoo = load_zoo()
        t0 = time.time()
        model, fwd = build_single(key, device, zoo)
        tmp = cache / f"{key}.partial.npy"
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(sel), 512, 512))
        with torch.no_grad():
            for b in range(0, len(sel), args.batch):
                jj = range(b, min(b + args.batch, len(sel)))
                items = [unpack_batch(ds[int(sel[j])], has_mask=True, has_li=True) for j in jj]
                ma, li, k = (torch.stack([it[n] for it in items]).to(device) for n in ("ma", "li", "mask"))
                p = fwd(model, ma, li, k).float()
                assert torch.isfinite(p).all(), key
                arr[b:b + len(items)] = p[:, 0].cpu().numpy()
        arr.flush()
        del arr, model
        os.replace(tmp, out)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  {key:<22} cached ({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------- phase 2
def score(args, device):
    ds = test_dataset()
    sel, regions, ids = slice_index(ds, args.max_slices)
    cache = Path(args.cache_dir)
    meta = json.load(open(cache / "index.json"))
    assert meta["slices"] == sel.tolist(), "cache was written for a different slice selection"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parts_csv, whole_csv = out / "per_slice_parts.csv", out / "per_slice_whole.csv"
    done = set()
    if parts_csv.exists() and whole_csv.exists():
        done = set(pd.read_csv(whole_csv, usecols=["method"]).method.unique())
    avail = {k for k in SINGLE if (cache / f"{k}.npy").exists()}
    todo = {}
    for k, m in METHODS.items():
        if k in done:
            continue
        if "ref" in m or (set(m["members"]) <= avail and all((REF_DIR / f).exists() for f in ref_files(m))):
            todo[k] = m
    print(f"scoring {len(todo)} methods on {len(sel)} slices ({len(done)} already done)", flush=True)
    if not todo:
        return
    mm = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in sorted({x for m in todo.values()
                                                                         for x in m.get("members", [])})}
    refs = {f: load_refiner(REF_DIR / f, device)[0] for f in {f for m in todo.values() for f in ref_files(m)}}
    rows, whole = [], []
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(sel), args.batch):
            jj = list(range(b, min(b + args.batch, len(sel))))
            items = [unpack_batch(ds[int(sel[j])], has_mask=True, has_li=True) for j in jj]
            ma, gt, li = (torch.stack([it[n] for it in items]).to(device) for n in ("ma", "gt", "li"))
            metal = torch.stack([it["mask"] for it in items]).to(device) > 0.5
            metal_np = metal[:, 0].cpu().numpy()
            gt_hu, ma_hu = gt[:, 0].cpu().numpy() * SPAN + HU_MIN, ma[:, 0].cpu().numpy() * SPAN + HU_MIN
            sm = [cd.slice_masks(gt_hu[i], ma_hu[i], metal_np[i], regions[j]) for i, j in enumerate(jj)]
            dist = None
            for key, m in todo.items():
                if "ref" in m:
                    p = ma if m["ref"] == "ma" else li
                else:
                    p = torch.from_numpy(np.stack([mm[x][jj[0]:jj[-1] + 1] for x in m["members"]]).mean(0)[:, None]
                                         ).to(device)
                    if ref_files(m):
                        if dist is None:
                            dist = torch.from_numpy(np.stack([distance_mm(metal_np[i], PX_MM[regions[j]])
                                                              for i, j in enumerate(jj)])[:, None]).to(device)
                        p = torch.stack([refs[f](ma, li, p, dist, metal.float()) for f in ref_files(m)]).mean(0)
                smap, _ = cd.ssim_map_np(p, gt, metal)
                ev = evaluate_predictions(p, gt, metal.float(), HU_MIN, HU_MAX)
                p_hu = p[:, 0].clamp(0, 1).cpu().numpy() * SPAN + HU_MIN
                for i, j in enumerate(jj):
                    masks, far_flat, n_valid, _ = sm[i]
                    st = cd.slice_stats(p_hu[i], gt_hu[i], smap[i], masks, far_flat, n_valid)
                    w = dict(method=key, region=regions[j], id=int(ids[j]), slice=j, ssim=float(ev["ssim"][i]),
                             rmse=float(ev["rmse"][i]), psnr=float(ev["psnr"][i]))
                    if m.get("aapm"):
                        a = compute_aapm_from_norm(p[i, 0], gt[i, 0], metal[i, 0].float(), HU_MIN, HU_MAX)
                        w.update({f"aapm_{x}": a[x] for x in AAPM_KEYS})
                    whole.append(w)
                    rows += [dict(method=key, region=regions[j], id=int(ids[j]), slice=j, part=pn, n_valid=n_valid, **v)
                             for pn, v in st.items() if pn != "_n_valid"]
            if (b // args.batch) % 50 == 0:
                print(f"  {jj[-1] + 1}/{len(sel)} ({time.time() - t0:.0f} s)", flush=True)
    new_p, new_w = pd.DataFrame(rows), pd.DataFrame(whole)
    if done:
        new_p = pd.concat([pd.read_csv(parts_csv), new_p], ignore_index=True)
        new_w = pd.concat([pd.read_csv(whole_csv), new_w], ignore_index=True)
    new_p.to_csv(parts_csv, index=False)
    new_w.to_csv(whole_csv, index=False)
    info = {k: {"split": SINGLE[k]["split"], "ckpt": str(SINGLE[k]["ckpt"])} for k in avail}
    json.dump({"single_models": info, "methods": {k: {kk: (vv if not isinstance(vv, Path) else str(vv))
                                                       for kk, vv in m.items()} for k, m in METHODS.items()}},
              open(out / "methods.json", "w"), indent=2)
    print(f"scored {len(todo)} methods in {time.time() - t0:.0f} s -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("predict", "score"), required=True)
    ap.add_argument("--out_dir", default=str(REPO / "evaluation_results_test"))
    ap.add_argument("--cache_dir", default=r"cache\test_preds")
    ap.add_argument("--max_slices", type=int, default=0, help="0 = all 1,000; e.g. 6 for a smoke test")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":                      # true fp32, as in every evaluation notebook
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # cuDNN's fused attention has no plan for the dual-xattn shapes on this GPU ("No execution plans support
        # the graph"); PyTorch then uses its flash / memory-efficient / math kernels (same attention, same result
        # up to floating-point rounding). Only the cross-attention model calls scaled_dot_product_attention.
        torch.backends.cuda.enable_cudnn_sdp(False)
    (predict if args.phase == "predict" else score)(args, device)


if __name__ == "__main__":
    main()
