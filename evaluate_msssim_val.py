"""SSIM vs MS-SSIM for the Swin models on the VALIDATION split (the test set is never read).

Why: CFM-MAR reports SSIM 0.92 but MS-SSIM 0.99 on AAPM head slices. MS-SSIM (Wang, Simoncelli & Bovik 2003)
computes SSIM's contrast-structure term at 5 scales (halving the image each time) and luminance only at the
coarsest scale, combined with weights (0.0448, 0.2856, 0.3001, 0.2363, 0.1333). Down-sampling averages out
pixel noise, and the finest scale (where noise lives) gets only 4.5% of the weight, so MS-SSIM is much higher
and much less sensitive to noise in the target than SSIM.

Definitions (all on the trainer's normalized [0,1] images, window [-1024, 3072] HU, data range 1,
Gaussian 11x11 window sigma 1.5, zero padding, dilated metal (2 px) filled with 100 HU in both images and
excluded from every average, exactly as in baselines/common/eval_utils.evaluate_predictions):
  ssim_image     trainer validation SSIM (checked against evaluate_predictions on the first batch)
  msssim_image   MS-SSIM; at each scale the map is averaged over the down-sampled valid region
  ssim_patient / msssim_patient   same, averaged over the patient only (body mask of the GT, metal excluded),
                 i.e. the evaluation region of the CFM-MAR table ("patient interior, metal excluded")
  ssim_air       SSIM map averaged outside the patient
  cs_s1..cs_s4, ssim_s5   per-scale terms over the whole image (to see at which scale the loss sits)
Masks are down-sampled by 2x2 average pooling and thresholded at 0.5. MS-SSIM uses relu on each term
(as pytorch_msssim) and the trainer's zero-padded convolution (pytorch_msssim uses 'valid'), so values can
differ slightly from other implementations.

Usage (repo root, cuda_test env, D: drive mounted):
  python evaluate_msssim_val.py --ma_dir data_npy\\input\\MA_image --gt_dir data_npy\\GT \
      --li_dir data_npy\\input\\LI --mask_dir data_npy\\input\\metal_mask
  python evaluate_msssim_val.py --self_test      (synthetic checks, no data needed)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "colab"))

from baselines.common.data import HU_MAX, HU_MIN, build_datasets, unpack_batch  # noqa: E402
from baselines.common.eval_utils import evaluate_predictions  # noqa: E402
from data_audit import body_mask  # noqa: E402  (same patient mask as the data audit)
from metrics import create_window  # noqa: E402

MS_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
FILL = (100.0 - HU_MIN) / (HU_MAX - HU_MIN)
DL = r"checkpoints"
SWIN_CFG = os.path.join(REPO, "models", "swin_unet_v2", "config.yaml")
WIDE_CFG = os.path.join(REPO, "models", "swin_unet_dual", "config_wide.yaml")
MODELS = {  # key: (label, trainer model name, cfg, checkpoint, model_kwargs)
    "swin_v2_ma_li": ("Swin (MA+LI)", "swinunet_v2", SWIN_CFG, rf"{DL}\MODELS_seed1\best_beta_swin_v2_mali.pt", None),
    "swin_dual_add": ("Dual add", "swin_dual_add", SWIN_CFG, rf"{DL}\MODELS_dual_swin\best_alpha_swin_dual_add.pt", None),
    "swin_dual_gate": ("Dual gate", "swin_dual_gate", SWIN_CFG, rf"{DL}\MODELS_dual_swin\best_beta_swin_dual_gate.pt", None),
    "swin_dual_xattn_all": ("Dual xattn (all)", "swin_dual_xattn", SWIN_CFG,
                            rf"{DL}\MODELS_dual_swin\best_gamma_swin_dual_xattn_all.pt", {"fuse_stages": [1, 2, 3, 4]}),
    "swin_wide": ("Wide (control)", "swin_wide", WIDE_CFG, rf"{DL}\MODELS_dual_swin\best_delta_swin_wide.pt", None),
}
REF = "swin_v2_ma_li"
REGIONS = ("image", "patient", "air")


# ----------------------------------------------------------------------------- metric
def _maps(x, y, win):
    p = win.shape[-1] // 2
    mu1, mu2 = F.conv2d(x, win, padding=p), F.conv2d(y, win, padding=p)
    s11 = F.conv2d(x * x, win, padding=p) - mu1 ** 2
    s22 = F.conv2d(y * y, win, padding=p) - mu2 ** 2
    s12 = F.conv2d(x * y, win, padding=p) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    cs = (2 * s12 + c2) / (s11 + s22 + c2)
    lum = (2 * mu1 * mu2 + c1) / (mu1 ** 2 + mu2 ** 2 + c1)
    return lum * cs, cs


def _mean(m, w):
    return (m * w).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3)).clamp_min(1.0)


def ssim_msssim(pred, gt, metal, body):
    """pred, gt: (B,1,H,W) normalized; metal, body: (B,1,H,W) bool. Returns dict of (B,) tensors."""
    dev = pred.device
    win = create_window(11, 1).to(dev)
    dil = torch.from_numpy(np.stack([ndi.binary_dilation(m[0], structure=ndi.generate_binary_structure(2, 1),
                                                         iterations=2) for m in metal.cpu().numpy()])[:, None]).to(dev)
    x = torch.where(dil, torch.full_like(pred, FILL), pred.clamp(0, 1))
    y = torch.where(dil, torch.full_like(gt, FILL), gt.clamp(0, 1))
    valid = (~dil).float()
    masks = {"image": valid, "patient": valid * body.float(), "air": valid * (~body).float()}
    out, terms = {}, {r: [] for r in ("image", "patient")}
    for s in range(5):
        smap, csmap = _maps(x, y, win)
        if s == 0:
            for r in REGIONS:
                out[f"ssim_{r}"] = _mean(smap, masks[r])
        for r in terms:
            terms[r].append(_mean(smap if s == 4 else csmap, masks[r]))
        if s < 4:
            x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
            masks = {r: (F.avg_pool2d(m, 2) > 0.5).float() for r, m in masks.items()}
    for r, t in terms.items():
        out[f"msssim_{r}"] = torch.stack([torch.relu(v) ** w for v, w in zip(t, MS_WEIGHTS)]).prod(dim=0)
    for s in range(4):
        out[f"cs_s{s + 1}"] = terms["image"][s]
    out["ssim_s5"] = terms["image"][4]
    return out


# ----------------------------------------------------------------------------- self-test (synthetic)
def self_test():
    rng = np.random.default_rng(0)
    H = 512
    yy, xx = np.mgrid[:H, :H]
    hu = np.full((H, H), -1000.0)
    hu[((xx - 256) / 200) ** 2 + ((yy - 256) / 150) ** 2 <= 1] = 40.0
    hu[((xx - 200) / 40) ** 2 + ((yy - 230) / 30) ** 2 <= 1] = 300.0
    metal_np = ((xx - 300) ** 2 + (yy - 280) ** 2) <= 36
    hu[metal_np] = 3000.0
    norm = lambda a: torch.from_numpy(((np.clip(a, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)).astype(np.float32))[None, None]
    gt = norm(hu + rng.normal(0, 23, hu.shape))
    clean = norm(ndi.gaussian_filter(hu, 1.0))
    metal = torch.from_numpy(metal_np)[None, None]
    body = torch.from_numpy(body_mask(hu.astype(np.float32)))[None, None]
    ok = True

    r = ssim_msssim(gt, gt, metal, body)
    for k in ("ssim_image", "msssim_image", "msssim_patient"):
        good = abs(float(r[k]) - 1.0) < 1e-5
        ok &= good
        print(f"  identical images: {k} = {float(r[k]):.6f}  {'PASS' if good else 'FAIL'}")
    r = ssim_msssim(clean, gt, metal, body)
    ref = evaluate_predictions(clean, gt, metal.float(), HU_MIN, HU_MAX)["ssim"][0]
    good = abs(float(r["ssim_image"]) - ref) < 1e-5
    ok &= good
    print(f"  scale-1 SSIM vs trainer evaluate_predictions: {float(r['ssim_image']):.6f} vs {ref:.6f}  "
          f"{'PASS' if good else 'FAIL'}")
    print(f"  clean prediction vs target with 23 HU noise: SSIM {float(r['ssim_image']):.4f}, "
          f"MS-SSIM {float(r['msssim_image']):.4f}; patient-only SSIM {float(r['ssim_patient']):.4f}, "
          f"MS-SSIM {float(r['msssim_patient']):.4f}")
    print("  per-scale terms: " + ", ".join(f"cs_s{s + 1}={float(r[f'cs_s{s + 1}']):.4f}" for s in range(4))
          + f", ssim_s5={float(r['ssim_s5']):.4f}")
    good = float(r["msssim_image"]) > float(r["ssim_image"])
    ok &= good
    print(f"  MS-SSIM less sensitive to target noise than SSIM: {'PASS' if good else 'FAIL'}")
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return ok


# ----------------------------------------------------------------------------- main
def summarize(vals, regions):
    out = {}
    for reg in ("all", "body", "head"):
        sel = np.ones(len(regions), bool) if reg == "all" else regions == reg
        out[reg] = {k: {"mean": float(np.mean(v[sel])), "sd": float(np.std(v[sel]))} for k, v in vals.items()}
        out[reg]["n"] = int(sel.sum())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ma_dir")
    ap.add_argument("--gt_dir")
    ap.add_argument("--li_dir")
    ap.add_argument("--mask_dir")
    ap.add_argument("--out_dir", default=os.path.join(REPO, "evaluation_results_msssim_val"))
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max_slices", type=int, default=0, help="first N validation slices (0 = all 1400)")
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(0 if self_test() else 1)

    from models.swin_unet_dual.load import load_swin
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        # xattn's bf16 attention: cuDNN's SDPA backend may have no plan for the shape on some GPUs;
        # PyTorch then uses its flash / memory-efficient kernels (same attention).
        torch.backends.cuda.enable_cudnn_sdp(False)
    os.makedirs(args.out_dir, exist_ok=True)
    _, val_ds = build_datasets(args.ma_dir, args.gt_dir, li_dir=args.li_dir, mask_dir=args.mask_dir)
    n = len(val_ds) if not args.max_slices else min(args.max_slices, len(val_ds))
    regions = np.array(["head" if "_head_" in p[0].lower() else "body" for p in val_ds.pairs[:n]])
    print(f"validation slices: {n} | body {int((regions == 'body').sum())} | head {int((regions == 'head').sum())} | {dev}")

    methods = {"ma": ("Uncorrected (MA)", None), "li": ("LI", None)}
    methods.update({k: (v[0], v) for k, v in MODELS.items()})
    per_slice = {k: {} for k in methods}
    t0 = time.time()
    checked = False
    for key, (label, spec) in methods.items():
        model = None
        if spec is not None:
            _, name, cfg, ckpt, kw = spec
            model, info = load_swin(name, cfg, ckpt, model_kwargs=kw, attn_bf16=True, device=dev)
            print(f"[{key}] {label}: epoch {info['epoch']}, {info['n_params'] / 1e6:.1f}M params")
        acc = {}
        with torch.no_grad():
            for s in range(0, n, args.batch):
                items = [unpack_batch(val_ds[i], has_mask=True, has_li=True) for i in range(s, min(s + args.batch, n))]
                ma = torch.stack([it["ma"] for it in items]).to(dev)
                gt = torch.stack([it["gt"] for it in items]).to(dev)
                li = torch.stack([it["li"] for it in items]).to(dev)
                metal = torch.stack([it["mask"] for it in items]).to(dev) > 0.5
                gt_hu = gt[:, 0].cpu().numpy() * (HU_MAX - HU_MIN) + HU_MIN
                body = torch.from_numpy(np.stack([body_mask(g) for g in gt_hu])[:, None]).to(dev)
                if model is None:
                    pred = ma if key == "ma" else li
                else:
                    pred = model(torch.cat([ma, li], dim=1)).float()
                r = ssim_msssim(pred, gt, metal, body)
                if not checked:
                    ref = evaluate_predictions(pred, gt, metal.float(), HU_MIN, HU_MAX)["ssim"]
                    diff = float(np.max(np.abs(np.array(ref) - r["ssim_image"].cpu().numpy())))
                    if diff > 1e-4:
                        raise RuntimeError(f"scale-1 SSIM differs from evaluate_predictions by {diff}")
                    print(f"  check: scale-1 SSIM matches the trainer's evaluate_predictions (max diff {diff:.1e})")
                    checked = True
                for k, v in r.items():
                    acc.setdefault(k, []).append(v.float().cpu().numpy())
        per_slice[key] = {k: np.concatenate(v) for k, v in acc.items()}
        print(f"  done ({time.time() - t0:.0f} s)")
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # ---- summaries
    summary = {"split": "validation (baselines/common/data.py), test set not used", "n": n,
               "methods": {k: {"label": methods[k][0], **summarize(per_slice[k], regions)} for k in methods}}
    paired = {}
    for k in MODELS:
        if k == REF:
            continue
        paired[k] = {}
        for reg in ("all", "body", "head"):
            sel = np.ones(n, bool) if reg == "all" else regions == reg
            paired[k][reg] = {}
            for m in ("ssim_image", "msssim_image", "ssim_patient", "msssim_patient"):
                d = per_slice[k][m][sel] - per_slice[REF][m][sel]
                paired[k][reg][m] = {"mean_diff": float(d.mean()), "sd_diff": float(d.std()),
                                     "effect_size": float(d.mean() / d.std()) if d.std() > 0 else None,
                                     "frac_better": float(np.mean(d > 0))}
    summary["paired_vs_ref"] = {"ref": REF, "models": paired}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    import pandas as pd
    rows = []
    for k, v in per_slice.items():
        df = pd.DataFrame(v)
        df.insert(0, "region", regions)
        df.insert(0, "method", k)
        rows.append(df)
    pd.concat(rows).to_csv(os.path.join(args.out_dir, "per_slice.csv"), index=False)

    # ---- report
    cols = ("ssim_image", "msssim_image", "ssim_patient", "msssim_patient", "ssim_air")
    for reg in ("body", "head", "all"):
        print(f"\n=== {reg} (n={summary['methods']['ma'][reg]['n']}), mean +- SD ===")
        print(f"{'method':<20}" + "".join(f"{c:>19}" for c in cols))
        for k in methods:
            d = summary["methods"][k][reg]
            print(f"{methods[k][0]:<20}" + "".join(f"{d[c]['mean']:>11.4f} +-{d[c]['sd']:.3f}" for c in cols))
    print("\n=== per-scale terms over the whole image (Swin MA+LI) ===")
    for reg in ("body", "head"):
        d = summary["methods"][REF][reg]
        print(f"  {reg}: " + ", ".join(f"cs_s{s + 1} {d[f'cs_s{s + 1}']['mean']:.4f}" for s in range(4))
              + f", ssim_s5 {d['ssim_s5']['mean']:.4f}")
    print(f"\n=== paired vs {MODELS[REF][0]} (all slices): mean diff / effect size (mean/SD) / share of slices better ===")
    for k, regs in paired.items():
        print(f"  {MODELS[k][0]:<18}" + " | ".join(
            f"{m}: {v['mean_diff']:+.5f} / {v['effect_size']:+.2f} / {100 * v['frac_better']:.0f}%"
            for m, v in regs["all"].items()))
    print(f"\nsaved -> {args.out_dir}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
