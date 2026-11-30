"""What does extra capacity buy? Denoising vs artifact removal, Swin MA+LI (embed 96) vs swin_wide (embed 126).

VALIDATION split only (baselines/common/data.py); the test set is never read.

Question: swin_wide beats the baseline on ~100% of validation slices by a small, uniform margin. Is that gain
artifact removal, or better denoising of a noisy target?

Pixel classes (fixed BEFORE looking at results; all on valid pixels = not the 2-px-dilated metal, as in
baselines/common/eval_utils):
  air        outside the patient (body mask of the GT, same as the data audit)
  clean      patient pixels where the INPUT has no visible artifact:      |G3(MA - GT)| <  15 HU
  mild       patient pixels with a weak input artifact:               15 <= |G3(MA - GT)| <  40 HU
  artifact   patient pixels with a clear input artifact:                   |G3(MA - GT)| >= 40 HU
  (G3 = Gaussian low-pass, sigma 3 px, which suppresses pixel noise so the map shows streaks and shading.)
Also patient pixels by distance to metal: 0-5, 5-10, 10-20, 20-40, >=40 mm (0.781 mm px body, 0.433 mm head).

Error split by frequency (same high-pass as the data audit): e = pred - GT, e_lp = G2(e), e_hp = e - e_lp.
High-pass error contains the GT's own unpredictable noise, which no prediction can remove.

Noise floor: in flat soft tissue >= 150 px from metal (the audit's band), the best possible prediction from
the input still has high-pass error variance = the audit's 'unpred' (GT noise not shared with MA).
For each model: hp error variance vs that floor, and output hp noise vs the GT's shared/unpredictable parts.

Gain attribution (wide - baseline): per slice, Delta SSIM_image = sum over classes of
Delta(sum of SSIM map over class) / n_valid, so the class contributions add up exactly to the change in the
reported whole-image SSIM. Same for MSE. 95% CIs by block bootstrap over runs of 20 consecutive image IDs
(neighbouring slices are correlated).

Pre-specified reading:
  denoising-dominated   >= 2/3 of the patient-region SSIM gain comes from 'clean' pixels
                        AND >= 2/3 of the patient MSE gain is high-pass
  artifact-dominated    >= 2/3 of the patient-region SSIM gain comes from 'mild' + 'artifact' pixels
  otherwise             mixed
Air is reported separately (no artifacts to remove there except streak tails; it is mostly noise).

Usage (repo root, cuda_test env, D: mounted):
  python evaluate_capacity_decomposition.py --self_test
  python evaluate_capacity_decomposition.py --ma_dir data_npy\\input\\MA_image --gt_dir data_npy\\GT \\
      --li_dir data_npy\\input\\LI --mask_dir data_npy\\input\\metal_mask
  python evaluate_capacity_decomposition.py --analyze_only      (re-run the report from saved CSVs)
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "colab"))

from baselines.common.data import HU_MAX, HU_MIN  # noqa: E402
from data_audit import body_mask, flat_soft_tissue, robust_var  # noqa: E402

DL = r"checkpoints"
SWIN_CFG = os.path.join(REPO, "models", "swin_unet_v2", "config.yaml")
WIDE_CFG = os.path.join(REPO, "models", "swin_unet_dual", "config_wide.yaml")
MODELS = {  # key: (label, trainer model name, cfg, checkpoint)
    "base": ("Swin MA+LI (embed 96, 27.7M)", "swinunet_v2", SWIN_CFG, rf"{DL}\MODELS_seed1\best_beta_swin_v2_mali.pt"),
    "wide": ("Swin wide (embed 126, 47.3M)", "swin_wide", WIDE_CFG, rf"{DL}\MODELS_dual_swin\best_delta_swin_wide.pt"),
}
METHODS = ("ma", "li", "base", "wide")
PX_MM = {"body": 400.0 / 512, "head": 221.6 / 512}
ART_SIGMA, CLEAN_HU, ART_HU = 3.0, 15.0, 40.0
HP_SIGMA = 2.0
DIST_BANDS_MM = ((0, 5), (5, 10), (10, 20), (20, 40), (40, 1e9))
DIST_NAMES = ("d0-5", "d5-10", "d10-20", "d20-40", "d>=40")
CLASSES = ("air", "clean", "mild", "artifact")
GRAD_THR = 12.0          # same as the data audit's flat-tissue definition
FAR_PX = 150             # audit band '>=150'
FILL = (100.0 - HU_MIN) / (HU_MAX - HU_MIN)
SPAN = HU_MAX - HU_MIN


# ----------------------------------------------------------------------------- per-slice statistics
def slice_masks(gt_hu, ma_hu, metal, region):
    """Method-independent masks for one slice. Returns dict name -> bool mask, plus far-flat mask."""
    body = body_mask(gt_hu)
    dil = ndi.binary_dilation(metal, structure=ndi.generate_binary_structure(2, 1), iterations=2)
    valid = ~dil
    art = np.abs(ndi.gaussian_filter(ma_hu - gt_hu, ART_SIGMA))
    pat = valid & body
    m = {"air": valid & ~body,
         "clean": pat & (art < CLEAN_HU),
         "mild": pat & (art >= CLEAN_HU) & (art < ART_HU),
         "artifact": pat & (art >= ART_HU)}
    dist_px = ndi.distance_transform_edt(~metal) if metal.any() else np.full(gt_hu.shape, 1e6)
    dist_mm = dist_px * PX_MM[region]
    for name, (lo, hi) in zip(DIST_NAMES, DIST_BANDS_MM):
        m[name] = pat & (dist_mm >= lo) & (dist_mm < hi)
    far_flat = flat_soft_tissue(gt_hu, body, GRAD_THR) & valid & (dist_px >= FAR_PX)
    # sanity: how much of the far patient region does the input-artifact map call clean?
    far_pat = pat & (dist_mm >= 60)
    clean_far = float(m["clean"][far_pat].mean()) if far_pat.sum() > 0 else np.nan
    return m, far_flat, int(valid.sum()), clean_far


def slice_stats(pred_hu, gt_hu, smap, masks, far_flat, n_valid):
    """pred_hu, gt_hu: (H,W) HU in the clipped window; smap: SSIM map (H,W) with metal filled."""
    e = pred_hu - gt_hu
    e_lp = ndi.gaussian_filter(e, HP_SIGMA)
    e_hp = e - e_lp
    p_hp = pred_hu - ndi.gaussian_filter(pred_hu, HP_SIGMA)
    out = {}
    for name, msk in masks.items():
        n = int(msk.sum())
        out[name] = dict(n=n, sse=float((e[msk] ** 2).sum()), sse_lp=float((e_lp[msk] ** 2).sum()),
                         sse_hp=float((e_hp[msk] ** 2).sum()), ssim_sum=float(smap[msk].sum()),
                         bias_sum=float(e[msk].sum()))
    n = int(far_flat.sum())
    out["far_flat"] = dict(n=n,
                           hp_err_var=robust_var(e_hp[far_flat]) if n >= 300 else np.nan,
                           hp_pred_var=robust_var(p_hp[far_flat]) if n >= 300 else np.nan)
    out["_n_valid"] = n_valid
    return out


def ssim_map_np(pred, gt, metal):
    """Scale-1 SSIM map exactly as the trainer (via evaluate_msssim_val._maps). pred/gt (B,1,H,W) normalized."""
    import torch
    from evaluate_msssim_val import _maps
    from metrics import create_window
    win = create_window(11, 1).to(pred.device)
    dil = torch.from_numpy(np.stack([ndi.binary_dilation(m[0], structure=ndi.generate_binary_structure(2, 1),
                                                         iterations=2) for m in metal.cpu().numpy()])[:, None]).to(pred.device)
    x = torch.where(dil, torch.full_like(pred, FILL), pred.clamp(0, 1))
    y = torch.where(dil, torch.full_like(gt, FILL), gt.clamp(0, 1))
    smap, _ = _maps(x, y, win)
    return smap[:, 0].float().cpu().numpy(), (~dil).float()


# ----------------------------------------------------------------------------- self-test (synthetic, no data)
def self_test():
    import torch
    from baselines.common.eval_utils import evaluate_predictions
    rng = np.random.default_rng(0)
    H = 512
    yy, xx = np.mgrid[:H, :H]
    S = np.full((H, H), -1000.0)
    S[((xx - 256) / 200) ** 2 + ((yy - 256) / 150) ** 2 <= 1] = 40.0
    S[((xx - 200) / 40) ** 2 + ((yy - 230) / 30) ** 2 <= 1] = 300.0
    metal = ((xx - 300) ** 2 + (yy - 280) ** 2) <= 36
    S[metal] = 3000.0
    ang = np.arctan2(yy - 280, xx - 300)
    r = np.hypot(yy - 280, xx - 300)
    streak = 300.0 * np.cos(6 * ang) * np.exp(-r / 25.0) * (r > 6)       # low-frequency streaks near metal
    n_gt, n_ma = rng.normal(0, 23, S.shape), rng.normal(0, 40, S.shape)
    gt = S + n_gt
    ma = S + n_ma + streak
    preds = {"artifact_remover": S + 0.5 * n_ma, "denoiser": S + 0.1 * n_ma + streak}
    norm = lambda a: torch.from_numpy(((np.clip(a, HU_MIN, HU_MAX) - HU_MIN) / SPAN).astype(np.float32))[None, None]
    to_hu = lambda t: t[0, 0].numpy() * SPAN + HU_MIN
    gt_t, mt = norm(gt), torch.from_numpy(metal)[None, None]
    masks, far_flat, n_valid, clean_far = slice_masks(to_hu(gt_t), to_hu(norm(ma)), metal, "body")
    ok = True
    st = {}
    for k, p in preds.items():
        pt = norm(p)
        smap, valid = ssim_map_np(pt, gt_t, mt)
        st[k] = slice_stats(to_hu(pt), to_hu(gt_t), smap[0], masks, far_flat, n_valid)
        ref = evaluate_predictions(pt, gt_t, mt.float(), HU_MIN, HU_MAX)["ssim"][0]
        tot = sum(st[k][c]["ssim_sum"] for c in CLASSES) / n_valid
        good = abs(tot - ref) < 1e-4
        ok &= good
        print(f"  {k}: class SSIM sums add up to whole-image SSIM: {tot:.6f} vs evaluate_predictions {ref:.6f}  "
              f"{'PASS' if good else 'FAIL'}")
    a, d = st["artifact_remover"], st["denoiser"]
    checks = {
        "classes cover every valid pixel": sum(masks[c].sum() for c in CLASSES) == n_valid,
        "distance bands cover the patient": sum(masks[b].sum() for b in DIST_NAMES)
        == sum(masks[c].sum() for c in CLASSES[1:]),
        "streak region is labelled artifact": masks["artifact"].sum() > 1000,
        "far patient region is mostly clean (input)": clean_far > 0.9,
        "denoiser wins on clean pixels, in high-pass": d["clean"]["sse_hp"] < a["clean"]["sse_hp"],
        "artifact remover wins on artifact pixels, in low-pass": a["artifact"]["sse_lp"] < d["artifact"]["sse_lp"],
        "denoiser output noise lower in flat tissue": d["far_flat"]["hp_pred_var"] < a["far_flat"]["hp_pred_var"],
    }
    for k, v in checks.items():
        ok &= bool(v)
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"  (clean fraction of far patient pixels: {clean_far:.3f}; artifact px {int(masks['artifact'].sum())})")
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return ok


# ----------------------------------------------------------------------------- run models + collect
def collect(args):
    import torch
    from baselines.common.data import build_datasets, unpack_batch
    from baselines.common.eval_utils import evaluate_predictions
    from models.swin_unet_dual.load import load_swin
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.enable_cudnn_sdp(False)
    _, val_ds = build_datasets(args.ma_dir, args.gt_dir, li_dir=args.li_dir, mask_dir=args.mask_dir)
    n = len(val_ds) if not args.max_slices else min(args.max_slices, len(val_ds))
    names = [os.path.basename(p[0]) for p in val_ds.pairs[:n]]
    regions = ["head" if "_head_" in s.lower() else "body" for s in names]
    ids = [int(re.search(r"img(\d+)", s).group(1)) for s in names]
    print(f"validation slices: {n} | body {regions.count('body')} | head {regions.count('head')} | {dev}", flush=True)
    models = {}
    for k, (label, name, cfg, ckpt) in MODELS.items():
        models[k], info = load_swin(name, cfg, ckpt, attn_bf16=True, device=dev)
        print(f"  {k}: {label}, epoch {info['epoch']}, {info['n_params'] / 1e6:.1f}M params", flush=True)
    rows, sanity = [], []
    t0, checked = time.time(), False
    with torch.no_grad():
        for s in range(0, n, args.batch):
            idx = list(range(s, min(s + args.batch, n)))
            items = [unpack_batch(val_ds[i], has_mask=True, has_li=True) for i in idx]
            ma = torch.stack([it["ma"] for it in items]).to(dev)
            gt = torch.stack([it["gt"] for it in items]).to(dev)
            li = torch.stack([it["li"] for it in items]).to(dev)
            metal = torch.stack([it["mask"] for it in items]).to(dev) > 0.5
            preds = {"ma": ma, "li": li}
            for k, m in models.items():
                preds[k] = m(torch.cat([ma, li], dim=1)).float()
            gt_hu = gt[:, 0].cpu().numpy() * SPAN + HU_MIN
            ma_hu = ma[:, 0].cpu().numpy() * SPAN + HU_MIN
            metal_np = metal[:, 0].cpu().numpy()
            per_slice_masks = [slice_masks(gt_hu[j], ma_hu[j], metal_np[j], regions[i]) for j, i in enumerate(idx)]
            for k, p in preds.items():
                smap, _ = ssim_map_np(p, gt, metal)
                if not checked and k == "base":
                    ref = np.array(evaluate_predictions(p, gt, metal.float(), HU_MIN, HU_MAX)["ssim"])
                    mine = np.array([sum(slice_stats(p[j, 0].clamp(0, 1).cpu().numpy() * SPAN + HU_MIN, gt_hu[j],
                                                     smap[j], *per_slice_masks[j][0:2], per_slice_masks[j][2])[c]["ssim_sum"]
                                         for c in CLASSES) / per_slice_masks[j][2] for j in range(len(idx))])
                    diff = float(np.max(np.abs(ref - mine)))
                    if diff > 1e-4:
                        raise RuntimeError(f"class-summed SSIM differs from evaluate_predictions by {diff}")
                    print(f"  check: class-summed SSIM == trainer's evaluate_predictions (max diff {diff:.1e})", flush=True)
                    checked = True
                p_hu = p[:, 0].clamp(0, 1).cpu().numpy() * SPAN + HU_MIN
                for j, i in enumerate(idx):
                    masks, far_flat, n_valid, _ = per_slice_masks[j]
                    st = slice_stats(p_hu[j], gt_hu[j], smap[j], masks, far_flat, n_valid)
                    for cname, v in st.items():
                        if cname == "_n_valid":
                            continue
                        rows.append(dict(method=k, region=regions[i], id=ids[i], slice=i, part=cname,
                                         n_valid=n_valid, **v))
            for j, i in enumerate(idx):
                sanity.append(dict(region=regions[i], id=ids[i], clean_far=per_slice_masks[j][3]))
            if (s // args.batch) % 50 == 0:
                print(f"  {idx[-1] + 1}/{n} slices ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "per_slice_parts.csv"), index=False)
    pd.DataFrame(sanity).to_csv(os.path.join(args.out_dir, "sanity_clean_far.csv"), index=False)
    print(f"collected in {time.time() - t0:.0f} s -> {args.out_dir}", flush=True)


# ----------------------------------------------------------------------------- analysis
def block_ci(values, blocks, rng, nboot=4000):
    """Mean and 95% CI by resampling blocks (values: per-slice array; blocks: block label per slice)."""
    values = np.asarray(values, float)
    ub, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(ub))
    cnts = np.bincount(inv, minlength=len(ub)).astype(float)
    pick = rng.integers(0, len(ub), (nboot, len(ub)))
    boots = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def analyze(out_dir):
    df = pd.read_csv(os.path.join(out_dir, "per_slice_parts.csv"))
    audit = pd.read_csv(os.path.join(REPO, "evaluation_results_data_audit", "per_slice.csv"))
    audit = audit[audit.split == "val"][["region", "id", "unpred_>=150", "cov_>=150", "vgt_>=150"]]
    sanity = pd.read_csv(os.path.join(out_dir, "sanity_clean_far.csv"))
    rng = np.random.default_rng(0)
    rep, summary = [], {"definitions": {"clean_hu": CLEAN_HU, "artifact_hu": ART_HU, "art_sigma_px": ART_SIGMA,
                                        "hp_sigma_px": HP_SIGMA, "dist_bands_mm": DIST_BANDS_MM}}
    p = lambda s="": rep.append(s)
    for region in ("body", "head"):
        d = df[df.region == region]
        slices = np.sort(d.slice.unique())
        p(f"\n{'=' * 100}\n{region.upper()}  (n = {len(slices)} validation slices)")
        p(f"sanity: share of patient pixels >= 60 mm from metal labelled 'clean' by the input map: "
          f"median {sanity[sanity.region == region].clean_far.median():.3f}")
        # ---- context table: pooled per class
        p(f"\n[1] Per class (pooled over slices): share of valid pixels | RMSE | low-pass RMSE | high-pass RMSE "
          f"(HU) | mean SSIM")
        p(f"{'class':<10}{'share':>7} | " + " | ".join(f"{m:^31}" for m in METHODS))
        nv = d[(d.method == "base") & (d.part == "air")].n_valid.sum()
        for c in CLASSES + DIST_NAMES:
            x = d[d.part == c]
            share = x[x.method == "base"].n.sum() / nv
            cells = []
            for m in METHODS:
                y = x[x.method == m]
                N = y.n.sum()
                cells.append(f"{np.sqrt(y.sse.sum() / N):5.1f} {np.sqrt(y.sse_lp.sum() / N):5.1f} "
                             f"{np.sqrt(y.sse_hp.sum() / N):5.1f} {y.ssim_sum.sum() / N:.4f}")
            p(f"{c:<10}{share:7.3f} | " + " | ".join(f"{s:^31}" for s in cells))
        # ---- gain attribution
        p(f"\n[2] Where does wide - baseline gain come from? Contribution to the change in whole-image SSIM "
          f"(per slice, adds up exactly) and to the change in MSE")
        piv = {}
        for m in ("base", "wide"):
            y = d[d.method == m].set_index(["slice", "part"])
            piv[m] = y
        blocks = None
        tot_ssim = np.zeros(len(slices))
        contrib, mse_c = {}, {}
        for c in CLASSES:
            b = piv["base"].xs(c, level="part").loc[slices]
            w = piv["wide"].xs(c, level="part").loc[slices]
            if blocks is None:
                blocks = (b.id.values // 20) * 10 + (0 if region == "body" else 1)
            contrib[c] = (w.ssim_sum.values - b.ssim_sum.values) / b.n_valid.values
            tot_ssim += contrib[c]
            mse_c[c] = {k: (b[k].values - w[k].values) / b.n_valid.values for k in ("sse", "sse_lp", "sse_hp")}
        t_mean = tot_ssim.mean()
        pat_ssim = sum(contrib[c] for c in CLASSES[1:])
        p(f"  total Delta SSIM_image {t_mean:+.5f} (patient {pat_ssim.mean():+.5f}, air {contrib['air'].mean():+.5f})")
        p(f"  {'class':<10}{'dSSIM contrib':>14}{'95% CI':>22}{'% of total':>11}{'% of patient':>13}"
          f"{'dMSE contrib':>13}{'lp part':>9}{'hp part':>9}   per-pixel dSSIM   per-pixel dRMSE")
        pat_mse = sum(mse_c[c]["sse"] for c in CLASSES[1:]).mean()
        pat_hp = sum(mse_c[c]["sse_hp"] for c in CLASSES[1:]).mean()
        pat_lp = sum(mse_c[c]["sse_lp"] for c in CLASSES[1:]).mean()
        rows = {}
        for c in CLASSES:
            mean, lo, hi = block_ci(contrib[c], blocks, rng)
            x = d[d.part == c]
            yb, yw = x[x.method == "base"], x[x.method == "wide"]
            pp_ssim = yw.ssim_sum.sum() / yw.n.sum() - yb.ssim_sum.sum() / yb.n.sum()
            pp_rmse = np.sqrt(yw.sse.sum() / yw.n.sum()) - np.sqrt(yb.sse.sum() / yb.n.sum())
            share_pat = mean / pat_ssim.mean() if c != "air" else np.nan
            rows[c] = dict(dssim=mean, ci=[lo, hi], pct_total=mean / t_mean, pct_patient=share_pat,
                           dmse=mse_c[c]["sse"].mean(), dmse_lp=mse_c[c]["sse_lp"].mean(),
                           dmse_hp=mse_c[c]["sse_hp"].mean(), per_pixel_dssim=pp_ssim, per_pixel_drmse=pp_rmse)
            p(f"  {c:<10}{mean:>+14.5f}   [{lo:+.5f}, {hi:+.5f}]{100 * mean / t_mean:>10.0f}%"
              f"{'' if c == 'air' else f'{100 * share_pat:>12.0f}%':>13}{mse_c[c]['sse'].mean():>13.2f}"
              f"{mse_c[c]['sse_lp'].mean():>9.2f}{mse_c[c]['sse_hp'].mean():>9.2f}   {pp_ssim:>+15.5f}   {pp_rmse:>+12.2f} HU")
        p(f"  patient MSE gain {pat_mse:.2f} HU^2: low-pass {pat_lp:.2f} ({100 * pat_lp / pat_mse:.0f}%), "
          f"high-pass {pat_hp:.2f} ({100 * pat_hp / pat_mse:.0f}%)  [cross term = remainder]")
        # ---- distance bands
        p(f"\n[3] Patient pixels by distance to metal: wide - baseline (pooled)")
        p(f"  {'band':<9}{'share of patient':>17}{'dRMSE':>8}{'dlpRMSE':>9}{'dhpRMSE':>9}{'dSSIM/px':>10}"
          f"{'% of patient SSIM gain':>24}")
        npat = d[(d.method == "base") & d.part.isin(CLASSES[1:])].n.sum()
        band_rows = {}
        for bn in DIST_NAMES:
            x = d[d.part == bn]
            yb, yw = x[x.method == "base"], x[x.method == "wide"]
            N = yb.n.sum()
            r = lambda y, k: np.sqrt(y[k].sum() / N)
            dss = (yw.ssim_sum.values - yb.ssim_sum.values) / yb.n_valid.values
            band_rows[bn] = dict(share=N / npat, drmse=r(yw, "sse") - r(yb, "sse"),
                                 dlp=r(yw, "sse_lp") - r(yb, "sse_lp"), dhp=r(yw, "sse_hp") - r(yb, "sse_hp"),
                                 dssim_px=(yw.ssim_sum.sum() - yb.ssim_sum.sum()) / N,
                                 pct=dss.mean() / pat_ssim.mean())
            v = band_rows[bn]
            p(f"  {bn:<9}{v['share']:>17.3f}{v['drmse']:>+8.2f}{v['dlp']:>+9.2f}{v['dhp']:>+9.2f}"
              f"{v['dssim_px']:>+10.5f}{100 * v['pct']:>23.0f}%")
        # ---- noise floor
        ff = d[d.part == "far_flat"].merge(audit, on=["region", "id"], how="left")
        p(f"\n[4] Flat soft tissue >= {FAR_PX} px from metal: high-pass error vs the noise floor "
          f"(audit: GT noise not shared with the input), medians over slices, HU")
        floor = ff[ff.method == "base"]["unpred_>=150"]
        p(f"  GT high-pass noise {np.sqrt(ff[ff.method == 'base']['vgt_>=150'].median()):.1f} = shared with input "
          f"{np.sqrt(ff[ff.method == 'base']['cov_>=150'].median()):.1f} (+) unpredictable "
          f"{np.sqrt(floor.median()):.1f}  <- floor for the error")
        noise = {}
        for m in METHODS:
            y = ff[(ff.method == m) & ff.hp_err_var.notna() & ff["unpred_>=150"].notna()]
            ratio = (y.hp_err_var / y["unpred_>=150"]).median()
            excess = np.sqrt(np.clip(y.hp_err_var - y["unpred_>=150"], 0, None)).median()
            noise[m] = dict(hp_err=float(np.sqrt(y.hp_err_var.median())), ratio_to_floor=float(ratio),
                            excess=float(excess), out_noise=float(np.sqrt(y.hp_pred_var.median())), n=len(y))
            p(f"  {m:<5} hp error {noise[m]['hp_err']:5.1f} | error/floor variance ratio {ratio:5.2f} | "
              f"excess over floor {excess:5.1f} | output hp noise {noise[m]['out_noise']:5.1f}  (n={len(y)})")
        # ---- verdict (pre-specified rule)
        clean_share = rows["clean"]["pct_patient"]
        art_share = rows["mild"]["pct_patient"] + rows["artifact"]["pct_patient"]
        hp_share = pat_hp / pat_mse if pat_mse > 0 else np.nan
        if clean_share >= 2 / 3 and hp_share >= 2 / 3:
            verdict = "DENOISING-DOMINATED"
        elif art_share >= 2 / 3:
            verdict = "ARTIFACT-DOMINATED"
        else:
            verdict = "MIXED"
        p(f"\n  VERDICT ({region}, pre-specified rule): {verdict}  "
          f"[clean share of patient SSIM gain {100 * clean_share:.0f}%, mild+artifact {100 * art_share:.0f}%, "
          f"high-pass share of patient MSE gain {100 * hp_share:.0f}%]")
        summary[region] = dict(n=int(len(slices)), total_dssim=float(t_mean), classes=rows, bands=band_rows,
                               noise=noise, verdict=verdict, clean_share=float(clean_share),
                               artifact_share=float(art_share), hp_share=float(hp_share))
    text = "\n".join(rep)
    print(text)
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ma_dir")
    ap.add_argument("--gt_dir")
    ap.add_argument("--li_dir")
    ap.add_argument("--mask_dir")
    ap.add_argument("--out_dir", default=os.path.join(REPO, "evaluation_results_capacity"))
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--max_slices", type=int, default=0)
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--analyze_only", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(0 if self_test() else 1)
    if not args.analyze_only:
        collect(args)
    analyze(args.out_dir)


if __name__ == "__main__":
    main()
