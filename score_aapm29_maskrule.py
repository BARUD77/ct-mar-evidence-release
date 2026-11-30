"""Re-score Swin checkpoints on the 29 official AAPM cases with a different metal-mask rule.

The pipeline is exactly that of eval_aapm29_swin_dual.ipynb / eval_loss_ablation.ipynb: its helper cells (input
loading, metal mask, LI, normalization, metal reinsertion, official score.py) are executed from that notebook
unchanged; only the metal-mask rule is replaced:
    --mask rule   fill_holes(input >= --thresh), then erode (--morph k > 0) or dilate (k < 0) by |k| px
                  (challenge-compliant; choose thresh/morph on TRAINING data: calibrate_metal_mask.py)
    --mask oracle the official metal masks (structures.pkl): DIAGNOSTIC ONLY, not challenge-compliant;
                  shows how much a perfect mask would change the score. Never tune on it.
The LI input is recomputed from the new mask, as the pipeline would.

Usage (repo root, cuda_test env):
    python score_aapm29_maskrule.py --mask oracle
    python score_aapm29_maskrule.py --mask rule --thresh 3072 --morph 0      (= the current pipeline)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
sys.path.insert(0, str(REPO))
CKPT_ROOT = Path(r"checkpoints\Models_artifact weighted")
MODELS = {"base_s1": "best_loss_base_e96_s1.pt", "aw4_s1": "best_loss_aw4_e96_s1.pt",
          "base_s2": "best_loss_base_e96_s2.pt"}
CFG = REPO / "models" / "swin_unet_v2" / "config.yaml"


def load_pipeline():
    """Execute aapm29_pipeline.py (the config and helper cells of eval_aapm29_swin_dual.ipynb, verbatim)."""
    g = {"__name__": "aapm29_pipeline"}
    exec(compile((REPO / "aapm29_pipeline.py").read_text(encoding="utf-8"), "aapm29_pipeline.py", "exec"), g)
    assert g["INPUT_SOURCE"] == "wmetal_pkl" and g["METAL_FILL"] == "aapm_recommended"
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mask", choices=["rule", "oracle"], required=True)
    ap.add_argument("--thresh", type=float, default=3072.0)
    ap.add_argument("--morph", type=int, default=0)
    ap.add_argument("--models", default="base_s1,aw4_s1,base_s2")
    args = ap.parse_args()
    from scipy import ndimage as ndi
    from models.swin_unet_dual.load import load_swin
    g = load_pipeline()
    dev = g["DEVICE"]
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    CASES = g["CASES"]
    inputs = g["load_inputs"]()
    st = ndi.generate_binary_structure(2, 1)
    if args.mask == "oracle":
        s = g["load_official_pkl"]("structures")
        masks = {c: np.asarray(s[c]["metal"]).astype(bool) for c in CASES}
        # A perfect mask gives Dice 1.0000000000000002 in score.py (float rounding), which its score
        # interpolation rejects. Remove one boundary pixel per case (Dice ~0.99; negligible for a diagnostic).
        for c in CASES:
            edge = masks[c] & ~ndi.binary_erosion(masks[c], st)
            if edge.any():
                y, x = np.argwhere(edge)[0]
                masks[c][y, x] = False
        tag = "oracle"
        print("ORACLE masks (official structures.pkl): DIAGNOSTIC ONLY, not challenge-compliant")
    else:
        masks = {}
        for c in CASES:
            m = ndi.binary_fill_holes(inputs[c] >= args.thresh)
            if args.morph > 0:
                m = ndi.binary_erosion(m, st, iterations=args.morph)
            elif args.morph < 0:
                m = ndi.binary_dilation(m, st, iterations=-args.morph)
            masks[c] = m
        tag = f"rule_t{int(args.thresh)}_m{args.morph}"
    print(f"mask {tag}: metal pixels per case median {np.median([m.sum() for m in masks.values()]):.0f}")
    t0 = time.time()
    li_n = {c: g["hu_to_norm"](g["li_hu_from_mu"](g["li_mu_from_ma"](inputs[c], masks[c]))) for c in CASES}
    ma_n = {c: g["hu_to_norm"](inputs[c]) for c in CASES}
    print(f"LI recomputed with this mask in {time.time() - t0:.0f} s")
    out_root = REPO / "aapm29_eval" / "mask_calibration" / tag
    res = {}
    for key in args.models.split(","):
        m, _ = load_swin("swinunet_v2", str(CFG), str(CKPT_ROOT / MODELS[key]), device=dev)
        outs = {}
        with torch.no_grad():
            for c in CASES:
                x = torch.cat([g["to_tensor"](ma_n[c]), g["to_tensor"](li_n[c])], 1)
                pred = m(x).float()[0, 0].cpu().numpy()
                outs[c] = g["reinsert_metal"](g["norm_to_hu"](pred), c, inputs[c], masks[c])
        del m
        work = out_root / f"{key}_wmetal"
        g["write_submission"](work, outs)
        r = g["run_official_score"](work)
        res[key] = r
        mm = {k: np.mean([r["per_case_scores"][c][k] for c in CASES]) for k in g["SCORE_METRICS"]}
        print(f"  {key:<8} final {r['final_score']:.3f} | " +
              " ".join(f"{g['METRIC_NAMES'][k]} {v:.2f}" for k, v in mm.items()), flush=True)
    with open(out_root / "summary.json", "w") as f:
        json.dump({"mask": tag, "challenge_compliant": args.mask == "rule", "methods": res}, f, indent=2)
    print(f"saved {out_root / 'summary.json'}")


if __name__ == "__main__":
    main()
