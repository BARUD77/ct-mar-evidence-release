"""Score every grouped-split model on the 29 official AAPM cases under several metal-mask conditions (post hoc,
added 2026-11-24 after external review). Inference only; the 29-case data are in aapm_evaluation/ (no D: needed).

Mask conditions (the LI input, the refiner gate and the metal reinsertion all use the condition's mask):
  estimated  fill_holes(input >= 3072 HU): the challenge-compliant pipeline of the paper. Existing scores must be
             reproduced (checked against aapm29_eval/*/summary*.json).
  official   the official metal masks (structures.pkl): DIAGNOSTIC, uses information unavailable at test time.
             One boundary pixel is removed per case (score.py fails on a perfect mask).
  percase    fill_holes(input >= t_c), t_c = the organizers' per-case metal threshold (recommended reinsertion value
             minus 1 HU): DIAGNOSTIC, uses the same case-specific information as the metal reinsertion.

Methods: 20 single models (5 base seeds, weighted loss, widths, dictionary networks), every ensemble of base seeds,
2 x C126, 3 x C48, the refiners on base seed 1, and the averaged refiner on every base seed.
Besides the official score, the script reports the paper's in-distribution metric on the same cases: RMSE of the
network output (before metal reinsertion) on artifact pixels and on all patient pixels, with the official metal mask
dilated by 2 px excluded, classes as in evaluate_capacity_decomposition (|G3(input - GT)| >= 40 HU inside the patient).

Outputs: aapm29_eval/all_models/summary_<condition>.json (+ one submission folder per method).
Usage:   python score_aapm29_all.py [--conditions estimated,official,percase] [--only base_s1,ens_12345]
"""
import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

REPO = Path(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
for _p in (REPO, REPO / "colab"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from score_aapm29_maskrule import load_pipeline  # noqa: E402
from models.swin_unet_dual.load import load_swin  # noqa: E402
from models.near_metal_refiner import distance_mm, load_refiner  # noqa: E402
import evaluate_test_set as ets  # noqa: E402  (model registry only; no test data is read)
from data_audit import body_mask  # noqa: E402

OUT = REPO / "aapm29_eval" / "all_models"
BASES = [f"base_s{i}" for i in range(1, 6)]
SINGLE = BASES + [f"aw4_s{i}" for i in (1, 2, 3)] + ["aw4lp1_s1"] + [f"e48_s{i}" for i in (1, 2, 3)] + \
    ["e72_s1", "e72_s2"] + [f"e126_s{i}" for i in (1, 2, 3)] + \
    ["gs_acdnet", "gs_acdnet_s43", "gs_oscnetplus", "gs_oscnetplus_s43"]
OOF = ["refiner_oof_s1.pt", "refiner_oof_s2.pt", "refiner_oof_s3.pt"]
# mask-consistent refiners (post hoc, 2026-11-24; evaluation_results_refiner_masks/PREDECLARATION.md)
OOFEST = ["refiner_oofest_s1.pt", "refiner_oofest_s2.pt", "refiner_oofest_s3.pt"]
ART_SIGMA, ART_HU = 3.0, 40.0


def methods():
    m = {k: dict(members=[k]) for k in SINGLE}
    for n in (2, 3, 4, 5):
        for sub in itertools.combinations(BASES, n):
            m["ens_" + "".join(b[-1] for b in sub)] = dict(members=list(sub))
    m["ens_e126x2"] = dict(members=["e126_s1", "e126_s2"])
    m["ens_e48x3"] = dict(members=["e48_s1", "e48_s2", "e48_s3"])
    for i, f in enumerate(OOF, 1):
        m[f"ref_oof_s{i}@base_s1"] = dict(members=["base_s1"], refiner=[f])
    m["ref_insample_s1@base_s1"] = dict(members=["base_s1"], refiner=["refiner_insample_s1.pt"])
    for b in BASES:
        m[f"ref_oofavg@{b}"] = dict(members=[b], refiner=OOF)
    if all((REPO / "refiner_runs" / f).exists() for f in OOFEST):
        for b in BASES:
            m[f"ref_oofestavg@{b}"] = dict(members=[b], refiner=OOFEST)
    return m


def existing_scores():
    s = {}
    for f in ["loss_ablation/summary_loss_ablation_wmetal.json", "refiner/summary_wmetal.json",
              "grouped_baselines/summary_wmetal.json", "ensembles/summary_wmetal.json"]:
        m = json.load(open(REPO / "aapm29_eval" / f))
        m = m.get("methods", m)
        for k, v in m.items():
            if isinstance(v, dict) and "final_score" in v:
                k = k.replace("_wmetal", "").replace("@best", "")
                s.setdefault({"ens_s1s2": "ens_12"}.get(k, k), float(v["final_score"]))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", default="estimated,official,percase")
    ap.add_argument("--only", default="", help="comma-separated method keys (default: all)")
    ap.add_argument("--tag", default="", help="write summary_<condition>_<tag>.json (use with --only, so the "
                                              "full summaries are not overwritten)")
    args = ap.parse_args()
    g = load_pipeline()
    dev = g["DEVICE"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    CASES, T = g["CASES"], g["to_tensor"]
    inputs = g["load_inputs"]()
    gt = g["load_official_pkl"]("base")
    structs, params = g["load_official_pkl"]("structures"), g["load_official_pkl"]("parameters")
    st4 = ndi.generate_binary_structure(2, 1)
    true_metal = {c: np.asarray(structs[c]["metal"]).astype(bool) for c in CASES}

    # scoring pixels for the in-distribution metric (independent of the mask condition and of the prediction)
    cls = {}
    for c in CASES:
        g_hu, in_hu = np.asarray(gt[c], np.float64), np.asarray(inputs[c], np.float64)
        valid = ~ndi.binary_dilation(true_metal[c], structure=st4, iterations=2)
        pat = valid & body_mask(np.clip(g_hu, -1024, 3072))
        art = np.abs(ndi.gaussian_filter(np.clip(in_hu, -1024, 3072) - np.clip(g_hu, -1024, 3072), ART_SIGMA))
        cls[c] = dict(artifact=pat & (art >= ART_HU), patient=pat, gt=np.clip(g_hu, -1024, 3072))

    def cond_masks(cond):
        if cond == "estimated":
            return {c: g["estimate_metal_mask"](inputs[c]) for c in CASES}
        if cond == "official":
            m = {c: true_metal[c].copy() for c in CASES}
            for c in CASES:                                   # score.py fails on a perfect mask
                edge = m[c] & ~ndi.binary_erosion(m[c], st4)
                if edge.any():
                    y, x = np.argwhere(edge)[0]
                    m[c][y, x] = False
            return m
        if cond == "percase":
            return {c: ndi.binary_fill_holes(inputs[c] >= g["AAPM_RECOMMENDED_METAL_HU"][c] - 1.0) for c in CASES}
        raise ValueError(cond)

    M = methods()
    if args.only and not args.tag:
        raise SystemExit("--only needs --tag (otherwise the full summary would be overwritten)")
    if args.only:
        M = {k: M[k] for k in args.only.split(",")}
    need = sorted({x for m in M.values() for x in m["members"]})
    zoo = ets.load_zoo() if any(ets.SINGLE[k]["kind"] == "zoo" for k in need) else None
    ref_files = sorted({f for m in M.values() for f in m.get("refiner", [])})
    refs = {f: load_refiner(REPO / "refiner_runs" / f, dev)[0] for f in ref_files}
    old = existing_scores()
    OUT.mkdir(parents=True, exist_ok=True)

    for cond in args.conditions.split(","):
        t0 = time.time()
        masks = cond_masks(cond)
        dice = {c: 2 * (masks[c] & true_metal[c]).sum() / max(masks[c].sum() + true_metal[c].sum(), 1) for c in CASES}
        li_n = {c: g["hu_to_norm"](g["li_hu_from_mu"](g["li_mu_from_ma"](inputs[c], masks[c]))) for c in CASES}
        ma_n = {c: g["hu_to_norm"](inputs[c]) for c in CASES}
        dist = {c: distance_mm(masks[c], float(params[c]["voxelsize"][0])) for c in CASES}
        print(f"[{cond}] masks + LI ready ({time.time() - t0:.0f} s); mean mask Dice vs official "
              f"{np.mean(list(dice.values())):.3f}", flush=True)
        raw = {}
        for k in need:
            s = ets.SINGLE[k]
            if s["kind"] == "swin":
                net, _ = load_swin(s["model"], str(s["cfg"]), str(s["ckpt"]), s.get("model_kwargs"), device=dev)
                fwd = lambda mm, ma, li, mk: mm(torch.cat([ma, li], 1))
            else:
                net, fwd = ets.build_single(k, dev, zoo)
            with torch.no_grad():
                raw[k] = {c: fwd(net, T(ma_n[c]), T(li_n[c]), T(masks[c].astype(np.float32))).float().cpu()
                          for c in CASES}
            del net
            torch.cuda.empty_cache()
        print(f"[{cond}] {len(need)} models predicted ({time.time() - t0:.0f} s)", flush=True)
        res = {}
        out_json = OUT / (f"summary_{cond}_{args.tag}.json" if args.tag else f"summary_{cond}.json")
        for k, m in M.items():
            outs, sse_a, n_a, sse_p, n_p = {}, {}, {}, {}, {}
            with torch.no_grad():
                for c in CASES:
                    p = torch.stack([raw[x][c] for x in m["members"]]).mean(0)
                    if m.get("refiner"):
                        pd_ = p.to(dev)
                        p = torch.stack([refs[f](T(ma_n[c]), T(li_n[c]), pd_, T(dist[c]),
                                                 T(masks[c].astype(np.float32))) for f in m["refiner"]]).mean(0).cpu()
                    hu = g["norm_to_hu"](p[0, 0].numpy())
                    e2 = (hu - cls[c]["gt"]) ** 2
                    sse_a[c], n_a[c] = float(e2[cls[c]["artifact"]].sum()), int(cls[c]["artifact"].sum())
                    sse_p[c], n_p[c] = float(e2[cls[c]["patient"]].sum()), int(cls[c]["patient"].sum())
                    outs[c] = g["reinsert_metal"](hu, c, inputs[c], masks[c])
            work = OUT / cond / k.replace("@", "_on_")
            g["write_submission"](work, outs)
            r = g["run_official_score"](work)
            r["artifact_rmse_hu"] = float(np.sqrt(sum(sse_a.values()) / max(sum(n_a.values()), 1)))
            r["patient_rmse_hu"] = float(np.sqrt(sum(sse_p.values()) / max(sum(n_p.values()), 1)))
            r["artifact_sse"], r["artifact_n"] = sse_a, n_a
            res[k] = r
            chk = ""
            if cond == "estimated" and k in old:
                chk = f" (existing {old[k]:.4f}, diff {r['final_score'] - old[k]:+.4f})"
            print(f"  [{cond}] {k:<26} final {r['final_score']:.4f}  artifact RMSE {r['artifact_rmse_hu']:.1f} HU{chk}",
                  flush=True)
            json.dump({"condition": cond, "challenge_compliant": cond == "estimated", "mask_dice": dice,
                       "methods": res}, open(out_json, "w"), indent=1)
        print(f"[{cond}] done in {time.time() - t0:.0f} s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
