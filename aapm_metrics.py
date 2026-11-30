"""AAPM CT-MAR Grand Challenge metrics for the 1000-slice evaluation set -- ADAPTED (NOT OFFICIAL).

Thin wrapper around the OFFICIAL, UNMODIFIED scoring code in aapm_evaluation/utils.py
(byte-identical to github.com/xcist/example/tree/main/AAPM_datachallenge/scoring). No metric is
re-implemented here: every value comes from an official function, or, for RMSE, from the same two
calls that the official score.py makes inline (score.py lines 103-106, sklearn mean_squared_error
then sqrt).

Why "adapted (not official)": the official scoring uses hand-drawn masks for each of its 29 cases
(structures.pkl). Our slices have none, so the patient outline ("external") is built from the
GT and the streak region is our own choice:

  external (body)  = binary_fill_holes((GT_hu > -500) | metal)     [-500 HU = existing BODY_HU_THRESH]
  metal_dil        = ndimage.binary_dilation(metal, iterations=2)  [as official score.py line 87]
  extwom           = external & ~metal                             [official `mask_extwom`]
  extwom_dil       = external & ~metal_dil                         [official `mask_extwom_dil`]
  streak ROI       = extwom_dil                                    [official uses a per-case `roi_amplitude`]

Metrics (raw values, lower is better unless noted):
  rmse_hu             : sqrt(sklearn mse(gt[extwom_dil], pred[extwom_dil]))       (score.py L103-106)
  ssim                : utils.metric_ssim(gt, pred, extwom_dil, metal_dil)[1]     (higher is better)
  bone_area_change    : utils.metric_bone_geometry(gt, pred, extwom, ...)[0]
  bone_dice           : utils.metric_bone_geometry(...)[1]                        (higher is better)
  bone_hausdorff_px   : utils.metric_bone_geometry(...)[2]  (computed but NOT scored officially)
  streak_amplitude_hu : utils.metric_streak(pred, gt, extwom_dil)

No 0-4 scores: the official score breakpoints are hard-coded per official case ('01'..'29') and
do not exist for these slices. Skipped metrics (need per-case inputs we do not have): noise,
image sharpness, metal integrity, proton beam range.

Inputs to compute_aapm_metrics are HU arrays (H, W) = (512, 512) and a binary metal mask.
The reference must be the metal-free GT (never the METAL_MASK_ON_GT-painted target).
"""
import importlib.util
import os

import numpy as np
from scipy import ndimage

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Folder holding the official scoring code (utils.py). Override with the AAPM_OFFICIAL_DIR
# environment variable, e.g. on Colab if the folder lives elsewhere.
AAPM_OFFICIAL_DIR = os.environ.get("AAPM_OFFICIAL_DIR", os.path.join(_REPO_ROOT, "aapm_evaluation"))

LABEL = "adapted (not official)"
BODY_HU_THRESH = -500.0    # same body threshold as the eval notebooks (BODY_HU_THRESH)
METAL_DILATE_ITERS = 2     # official score.py: ndimage.binary_dilation(metal, iterations=2)
IMAGE_SHAPE = (512, 512)   # official bone/metal functions hard-code 512x512

# Per-image keys produced by compute_aapm_metrics (order used for JSON / tables).
AAPM_KEYS = ("rmse_hu", "ssim", "bone_area_change", "bone_dice", "bone_hausdorff_px",
             "streak_amplitude_hu")
HIGHER_IS_BETTER = {"ssim", "bone_dice"}

_official = None


def load_official_utils():
    """Import the official aapm_evaluation/utils.py by file path (cached).

    Loaded under a private module name because the repo root also has a `utils.py`.
    """
    global _official
    if _official is None:
        path = os.path.join(AAPM_OFFICIAL_DIR, "utils.py")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Official AAPM scoring code not found at {path}. Put the official "
                f"'scoring' folder there or set the AAPM_OFFICIAL_DIR environment variable.")
        spec = importlib.util.spec_from_file_location("aapm_official_utils", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _official = module
    return _official


def build_masks(gt_hu, metal_mask):
    """Masks used by the adapted metrics (see module docstring). All boolean (H, W)."""
    metal = np.asarray(metal_mask) > 0.5
    external = ndimage.binary_fill_holes((np.asarray(gt_hu) > BODY_HU_THRESH) | metal)
    metal_dil = ndimage.binary_dilation(metal, iterations=METAL_DILATE_ITERS)
    extwom = external & ~metal
    extwom_dil = external & ~metal_dil
    return {"metal": metal, "metal_dil": metal_dil, "external": external,
            "extwom": extwom, "extwom_dil": extwom_dil}


def _finite_or_none(v):
    v = float(v)
    return v if np.isfinite(v) else None


def compute_aapm_metrics(pred_hu, gt_hu, metal_mask):
    """Raw adapted AAPM metrics for one slice.

    Args:
        pred_hu: (H, W) method output in HU.
        gt_hu: (H, W) metal-free reference in HU.
        metal_mask: (H, W) binary metal mask (1 = metal).

    Returns:
        dict {key: float or None} for key in AAPM_KEYS. None = undefined for this slice
        (e.g. no GT bone -> official bone metric divides by zero).
    """
    U = load_official_utils()
    # Official inputs are float32 (submitted .raw files and base.pkl are float32).
    pred = np.asarray(pred_hu, dtype=np.float32)
    gt = np.asarray(gt_hu, dtype=np.float32)
    if pred.shape != IMAGE_SHAPE or gt.shape != IMAGE_SHAPE:
        raise ValueError(f"Official AAPM functions need {IMAGE_SHAPE} images, got "
                         f"pred {pred.shape}, gt {gt.shape}.")
    m = build_masks(gt, metal_mask)
    sel = m["extwom_dil"]

    out = {}
    # CT-number accuracy: the official score.py computes this inline (lines 103-106).
    out["rmse_hu"] = _finite_or_none(np.sqrt(U.mse(gt[sel], pred[sel])))
    # Overall integrity (SSIM); official signature metric_ssim(data_ref, data_img, mask, metalmask).
    _, ssim_masked = U.metric_ssim(gt, pred, sel, m["metal_dil"])
    out["ssim"] = _finite_or_none(ssim_masked)
    # Bone integrity; official signature metric_bone_geometry(img_ref, img_mar, mask, bonetrs,
    # voxelsize). `bonetrs` is unused inside the function and voxelsize cancels in both returned
    # ratios, so 1.0 (pixel units) is used.
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_rel, dice, hdd = U.metric_bone_geometry(gt, pred, m["extwom"], None, 1.0)
    out["bone_area_change"] = _finite_or_none(vol_rel)
    out["bone_dice"] = _finite_or_none(dice)
    out["bone_hausdorff_px"] = _finite_or_none(hdd)
    # Streak amplitude; official signature metric_streak(img_mar, img_ref, roi_amplitude).
    out["streak_amplitude_hu"] = _finite_or_none(U.metric_streak(pred, gt, sel))
    return out


def norm_to_hu(x, hu_min, hu_max):
    """[0,1] normalized -> HU, clamped to the window first (as the existing eval protocols do)."""
    x = x.detach().float().cpu().numpy() if hasattr(x, "detach") else np.asarray(x, dtype=np.float32)
    x = np.clip(x, 0.0, 1.0)
    return x * (float(hu_max) - float(hu_min)) + float(hu_min)


def compute_aapm_from_norm(pred_norm, gt_norm, metal_mask, hu_min, hu_max):
    """Same as compute_aapm_metrics, for (H, W) tensors/arrays in the dataset's [0,1] space."""
    m = metal_mask.detach().cpu().numpy() if hasattr(metal_mask, "detach") else np.asarray(metal_mask)
    return compute_aapm_metrics(norm_to_hu(pred_norm, hu_min, hu_max),
                                norm_to_hu(gt_norm, hu_min, hu_max), np.squeeze(m))


def summarize(per_image_values):
    """Mean / sample std (ddof=1) over the non-None values, plus how many were valid."""
    vals = np.array([v for v in per_image_values if v is not None], dtype=np.float64)
    return {"mean": float(vals.mean()) if vals.size else None,
            "std": float(vals.std(ddof=1)) if vals.size > 1 else (0.0 if vals.size else None),
            "n_valid": int(vals.size)}


def aapm_metadata():
    """Description block stored in each JSON's "aapm" section."""
    return {
        "label": LABEL,
        "official_code": "aapm_evaluation/utils.py (xcist/example AAPM_datachallenge/scoring, unmodified)",
        "units": "HU; prediction and GT clamped to the dataset window before conversion",
        "external_mask": f"binary_fill_holes((GT_hu > {BODY_HU_THRESH}) | metal)  [adapted: official "
                         "uses a hand-drawn per-case patient outline]",
        "metal_exclusion": f"metal mask dilated {METAL_DILATE_ITERS}x (scipy default structure), as official",
        "metrics": {
            "rmse_hu": "RMSE inside external minus dilated metal (official score.py L103-106) [lower better]",
            "ssim": "utils.metric_ssim, data_range=5000, dilated metal set to 100 HU, mean over "
                    "external minus dilated metal [higher better]",
            "bone_area_change": "utils.metric_bone_geometry: |1 - bone area/GT bone area|, bone = "
                                "150<HU<2500 inside external minus metal [lower better]",
            "bone_dice": "utils.metric_bone_geometry: Dice of bone masks [higher better]",
            "bone_hausdorff_px": "utils.metric_bone_geometry: Hausdorff distance in pixels "
                                 "(not used in official scoring) [lower better]",
            "streak_amplitude_hu": "utils.metric_streak: mean of top 5% minus mean of bottom 5% of "
                                   "(pred - GT); ROI adapted = external minus dilated metal "
                                   "(official: per-case roi_amplitude) [lower better]",
        },
        "scores_0_4": None,
        "scores_note": "Official 0-4 breakpoints exist only for the 29 official cases; raw values only.",
        "skipped": {
            "noise": "needs per-case homogeneous-tissue ROI",
            "image_sharpness": "needs per-case soft/bone edge ROIs",
            "metal_integrity": "GT is metal-free and models are not asked to reinsert metal; needs "
                               "per-case metal region and threshold",
            "proton_beam_range": "needs per-case tumour mask and beam angle",
        },
    }
