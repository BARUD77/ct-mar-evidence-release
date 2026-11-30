# Test-set evaluation protocol (fixed 2026-11-20, before any model was run on the test set)

The user approved test-set use on 2026-11-20. This file was written after the overlap check (ground-truth images only)
and before any prediction on the test set. Anything not listed here is labelled *post hoc* in the paper.

## Data
- AAPM CT-MAR test set: 1,000 slices (864 body, 136 head) in `D:\val_npy\body_head_validate\{Baseline,Target,LI,Mask}`.
  It is loaded with `CTMetalArtifactDataset(split="test", **DATASET_KWARGS)`, the same window and options as training.
- **Overlap check** (`splits/check_test_overlap.py`; ground truth only; `test_overlap.json`):
  - **Body test is held out at patient level.** Median nearest-training similarity is 0.849. 0% of slices are above
    the random-pair p99.9, and 0% are at twin level. The grouped validation set scores 0.916 / 17.4% / 0%, so the
    body test set is cleaner than our validation set.
  - **Head test is not patient-independent.** Median similarity is 0.962, 11.0% of slices are above the random-pair
    p99.9, and 3 slices (2.2%) are at twin level. The head data come from about 10 patients, so test head slices
    share patients with training. Head test results are reported as "seen patients". The **body test set is the
    primary in-distribution result.**

## Models (best.pt, the same checkpoints as in validation)
- **Grouped split v1:**
  - base s1–s5;
  - aw4 s1–s3 and aw4lp1 s1;
  - e126 s1–s3, e48 s1–s3, e72 s1 (each one included only when its checkpoint exists);
  - refiners on base s1: OOF s1/s2/s3, in-sample s1, and R9 (mean of the 3 OOF corrections);
  - OOF s1 on base s2.
- **Ensembles (E4, declared 2026-11-20):** equal-weight output averages.
  - Every subset of base s1–s5, summarised by size (1–5).
  - 3× e48 vs 1× e96, and 2× e96 vs 1× e126.
  - No member selection.
- **Old per-slice split:**
  - Swin MA-only, Swin MA+LI, SPADE mask, SPADE soft;
  - U-Net MA and MA+LI;
  - ACDNet, OSCNet+, ADN;
  - dual encoder add / gate / xattn and swin_wide.
  - MARMamba needs Linux, so it is evaluated on Colab with the same script if possible.
- **References:** uncorrected MA and LI.

## Metrics (identical code to the validation analysis)
- Pixel classes and distance bands: `evaluate_capacity_decomposition.slice_masks / slice_stats`. Pooled RMSE in HU,
  metal dilated by 2 px and excluded.
- Whole-image SSIM, PSNR and RMSE: `baselines/common/eval_utils.evaluate_predictions`.
- AAPM metrics, **adapted (not official)**, from `aapm_metrics.compute_aapm_from_norm`:
  - RMSE in the body, SSIM, bone area change, bone Dice, bone Hausdorff (reported but treated as uninformative),
    streak amplitude.
  - The other official metrics (noise, metal integrity, sharpness, proton range) need the per-case regions that
    exist only for the 29 official cases, so they are not computed on the test set.

## Endpoints and comparisons (the same as validation)
- **Primary:** body RMSE on artifact pixels, change vs base s1, against the spread across base seeds s1–s5.
- **Secondary:** head artifact pixels (seen patients), distance bands, SSIM guard (−0.002), adapted AAPM metrics.
- **Comparisons:**
  - refiners and R9 vs base s1;
  - aw4 vs base s1, plus same-seed pairs;
  - sizes vs base;
  - ensemble-size curve;
  - old-split models vs each other.
  - Old-split vs grouped-split models are compared descriptively only: different training slices, similar pool.
- **Statistics:** paired 95% CI from block bootstrap (blocks of 20 consecutive test IDs per region, 4000 resamples).

## Rules
- Run once. No checkpoint, gate, mask or threshold is changed after test results are seen.
- Re-running is allowed only to add the pending checkpoints (e126 s3, e48 s2/s3, e72 s1) with the same code.
