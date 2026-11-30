# Mask-consistent refiner: pre-declaration

Written 2026-11-24, before any mask-consistent refiner was trained. Post hoc experiment (after the experiment
freeze of 2026-11-23 and after the official-case results of the existing refiners were known); it is labelled
as such wherever it is reported.

## Motivation
The existing refiners were trained with the exact metal masks of the training data. On the official cases the
mask is estimated with fill_holes(input >= 3072 HU). Applying that rule to the validation slices halves the
refiner's gain in body slices (-4.46 -> -2.20 HU artifact RMSE) and makes 20-40 mm pixels 1.0 HU worse
(evaluate_refiner_masks.py, summary_oofavg.csv).

## What is trained
Three refiners, seeds 1, 2, 3: same network, same cross-fitted base predictions (D:\data_npy\refiner_crops\oof),
same schedule (30 epochs, AdamW 3e-4, batch 32, last epoch kept) as refiner_oof_s1..s3. The only change:
- gate, distance channel and mask channel are computed from the ESTIMATED mask, fill_holes(MA >= 3072 HU),
  taken from the full image;
- training crops are centred on pixels within 20 mm of the estimated mask;
- the loss still excludes the TRUE metal pixels (training-time information, like the ground truth).

No other variants (mixed masks, mask augmentation, different radii) are trained before the official scoring.
Files: refiner_runs/refiner_oofest_s{1,2,3}.pt. "Averaged" = mean of the three corrections, as before.

## Step A: validation (grouped split v1, 1,403 slices; scoring with the true mask, as everywhere)
Primary: body artifact RMSE of the new averaged refiner with the estimated mask, versus the existing averaged
refiner with the estimated mask (paired slice bootstrap, 2,000 resamples). "Recovered" = the 95% interval of the
difference is below 0.

Secondary: fraction of the true-mask gain (-4.46 HU body, -11.88 HU head) reached; 20-40 mm change vs base;
the new refiner given the true mask (reverse mismatch).

## Step B: official cases (one scoring, no iteration afterwards)
Scored once, whatever step A shows, unless step A reveals an implementation error (which would be fixed and
noted here before scoring). After the official numbers are seen, no retraining and no further variants.

Methods: new averaged refiner on each of the five base seeds (as ref_oofavg@base_s1..s5), mask conditions
"estimated" and "official" of score_aapm29_all.py.

Primary: change in artifact RMSE vs base under the estimated mask, mean over the five base seeds, case bootstrap
interval; compared with the existing refiner's +3.3 HU [0.3, 7.8].

Secondary: official score (existing refiner: 1.359 -> 1.343); the six low-density cases separately;
the official-mask condition.

## Known limits (fixed in advance)
- In training, the LI input is still computed from the true mask; on the official cases it comes from the
  estimated mask. Not addressed here.
- Low-density implants (cases 02, 04, 05, 12, 13, 14) do not occur in the training data.
- On validation the estimated mask matches the true mask less well (Dice 0.65 / 0.55) than on the official
  cases (0.77).

## Step A result (2026-11-24, 19:20; stepA_summary.csv)
Training: three runs finished (30 epochs each, last epoch kept); the crops were read from an identical copy on the
internal SSD (D: was too slow). A first parallel launch crashed at start-up with a memory error before any epoch;
nothing from it was kept. No implementation error found.

Change vs base in artifact RMSE (HU), validation, scored with the true mask:

| | existing, true mask | existing, estimated mask | new, estimated mask | new, true mask |
|---|---|---|---|---|
| body, artifact | -4.46 | -2.20 | -4.79 [-5.41, -4.26] | -2.68 |
| body, 0-5 mm | -19.83 | -7.50 | -19.66 | -0.28 |
| body, 20-40 mm | 0.00 | +1.04 | -0.04 | 0.00 |
| head, artifact | -11.88 | -7.90 | -13.52 [-15.18, -12.03] | -4.28 |

Primary: new - existing, both with the estimated mask, body artifact pixels: -2.58 HU [-3.20, -2.11] -> RECOVERED.
The new refiner with estimated masks reaches 107% (body) / 114% (head) of the existing refiner's true-mask gain.

## Prediction for step B (written 2026-11-24 after step A, before any official-case scoring of the new refiners)
Reference points: proportional transfer of the validation gain would be 1.22 x (-4.79) = -5.9 HU artifact RMSE
under the estimated mask (slope from the width arms). The existing refiner under its matched condition
(official mask) reached only -1.6 HU [-4.4, 0.8], about a quarter of proportional.

Prediction (estimated mask, mean over five base seeds):
- artifact RMSE change vs base: about -2 HU (plausible range -6 to +1), i.e. clearly better than the existing
  refiner's +3.3 HU (difference about -5 HU, better on at least 4 of 5 base seeds), but less than proportional;
- about a one-in-three chance that the case-bootstrap interval excludes 0;
- official score: about -0.02 (1.359 -> about 1.34), interval including 0;
- the six low-density cases: no clear gain;
- official-mask condition (reverse mismatch): no gain, 0 to +2 HU, worse than the existing refiner's -1.6 HU.

## Step B result (2026-11-24, 19:35; scored once; stepB_summary.csv, stepB_per_seed.csv)
The rerun reproduced the stored scores of the base models and of the existing refiner exactly in both conditions.
Change vs own base model, mean over five base seeds, 29 cases, case-bootstrap 95% intervals:

| mask condition | refiner | artifact RMSE (HU) | base seeds better | official score | base seeds better |
|---|---|---|---|---|---|
| estimated | existing | +3.28 [0.29, 7.82] | 0/5 | -0.016 [-0.054, 0.013] | 5/5 |
| estimated | mask-consistent | +3.26 [-1.10, 9.61] | 0/5 | -0.006 [-0.047, 0.025] | 3/5 |
| official | existing | -1.59 [-4.40, 0.75] | 4/5 | -0.023 [-0.060, 0.010] | 5/5 |
| official | mask-consistent | +0.58 [-2.47, 4.48] | 1/5 | -0.003 [-0.048, 0.041] | 3/5 |

Mask-consistent minus existing, estimated mask: -0.02 HU [-2.03, 2.39]; official score +0.010 [-0.005, 0.026].
Six low-density cases, estimated mask: +0.35 HU (existing +0.17). Other 23 cases: +3.30 HU (existing +3.32).

Outcome against the prediction: the prediction (about -2 HU, clearly better than the existing refiner) was WRONG.
Training the refiner with test-time-style masks restores the full gain in distribution (step A) and changes
nothing on the official cases. The refiner's own use of the mask (gate, distance, mask channel) is therefore
not the reason it fails there under estimated masks. What remains different from training in that condition is
the LI input computed from the estimated mask (which also degrades the base model, 118.5 vs 94.0 HU) and the
data themselves. Only the official-mask prediction held (no gain under the reverse mismatch).

As declared: no retraining and no further variants on the official cases.
