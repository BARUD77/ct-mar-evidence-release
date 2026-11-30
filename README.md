# How reliable is the evidence for progress in deep learning CT metal artifact reduction?

Code and derived results for the paper

> H. B. Teklesenbet, B. Tariq, Z. Aung, A. Y. Raja, A. B. Hussein, "How Reliable Is the Evidence for Progress in Deep
> Learning CT Metal Artifact Reduction? A Multi-Seed Case Study on the AAPM CT-MAR Benchmark," submitted to IEEE Access,
> 2026.

The paper audits the train/validation split of the AAPM CT-MAR training pool, builds a scan-grouped split, measures
training randomness over five seeds, and evaluates four case studies (artifact-weighted loss, model width, a near-metal
refiner, seed ensembles) and two dictionary networks on validation data, the held-out test set and the 29 official
challenge cases.

## What is in this repository

* **Code** for the data audit and grouped split, training, evaluation, the official-case scoring wrapper, and every
  analysis that produces a number, table or figure in the paper.
* **Derived results** (no image data): split assignments, per-slice and per-case results for every reported model,
  the paired statistics, and the dated pre-specification records.

## What is not in this repository

* **The AAPM CT-MAR data.** Obtain it from the challenge organizers under their terms. No image, thumbnail or model
  output derived from it is included.
* **The official evaluation code** (`aapm_evaluation/score.py`, `utils.py`). It is distributed by the challenge
  organizers; place it in `aapm_evaluation/` together with their `1_data_dicts/` to score the official cases.
* **ACDNet and OSCNet+.** We retrained ports of the official implementations
  (<https://github.com/hongwang01/ACDNet>, <https://github.com/hongwang01/OSCNet>). The upstream repositories have no
  open-source license (OSCNet: "for academic use only"), so the ports are not redistributed here. `train_acdnet.py` and
  `train_oscnetplus.py` expect them under `models/acdnet/` and `models/oscnet/`; the changes we made (keyword
  hyper-parameters, kernel initialisation loaded relative to the module, deprecated PyTorch calls replaced; network
  math unchanged) are listed in `THIRD_PARTY_NOTICES.md`.
* **Trained weights.** [Decide: release on Zenodo, or available on request.]

## Reproduce the tables from the released results (no data, no GPU)

```
pip install -r requirements.txt
python analyze_transfer.py --skip_blocks   # prediction bands, paired official-case intervals, proportional transfer
python analyze_masks.py                    # mask conditions (Table 7)
python analyze_review2.py                  # slope uncertainty, Welch, runs x cases, primary contrasts, strata
python paper_tables.py                     # writes figures/paper/tables/*.tex (Tables 1-8 and S1)
```

These regenerate `evaluation_results_transfer/` and the LaTeX tables exactly. The block-length sensitivity
(`analyze_transfer.py` without `--skip_blocks`) and `paper_figures.py` need the gzipped per-slice files: run
`gunzip -k` on the `*.csv.gz` files first.

## Full pipeline (needs the data and a GPU)

Data are expected as `.npy` images under `data_npy/` (`input/MA_image`, `GT`, `input/LI`, `input/metal_mask`),
named `training_{region}_{kind}_img{ID}_512x512x1.npy`; checkpoints under `checkpoints/`. The LI images are computed in
the image domain by `nmar_latest.py`.

| Paper section | Scripts |
|---|---|
| Data audit, grouped split (III-B) | `colab/data_audit.py`, `splits/make_thumbnails.py`, `splits/build_grouped_split.py` |
| Test-set overlap (III-C) | `splits/check_test_overlap.py` |
| Swin-UNet training, width, weighted loss (III-D to III-F) | `trainer_wandb_unclipped.py`, `artifact_loss.py`, `models/swin_unet_v2/` |
| Near-metal refiner, cross-fitting | `splits/make_crossfit_folds.py`, `refiner/collect_crops.py`, `refiner/train_refiner.py`, `models/near_metal_refiner.py` |
| Dictionary networks | `train_acdnet.py`, `train_oscnetplus.py` (need the upstream code, see above) |
| Test-set evaluation (IV-A to IV-D) | `evaluate_test_set.py`, `analyze_test_set.py`, `evaluate_capacity_decomposition.py` |
| Official cases, mask conditions (IV-E, IV-F) | `score_aapm29_all.py`, `score_aapm29_maskrule.py`, `aapm29_pipeline.py`, `calibrate_metal_mask.py` |
| Refiner with estimated masks (IV-F) | `refiner/collect_est_masks.py`, `evaluate_refiner_masks.py`, `analyze_refiner_masks*.py` |
| Leakage effect (IV-G) | `evaluate_leakage_effect.py` |
| Validation effects | `notebooks/eval_refiner.ipynb`, `notebooks/eval_loss_ablation.ipynb` |
| Statistics, tables, figures | `analyze_transfer.py`, `analyze_masks.py`, `analyze_review2.py`, `paper_tables.py`, `paper_figures.py` |

Fixed dataset settings (all models): HU window [-1024, 3072], clipped, normalized to [0, 1]; split seed 42.
Training settings, seeds and the run-to-GPU assignment: [to be added from the training logs].

## Derived results

| Folder | Content |
|---|---|
| `splits/` | grouped split v1 (`split`, scan `unit` per slice), cross-fitting halves (`_cfA`, `_cfB`), split report |
| `evaluation_results_data_audit/` | per-slice split assignment (`groups.csv`), nearest-neighbour similarities, audit summary |
| `evaluation_results_test/` | `PROTOCOL.md` (written before the test set was used), per-slice and summary results, paired statistics |
| `evaluation_results_transfer/` | official-case paired intervals, prediction bands, mask conditions, review analyses |
| `evaluation_results_leakage/` | per-slice results on the 122 slices held out by both splits and the 300 trained-on slices |
| `evaluation_results_refiner_masks/` | `PREDECLARATION.md` (plan and prediction, written before training) and results |
| `evaluation_results_refiner/`, `evaluation_results_loss_ablation/` | validation effects |
| `evaluation_results_capacity/`, `evaluation_results_metal_mask/` | error decomposition, mask-threshold calibration |
| `aapm29_eval/` | every official-case scoring of this study: per-case, per-measure scores for each model and mask condition |

The `aapm29_eval/` summaries are the complete record of the official-case scorings (more than 200 submissions).

## License

The code in this repository is released under the MIT license (`LICENSE`), except the third-party derived files listed
in `THIRD_PARTY_NOTICES.md`, which remain under their original terms.
