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
* **Trained weights.** Not included because of their size (about 30 networks, 16–200 MB each, about 2.5 GB in total);
  they are available from the corresponding author on request. The per-case and per-slice results of
  every network are included, so every reported number can be checked without them.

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

## Training settings

All networks were trained in fp32 (no mixed precision). Data paths below are placeholders.

**Swin-UNets** (base, width, loss case studies; NVIDIA A100 40/80 GB on Google Colab: at batch 16 in fp32 they need
about 33–35 GB). Common flags:

```
python trainer_wandb_unclipped.py --input_mode ma_li \
  --ma_dir data_npy/input/MA_image --gt_dir data_npy/GT --li_dir data_npy/input/LI \
  --mask_dir data_npy/input/metal_mask --metal_mask_on_gt \
  --batch_size 16 --num_workers 4 --epochs 100 --learning_rate 2e-4 --warmup_epochs 5 --min_lr_ratio 0.01 \
  --monitor_metric ssim --ssim_loss_weight 0 --early_stop_patience 0 \
  --split_file splits/grouped_split_v1.csv  <run-specific flags>
```

| Runs | Run-specific flags | Checkpoint used |
|---|---|---|
| Base, C = 96, seeds 1–5 | `--model swinunet_v2 --model_cfg models/swin_unet_v2/config.yaml --seed {1..5}` | best validation SSIM |
| C = 48, seeds 1–3 | `--model swinunet_v2 --model_cfg models/swin_unet_v2/config_e48.yaml --seed {1..3}` | best validation SSIM |
| C = 72, seeds 1–2 | `--model swinunet_v2 --model_cfg models/swin_unet_v2/config_e72.yaml --seed {1,2}` | best validation SSIM |
| C = 126, seeds 1–3 | `--model swin_wide --model_cfg models/swin_unet_dual/config_wide.yaml --seed {1..3}` | best validation SSIM |
| Artifact-weighted loss, seeds 1–3 | base flags + `--artifact_weight 4 --seed {1..3}` | best validation SSIM |
| Weighted + low-pass loss, seed 1 | base flags + `--artifact_weight 4 --artifact_lp_weight 1 --seed 1` | best validation SSIM |
| Cross-fitting half models A, B | base flags with `--split_file splits/grouped_split_v1_cfA.csv` (or `_cfB`) `--seed 1 --debug_max_val_samples 1400` | last epoch (100) |

**ACDNet and OSCNet+** (need the upstream code, see above; seeds 42 and 43 each; NVIDIA A100 on Google Colab, the two
seed-43 runs were resumed on an NVIDIA L4 from their last epoch with the exact optimizer, scheduler and data-stream
state):

```
python train_acdnet.py --ma_dir ... --gt_dir ... --li_dir ... --mask_dir ... --metal_mask_on_gt \
  --split_file splits/grouped_split_v1.csv --batch_slices 32 --patches_per_slice 1 --seed {42,43}
python train_oscnetplus.py  <same flags>
```

Defaults used: 64 × 64 patches, 800 iterations per epoch, 300 epochs, learning rate 2e-4 halved at fixed milestones
(ACDNet 50/100/150/200, OSCNet+ 30/60/90/120/150/180), checkpoint with the best SSIM on a fixed 300-slice validation
subset evaluated every 5 epochs.

**Near-metal refiners** (NVIDIA GeForce RTX 4080 Laptop GPU, 12 GB):

```
python refiner/collect_crops.py --mode oof --ckpt_A <cross-fit A last.pt> --ckpt_B <cross-fit B last.pt>
python refiner/collect_crops.py --mode val --ckpt_full <base seed 1 checkpoint>
python refiner/train_refiner.py --train_dir data_npy/refiner_crops/oof --val_dir data_npy/refiner_crops/val \
  --seed {1,2,3} --out refiner_runs/refiner_oof_s{1,2,3}.pt
```

Defaults used: 128 × 128 crops within 20 mm of metal, batch 32, 30 epochs, AdamW learning rate 3e-4, last epoch kept.
The in-sample refiner uses crops from `--mode insample`; the refiners trained with estimated masks add
`--est_dir data_npy/refiner_crops/oof_est --val_est_dir data_npy/refiner_crops/val_est` (crops from
`refiner/collect_est_masks.py`).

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
