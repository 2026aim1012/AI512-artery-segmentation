# A Hybrid CNN-Mamba U-Net with Direction-Gated Continuous Scanning for Connected Coronary Vessel Segmentation

AI512 course project. We segment coronary arteries in X-ray angiograms from the DCA1 database. A U-Net and a
Mamba-UNet serve as baselines. Our model is a hybrid CNN-Mamba U-Net with three additions: convolutional stages at
full and half resolution, **direction-gated continuous scanning (DGCS)** inside every Mamba block, and topology-aware
training with a soft clDice loss and Siamese consistency. We trained 34 configurations under one protocol on Kaggle
and report the five best (by validation Dice) next to the two baselines.

**Main result.** These numbers are for the 30 held-out test images at threshold 0.5, with no post-processing.
The proposed model, *Hybrid-clDice*, cuts the number of disconnected pieces per predicted vessel tree from 11.5
(U-Net) and 11.7 (Mamba-UNet) to **3.1**. Every expert mask is a single piece. Hybrid-clDice also has the highest
clDice of all 34 runs (**0.881** vs 0.852 for the U-Net), Dice 0.798 vs 0.781, and HD95 11.1 vs 16.3 px. All four
improvements over the U-Net are significant (paired Wilcoxon test, Holm correction). The highest Dice, 0.805, comes
from plain Mamba-UNet trained with Siamese consistency (*MU-SC-I*), but that model still breaks the tree into about
10 pieces. A high Dice and a connected tree turn out to be partly separate goals.

---

## Contents

```
AI512-artery-segmentation/
├-- README.md                 this file
├-- train_models.ipynb        trains and evaluates every model (Kaggle, 2x Tesla T4)
├-- trained_models/           all 34 trained runs: weights, metrics, plots, logs (checkpoints in Git LFS)
|   ├-- baselines/            U-Net and Mamba-UNet
|   ├-- selected_top5/        the five models reported below (Hybrid-clDice = proposed)
|   ├-- other_runs/           the other 27 configurations
|   └-- kaggle_session_logs/  scheduler log of each Kaggle pass
├-- .github/workflows/        CI that builds the standalone desktop app for Linux, Windows and macOS
└-- interface/                app to run, inspect and compare trained models
    ├-- vessel_core.py        all logic: checkpoint loading, prediction, metrics, plots (no GUI)
    ├-- paper_models.py       network definitions (identical to the notebook's)
    ├-- paper_metrics.py      evaluation metrics (identical to the notebook's)
    ├-- app_desktop.py        desktop app (PySide6 / Qt 6)
    ├-- app_web.py            browser app (Gradio); also runs on Colab
    ├-- Interface_Colab.ipynb launches app_web.py on Google Colab
    ├-- pyproject.toml, uv.lock, .python-version, requirements.txt
    ├-- packaging/            PyInstaller build of a standalone CPU-only app (no Python needed)
    ├-- README.md             interface manual
    └-- DESIGN.md             interface design notes
```

### Trained models

All 34 trained runs are in `trained_models/`, exactly as the notebook exported them (see
[What each run exports](#what-each-run-exports)), together with each run's Kaggle training log. The five reported
models carry their name from this README as a prefix:

| Folder | Model |
|---|---|
| `baselines/unet_s42/` | U-Net |
| `baselines/mamba_unet_s42/` | Mamba-UNet |
| `selected_top5/Hybrid-clDice__proposed_cldice_s42/` | **Hybrid-clDice** (proposed) |
| `selected_top5/Hybrid-IA__proposed_aug_s42/` | Hybrid-IA |
| `selected_top5/Hybrid-600__proposed_e600_s42/` | Hybrid-600 |
| `selected_top5/Hybrid-base__mu_arch_s42/` | Hybrid-base |
| `selected_top5/MU-SC-I__mu_siam_photo_s42/` | MU-SC-I |
| `other_runs/<run>_s42/` | the other 27 runs, named as in the table of all 34 runs below |

The checkpoints (`*.pth`, 3.15 GB in total, up to 124 MB each) are stored with
[Git LFS](https://git-lfs.com). Install git-lfs and run `git lfs install` before cloning, or run `git lfs pull` in an
existing clone. Without it, the `.pth` files are small text pointers instead of weights. The notebook can also
recreate every run (see [Reproducing the experiments](#reproducing-the-experiments)).

---

## Task and data

**DCA1** (Cervantes-Sanchez et al., 2019) contains grey-scale X-ray coronary angiograms of 300x300 px, each with an
expert vessel mask. We use the 134 image/mask pairs in `DB_Angiograms_134.zip`. Vessels cover only about 5 % of the
pixels. Many branches are thin: 27 % of the vessel pixels in the training and validation masks belong to vessels at
most 3 px wide, and the median width is 5 px.

The split is fixed and identical for every run (each run writes it to `split.json`):

| Set | Images | IDs |
|---|---:|---|
| Training | 85 | 1-104 without the validation IDs |
| Validation | 19 | 4, 5, 12, 14, 15, 18, 29, 32, 36, 55, 70, 76, 82, 87, 99, and 90-93 |
| Test | 30 | 105-134, the test images of the reference work |

Each run touches the test set exactly once: after training, it scores the checkpoint with the best validation Dice.
No model, threshold or hyperparameter was chosen on test data.

**Pre-processing.** Intensities are divided by 255, and each image is zero-padded from 300x300 to 320x320 so its
size is divisible by 32. After prediction, the output is cropped back to 300x300. The Mamba models get the grey
channel repeated three times to match the RGB patch embedding of their ImageNet-pretrained weights.

**Evaluation.** All runs use a fixed threshold of 0.5 and no post-processing. Test-time augmentation (TTA: the mean
probability over the 8 rotations and mirrors) is computed for every run but reported separately. Every run computes
these per-image metrics:

| Group | Metrics |
|---|---|
| Overlap | Dice, IoU, precision, recall (sensitivity), specificity, F1, accuracy, mean class accuracy, MCC |
| Boundary | HD95 and average surface distance (ASD), in px. Border pixels use 4-connectivity, and distances are pooled over both directions |
| Topology | clDice; **pieces** = connected components of the predicted mask (8-connectivity); absolute difference to the ground-truth piece count |
| Thin vessels | recall on vessel pixels of local width ≤ 3 px and > 3 px. Width = 2·EDT - 1 on the skeleton, spread to the nearest skeleton pixel |
| Threshold-free | ROC-AUC and average precision, both per image and pooled over all test pixels |

---

## Models

### Baselines

- **U-Net** (Ronneberger et al., 2015): the original architecture. It has 4 down-sampling steps, 64 -> 1024 channels,
  dropout 0.5 at the end of the contracting path, and He-normal initialisation. It is trained from scratch.
  31.0 M parameters.
- **Mamba-UNet** (Wang et al., 2024): a U-shaped network built only from VMamba "VSS" blocks (patch size 4, embedding
  dimension 96, depths 2-2-2-2, state size 16, drop-path 0.1). The encoder starts from VMamba-Tiny ImageNet-1k
  weights, which are also mirrored into the decoder. 19.1 M parameters.

### Proposed: hybrid CNN-Mamba U-Net (`MambaUNetPlus`)

Mamba-UNet gets two architectural changes. Each one can be switched off for the ablations, and with both off the
network is exactly Mamba-UNet.

1. **Convolutional high-resolution stages.** Mamba-UNet's decoder ends at 1/4 resolution. It returns to full
   resolution through a single linear 4x4 patch-expanding layer, so a vessel 1-3 px wide must be encoded inside one
   4x4 patch. We replace that layer with a small convolutional encoder-decoder at 1/1 and 1/2 resolution, which has
   skip connections from the raw image.
2. **Direction-gated continuous scanning (DGCS).** VMamba scans in raster order (rows, columns, and both reversed), so
   the sequence jumps from the end of one row to the start of the next. DGCS uses continuous scans instead:
   horizontal and vertical snakes plus two diagonal zig-zags, each run forwards and backwards. That makes 8 scans per
   block, or the 4 snakes alone at the 1/4 stage to limit cost. A 1x1 convolution then predicts a softmax weight per
   pixel and scan direction to merge them. It is zero-initialised, so it starts as a plain average. The new scan
   directions start from the matching pretrained row and column parameters.

The hybrid has 22.7 M parameters.

### Training objective

Every run uses the Mamba-UNet code base's loss, `0.5·CE + 0.5·Dice` (soft Dice averaged over the background and
vessel classes, computed over the whole batch). Some configurations add the following terms:

| Term | Weight | Definition |
|---|---:|---|
| Soft clDice (Shit et al., 2021) | 0.5 | differentiable centreline Dice, 10 soft-skeleton iterations |
| Skeleton recall (Kirchhoff et al., 2024) | 0.5 | 1 - soft recall of the ground-truth skeleton, thickened by two 4-neighbour dilations and kept inside the mask |
| Siamese consistency (Bortsova et al., 2019) | 1.0 | each image also passes through the network as a second view T(x), where T is one of the 7 non-identity rotations or mirrors. Both views get the supervised loss, plus the MSE between the two probability maps after aligning them with T. The weight ramps up over the first 20 % of iterations. The "+ intensity" variant also changes the second view's contrast, brightness and gamma |
| Focal Tversky (Abraham & Khan, 2019) | replaces Dice | α = 0.7, β = 0.3, γ = 0.75 |

The proposed model, **Hybrid-clDice**, is the hybrid architecture trained with `0.5·CE + 0.5·Dice + 0.5·clDice +
Siamese consistency`. Everything else matches the baseline protocol.

### Training protocol

Every run uses the same settings unless its configuration changes one of them:

| Setting | Value |
|---|---|
| Optimiser | AdamW, lr 3·10⁻⁴, weight decay 0.01 (not on norms, biases or the SSM parameters A, D) |
| Schedule | 5 % linear warm-up, then poly decay (1 - it/max_it)^0.9 |
| Batch | 24. When a batch does not fit on a 16 GB T4, it is split into micro-batches with gradient accumulation |
| Budget | at most 300 epochs (1,063 iterations), validation every 5 epochs, early stopping after 50 epochs without improvement (never before epoch 100) |
| Checkpoint | best validation Dice |
| Augmentation | 50 %: random 90° rotation and flip; 25 %: random rotation in [-20°, 20°); 25 %: none |
| Precision | float16 mixed precision; the selective scan always runs in float32 |
| Seed | 42, one run per configuration |

**Selective scan.** The notebook includes its own Triton forward and backward kernels for the Mamba (S6) selective
scan, with chunked state checkpointing, so it needs no compiled `mamba_ssm` package. It uses `mamba_ssm` if that is
installed and falls back to a pure-PyTorch parallel scan otherwise. Before training, it checks the chosen backend
against a float64 reference loop, covering the output and all 7 gradients. All Kaggle runs used the Triton kernels.

---

## Experiment campaign

All 34 configurations are defined in `VARIANTS` in the notebook's code cell. Each one is a baseline plus a set of
switches:

| Group | Runs | Question it answers |
|---|---|---|
| Baselines | `unet`, `mamba_unet` | reference points |
| Proposed (original plan) | `proposed`: hybrid + DGCS + skeleton recall + Siamese | the model as first planned |
| Architecture ablation | `mu_hires`, `mu_dgcs`, `mu_snake` (continuous scan, no gate), `mu_arch` (hi-res + DGCS) | what each architectural change contributes |
| Loss ablation | `mu_skel`, `mu_siam`, `mu_loss`, `mu_cldice`, `mu_tversky`, `mu_siam_photo`, `unet_loss`, `unet_tversky` | what each loss term contributes, and whether it also helps the U-Net |
| Proposed, one setting changed | `proposed_cldice`, `proposed_aug`, `proposed_e600`, `proposed_sgd` | sensitivity of the proposed model |
| Training settings | 100 / 600 epochs, lr 10⁻³ / 10⁻⁴, batch 8, drop-path 0.3, intensity augmentation, the paper's SGD, no pretraining (Mamba-UNet and U-Net) | whether the baselines were fairly tuned |

The notebook spreads the 34 runs over three Kaggle sessions (`RUN_NUMBER` 1-3). Each session runs one queue per T4
GPU. The three sessions took 4.7, 4.3 and 5.4 h of wall-clock time.

---

## Results

### The two baselines and the five selected models

These are means over the 30 test images. "val Dice" is the validation score used for model selection. AUC is the
per-image mean.

| Model | run | val Dice | Dice | IoU | clDice | pieces | HD95 (px) | ASD (px) | precision | recall | thin recall | AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net | `unet` | 0.7616 | 0.7811 | 0.6421 | 0.8520 | 11.5 | 16.31 | 3.08 | 0.710 | 0.876 | 0.782 | 0.9913 |
| Mamba-UNet | `mamba_unet` | 0.7787 | 0.7957 | 0.6622 | 0.8563 | 11.7 | 11.58 | 2.27 | 0.774 | 0.826 | 0.713 | 0.9911 |
| **Hybrid-clDice** (proposed) | `proposed_cldice` | 0.7929 | 0.7976 | 0.6647 | 0.8808 | 3.1 | 11.15 | 2.19 | 0.750 | 0.856 | 0.790 | 0.9860 |
| Hybrid-IA | `proposed_aug` | 0.7954 | 0.7958 | 0.6624 | 0.8755 | 3.2 | 11.72 | 2.27 | 0.747 | 0.856 | 0.812 | 0.9871 |
| Hybrid-600 | `proposed_e600` | 0.7904 | 0.7976 | 0.6649 | 0.8762 | 3.3 | 12.40 | 2.33 | 0.749 | 0.859 | 0.804 | 0.9880 |
| Hybrid-base | `mu_arch` | 0.7901 | 0.8021 | 0.6709 | 0.8673 | 5.1 | 12.68 | 2.35 | 0.771 | 0.841 | 0.741 | 0.9883 |
| MU-SC-I | `mu_siam_photo` | 0.7920 | 0.8055 | 0.6756 | 0.8726 | 9.6 | 11.40 | 2.13 | 0.786 | 0.832 | 0.742 | 0.9919 |

| Name | What it is |
|---|---|
| **Hybrid-clDice** (proposed) | hybrid + soft clDice + Siamese consistency, baseline protocol |
| Hybrid-IA | hybrid + skeleton recall + Siamese, **with intensity augmentation** |
| Hybrid-600 | hybrid + skeleton recall + Siamese, **600-epoch budget** (early-stopped at 264) |
| Hybrid-base | hybrid architecture only, plain CE + Dice |
| MU-SC-I | plain Mamba-UNet + Siamese consistency whose second view also changes intensity |

### Paired tests against the baselines

These are mean differences over the 30 test images. **Bold** = significantly better and *italic* = significantly
worse (Wilcoxon signed-rank test, Holm correction over 16 measures, α = 0.05). For HD95, ASD and pieces, lower is
better. The last column counts significant wins and losses over all 16 measures.

| vs U-Net | Dice | precision | recall | HD95 | ASD | clDice | pieces | thin recall | AUC | better / worse (of 16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-UNet | **+0.015** | **+0.064** | *-0.051* | **-4.74** | **-0.81** | +0.004 | +0.2 | *-0.069* | -0.0002 | 7 / 4 |
| **Hybrid-clDice** (proposed) | **+0.017** | **+0.040** | *-0.020* | **-5.16** | **-0.89** | **+0.029** | **-8.4** | +0.008 | *-0.0053* | 10 / 4 |
| Hybrid-IA | **+0.015** | **+0.038** | -0.020 | **-4.60** | **-0.82** | **+0.024** | **-8.3** | +0.030 | *-0.0042* | 9 / 2 |
| Hybrid-600 | **+0.017** | **+0.040** | -0.017 | -3.92 | **-0.75** | **+0.024** | **-8.2** | +0.022 | -0.0033 | 9 / 1 |
| Hybrid-base | **+0.021** | **+0.062** | *-0.035* | **-3.63** | **-0.73** | **+0.015** | **-6.4** | *-0.041* | *-0.0031* | 10 / 5 |
| MU-SC-I | **+0.024** | **+0.076** | *-0.044* | **-4.92** | **-0.95** | **+0.021** | -1.9 | *-0.040* | +0.0005 | 10 / 4 |

| vs Mamba-UNet | Dice | precision | recall | HD95 | ASD | clDice | pieces | thin recall | AUC | better / worse (of 16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid-clDice** (proposed) | +0.002 | *-0.023* | **+0.031** | -0.43 | -0.08 | **+0.025** | **-8.7** | **+0.076** | *-0.0051* | 5 / 4 |
| Hybrid-IA | 0.000 | *-0.026* | **+0.031** | +0.14 | 0.00 | **+0.019** | **-8.5** | **+0.098** | *-0.0040* | 5 / 3 |
| Hybrid-600 | +0.002 | *-0.024* | **+0.033** | +0.82 | +0.06 | **+0.020** | **-8.4** | **+0.090** | -0.0031 | 6 / 2 |
| Hybrid-base | +0.006 | -0.002 | **+0.015** | +1.10 | +0.08 | +0.011 | **-6.7** | +0.027 | *-0.0029* | 4 / 1 |
| MU-SC-I | **+0.010** | **+0.012** | +0.006 | -0.18 | -0.14 | **+0.016** | -2.1 | **+0.029** | **+0.0008** | 9 / 0 |

Against the U-Net, every selected model is significantly better in Dice, IoU, precision, ASD, specificity, clDice and
accuracy. The four hybrids also cut the number of pieces significantly. Hybrid-clDice has fewer pieces than the U-Net
on all 30 test images. Against Mamba-UNet, the hybrids keep the same Dice but connect the tree, with 6.7-8.7 fewer
pieces per image. The three hybrids trained with topology losses also gain clDice (+0.02) and thin-vessel recall
(+0.08 to +0.10), at the cost of about 0.025 precision.

### Where the pieces come from

A piece either touches the true vessel tree (a fragment of a real vessel) or touches no true vessel pixel at all
(a false island).

| Model | pieces touching a vessel | false islands | total pieces |
|---|---:|---:|---:|
| U-Net | 4.5 | 7.0 | 11.5 |
| Mamba-UNet | 5.6 | 6.1 | 11.7 |
| **Hybrid-clDice** (proposed) | 2.0 | 1.0 | 3.1 |
| Hybrid-IA | 1.9 | 1.3 | 3.2 |
| Hybrid-600 | 1.9 | 1.4 | 3.3 |
| Hybrid-base | 2.6 | 2.5 | 5.1 |
| MU-SC-I | 4.5 | 5.1 | 9.6 |

The U-Net mostly over-segments: it produces 7 false islands per image, and its precision is 0.710. Mamba-UNet breaks
real vessels into the most fragments (5.6 per image) and has almost as many false islands. The hybrids reduce both
kinds of piece.

### What each ingredient does (ablations)

Each comparison below is between two runs on the 30 test images, with one seed per run.

- **Convolutional high-resolution stages** are the architectural change with the largest effect on structure. `mu_hires` vs Mamba-UNet:
  pieces drop from 11.7 to 5.9, false islands from 6.1 to 1.9, and precision rises by 0.022.
- **DGCS on its own gives no measurable gain.** `mu_dgcs` vs Mamba-UNet: Dice -0.002, 0.8 more pieces. Continuous
  scans without the gate (`mu_snake`) change nothing either. On top of the conv stages (`mu_arch` vs `mu_hires`),
  DGCS shifts the model towards recall: recall +0.035, thin recall +0.045, precision -0.024. With one seed per run,
  we do not claim DGCS as a proven improvement.
- **Topology losses** recover thin vessels and connect the tree. Soft clDice (`mu_cldice`): clDice +0.022,
  6.9 fewer pieces, thin recall +0.083. Skeleton recall (`mu_skel`) is more aggressive: thin recall +0.117, but
  precision -0.051. clDice also penalises predicted centrelines outside the vessel, which is why it costs less
  precision.
- **Siamese consistency** is a cheap regulariser that mainly removes view-dependent false positives (`mu_siam`:
  precision +0.026). If the second view also changes intensity (`mu_siam_photo`), it beats plain intensity
  augmentation (`mu_aug`) by +0.007 Dice.
- **Rebalancing the original proposed model.** The original `proposed` (hybrid + skeleton recall + Siamese) over-segments
  (precision 0.712). Three changes each raise its precision by 0.035-0.038 and its Dice by 0.007-0.009, while keeping
  about 3 pieces: clDice instead of skeleton recall, intensity augmentation, or a 600-epoch budget, which keeps the
  learning rate higher for longer.
- **Pretraining matters most for the Mamba models.** Mamba-UNet trained from random weights (`mamba_unet_scratch`)
  falls to Dice 0.763 with 24.8 pieces, which is worse than the U-Net.
- **The baselines were not under-tuned.** A longer budget, intensity augmentation, a higher learning rate or the
  paper's SGD does not lift the U-Net above Dice 0.790. Only batch 8 brings it to 0.797. SGD is clearly worse than
  AdamW for all three architectures.

### Cost

All costs were measured on one Tesla T4 with mixed precision. Inference time is for one 320x320 image at batch 1.

| Model | params | training time | epochs trained (best) | peak train memory | inference / image | Dice with TTA |
|---|---:|---:|---:|---:|---:|---:|
| U-Net | 31.0 M | 16 min | 269 (218) | 6.1 GB | 17.5 ms | 0.7870 |
| Mamba-UNet | 19.1 M | 45 min | 147 (97) | 9.6 GB | 38.2 ms | 0.8112 |
| **Hybrid-clDice** (proposed) | 22.7 M | 98 min | 224 (173) | 11.7 GB | 54.9 ms | 0.8079 |
| Hybrid-IA | 22.7 M | 109 min | 254 (203) | 11.4 GB | 53.6 ms | 0.8086 |
| Hybrid-600 | 22.7 M | 119 min | 264 (214) | 11.4 GB | 59.6 ms | 0.8087 |
| Hybrid-base | 22.7 M | 73 min | 168 (117) | 11.3 GB | 55.1 ms | 0.8137 |
| MU-SC-I | 19.1 M | 53 min | 168 (117) | 9.6 GB | 40.5 ms | 0.8141 |

The hybrids cost about 3x the U-Net's inference time and 4.5-7.5x its training time. The selective scan is sequential,
and DGCS doubles the number of scans per block (8 instead of 4). TTA adds about +0.01 Dice (0.006-0.016) to every
model.

### Comparison with published DCA1 results

These are on the same 30 test images. The published values are from Cervantes-Sanchez et al. (2019).

| Method | Accuracy | Sensitivity | Specificity | Precision | Dice |
|---|---:|---:|---:|---:|---:|
| Multiscale filters + MLP | 0.970 | 0.636 | 0.988 | 0.743 | 0.686 |
| Matched filter + entropy threshold | 0.967 | 0.680 | 0.983 | 0.680 | 0.680 |
| U-Net, patch-based | 0.965 | 0.422 | 0.994 | 0.797 | 0.552 |
| U-Net (ours) | 0.974 | 0.876 | 0.980 | 0.710 | 0.781 |
| **Hybrid-clDice (ours)** | 0.977 | 0.856 | 0.984 | 0.750 | 0.798 |
| MU-SC-I (ours) | 0.979 | 0.832 | 0.987 | 0.786 | 0.805 |

All our models are well above the published Dice scores, mostly because of much higher sensitivity. The published
methods keep a slightly higher specificity. The training protocols differ (for example, the published U-Net works on
32x32 patches), so this comparison is only indicative.

<details>
<summary><b>All 34 runs</b>, sorted by validation Dice (click)</summary>

| # | run | configuration | group | params | val Dice | test Dice | clDice | pieces | HD95 | precision | recall | thin recall | train |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `proposed_aug` | Proposed + intensity aug. | proposed, one setting changed | 22.7 M | 0.7954 | 0.7958 | 0.8755 | 3.2 | 11.72 | 0.747 | 0.856 | 0.812 | 109 min |
| 2 | `proposed_cldice` | Proposed, clDice instead of skel | proposed, one setting changed | 22.7 M | 0.7929 | 0.7976 | 0.8808 | 3.1 | 11.15 | 0.750 | 0.856 | 0.790 | 98 min |
| 3 | `mu_siam_photo` | Mamba-UNet + siam (+ intensity) | loss ablation | 19.1 M | 0.7920 | 0.8055 | 0.8726 | 9.6 | 11.40 | 0.786 | 0.832 | 0.742 | 53 min |
| 4 | `proposed_e600` | Proposed, 600 epochs | proposed, one setting changed | 22.7 M | 0.7904 | 0.7976 | 0.8762 | 3.3 | 12.40 | 0.749 | 0.859 | 0.804 | 119 min |
| 5 | `mu_arch` | Mamba-UNet + hi-res + DGCS | architecture ablation | 22.7 M | 0.7901 | 0.8021 | 0.8673 | 5.1 | 12.68 | 0.771 | 0.841 | 0.741 | 73 min |
| 6 | `proposed` | Proposed (hybrid CNN-Mamba + DGCS + skel + siam) | proposed (original plan) | 22.7 M | 0.7887 | 0.7891 | 0.8766 | 3.3 | 12.82 | 0.712 | 0.890 | 0.847 | 73 min |
| 7 | `mu_bs8` | Mamba-UNet, batch 8 | training setting | 19.1 M | 0.7885 | 0.8026 | 0.8705 | 8.3 | 10.44 | 0.780 | 0.832 | 0.734 | 38 min |
| 8 | `mu_tversky` | Mamba-UNet, focal Tversky | loss ablation | 19.1 M | 0.7872 | 0.7978 | 0.8678 | 8.9 | 12.03 | 0.743 | 0.869 | 0.796 | 36 min |
| 9 | `mu_dp03` | Mamba-UNet, stochastic depth 0.3 | training setting | 19.1 M | 0.7869 | 0.7991 | 0.8640 | 10.2 | 11.19 | 0.783 | 0.822 | 0.708 | 57 min |
| 10 | `mu_siam` | Mamba-UNet + siam | loss ablation | 19.1 M | 0.7868 | 0.8024 | 0.8634 | 10.7 | 12.05 | 0.799 | 0.811 | 0.695 | 46 min |
| 11 | `mu_loss` | Mamba-UNet + skel + siam | loss ablation | 19.1 M | 0.7856 | 0.7892 | 0.8679 | 4.6 | 12.62 | 0.731 | 0.864 | 0.817 | 66 min |
| 12 | `mu_cldice` | Mamba-UNet + clDice | loss ablation | 19.1 M | 0.7847 | 0.7966 | 0.8785 | 4.9 | 12.85 | 0.746 | 0.859 | 0.796 | 39 min |
| 13 | `mu_lr1e3` | Mamba-UNet, lr 1e-3 | training setting | 19.1 M | 0.7838 | 0.8001 | 0.8621 | 8.4 | 13.67 | 0.772 | 0.835 | 0.739 | 43 min |
| 14 | `mu_aug` | Mamba-UNet + intensity aug. | training setting | 19.1 M | 0.7834 | 0.7984 | 0.8643 | 10.4 | 10.28 | 0.778 | 0.826 | 0.734 | 44 min |
| 15 | `mu_hires` | Mamba-UNet + conv hi-res stages | architecture ablation | 19.2 M | 0.7816 | 0.7974 | 0.8686 | 5.9 | 11.43 | 0.795 | 0.806 | 0.695 | 37 min |
| 16 | `mu_snake` | Mamba-UNet + continuous scan (no gate) | architecture ablation | 22.6 M | 0.7808 | 0.7957 | 0.8576 | 12.7 | 11.03 | 0.774 | 0.825 | 0.702 | 50 min |
| 17 | `mu_skel` | Mamba-UNet + skel | loss ablation | 19.1 M | 0.7805 | 0.7879 | 0.8643 | 6.5 | 14.01 | 0.722 | 0.873 | 0.831 | 48 min |
| 18 | `mamba_unet_e600` | Mamba-UNet, 600 epochs | training setting | 19.1 M | 0.7797 | 0.7959 | 0.8616 | 13.1 | 10.43 | 0.762 | 0.840 | 0.728 | 37 min |
| 19 | `mamba_unet` | Mamba-UNet | baseline | 19.1 M | 0.7787 | 0.7957 | 0.8563 | 11.7 | 11.58 | 0.774 | 0.826 | 0.713 | 45 min |
| 20 | `mamba_unet_e100` | Mamba-UNet, 100 epochs | training setting | 19.1 M | 0.7785 | 0.7952 | 0.8603 | 12.8 | 12.19 | 0.771 | 0.826 | 0.726 | 30 min |
| 21 | `mu_lr1e4` | Mamba-UNet, lr 1e-4 | training setting | 19.1 M | 0.7781 | 0.7931 | 0.8548 | 16.2 | 10.73 | 0.768 | 0.826 | 0.701 | 49 min |
| 22 | `mu_dgcs` | Mamba-UNet + DGCS | architecture ablation | 22.6 M | 0.7759 | 0.7942 | 0.8545 | 12.5 | 11.36 | 0.789 | 0.804 | 0.691 | 61 min |
| 23 | `unet_bs8` | U-Net, batch 8 | training setting | 31.0 M | 0.7729 | 0.7973 | 0.8635 | 6.4 | 14.83 | 0.762 | 0.844 | 0.743 | 14 min |
| 24 | `unet_lr1e3` | U-Net, lr 1e-3 | training setting | 31.0 M | 0.7705 | 0.7892 | 0.8513 | 11.0 | 22.57 | 0.733 | 0.863 | 0.779 | 14 min |
| 25 | `unet_e600` | U-Net, 600 epochs | training setting | 31.0 M | 0.7676 | 0.7804 | 0.8486 | 10.4 | 20.37 | 0.709 | 0.879 | 0.797 | 21 min |
| 26 | `unet_aug` | U-Net + intensity aug. | training setting | 31.0 M | 0.7648 | 0.7864 | 0.8552 | 10.6 | 16.15 | 0.726 | 0.865 | 0.752 | 16 min |
| 27 | `unet` | U-Net | baseline | 31.0 M | 0.7616 | 0.7811 | 0.8520 | 11.5 | 16.31 | 0.710 | 0.876 | 0.782 | 16 min |
| 28 | `unet_tversky` | U-Net, focal Tversky | loss ablation | 31.0 M | 0.7534 | 0.7766 | 0.8511 | 10.5 | 17.71 | 0.703 | 0.879 | 0.784 | 17 min |
| 29 | `proposed_sgd` | Proposed [paper SGD] | proposed, one setting changed | 22.7 M | 0.7529 | 0.7643 | 0.8443 | 10.1 | 17.95 | 0.669 | 0.901 | 0.849 | 74 min |
| 30 | `mamba_unet_scratch` | Mamba-UNet, no pretraining | training setting | 19.1 M | 0.7497 | 0.7627 | 0.8098 | 24.8 | 20.61 | 0.709 | 0.836 | 0.712 | 49 min |
| 31 | `mamba_unet_sgd` | Mamba-UNet [paper SGD] | training setting | 19.1 M | 0.7469 | 0.7728 | 0.8287 | 21.6 | 14.40 | 0.743 | 0.813 | 0.652 | 92 min |
| 32 | `unet_loss` | U-Net + skel + siam | loss ablation | 31.0 M | 0.7338 | 0.7491 | 0.8320 | 10.7 | 23.47 | 0.633 | 0.928 | 0.894 | 16 min |
| 33 | `unet_sgd` | U-Net [paper SGD] | training setting | 31.0 M | 0.6783 | 0.7177 | 0.7764 | 27.0 | 32.62 | 0.641 | 0.845 | 0.740 | 16 min |
| 34 | `unet_e100` | U-Net, 100 epochs | training setting | 31.0 M | 0.6641 | 0.7177 | 0.7749 | 25.0 | 28.41 | 0.683 | 0.790 | 0.626 | 5 min |

</details>

---

## Model selection

1. **Candidates.** The 32 runs other than the two baselines.
2. **Criterion: validation Dice.** We kept the five highest. The test set played no part in the choice. Over all 34
   runs, validation and test Dice agree well (Spearman ρ = 0.83), so selecting on validation is reasonable.
3. **The proposed model** is the run with the highest validation Dice among those trained exactly like the baselines
   (same augmentation, 300-epoch budget, batch 24, AdamW 3·10⁻⁴). That is Hybrid-clDice. Hybrid-IA has a slightly
   higher validation Dice (0.7954 vs 0.7929), but it uses intensity augmentation that the U-Net did not get. Hybrid-600
   uses a different budget. MU-SC-I is not a hybrid model.

The five selected models lie within 0.0053 of each other in validation Dice and within 0.01 in test Dice. With one
seed and 30 test images, **we do not rank them against each other on Dice**. What separates them is the kind of
error: the hybrids give connected trees, and MU-SC-I gives the best overlap and precision.

## Limitations

- **One seed per configuration, 30 test images.** Small differences, especially among the top five, are within
  seed-to-seed noise.
- **Near-duplicate frames.** DCA1 includes consecutive frames from the same angiographic sequences, and some test
  images closely resemble training images. Absolute scores are therefore likely optimistic.
- **Recall and AUC.** Every model that removes the U-Net's false positives also loses some recall and thick-vessel
  recall. The hybrids also have a slightly lower per-image AUC and AP (0.986-0.988 vs 0.991). Their probabilities are
  more all-or-nothing along the predicted tree, so ranking pixels by probability works slightly less well even though
  the mask at 0.5 is better. The pooled AUC is still 0.984-0.992 for all seven models.
- **Cost.** The hybrids are about 3x slower at inference than the U-Net.
- **Annotation.** On some images (for example, test image 114), the model marks thin branches that follow dark,
  vessel-like paths but are missing from the expert mask. Without a second annotator, we cannot tell how much of that
  "error" is missing annotation.

---

## Reproducing the experiments

### On Kaggle (as used for all reported results)

1. Import `train_models.ipynb` into Kaggle, set **Accelerator -> GPU T4 x2**, and turn **Internet** on. The notebook
   downloads DCA1 from the authors' site and the VMamba-Tiny weights from GitHub. Alternatively, attach DCA1 as a
   Kaggle dataset: it is found automatically under `/kaggle/input`.
2. Set `RUN_NUMBER = 1` and choose **Save Version -> Save & Run All (Commit)**. The session runs unattended.
3. Repeat with `RUN_NUMBER = 2` and `3`. Each pass takes about 4-5.5 h.
4. Download the results from the notebook's **Output** tab: one `<run>_s42.zip` per run, plus `logs/`.

| Pass | GPU 0 | GPU 1 |
|---|---|---|
| 1 | `unet`, `mu_skel`, `mamba_unet_e600`, `mu_siam_photo`, `proposed_e600` | `mamba_unet`, `mu_arch`, `mu_aug`, `proposed_cldice`, `unet_tversky` |
| 2 | `proposed`, `unet_e600`, `mu_dp03`, `mu_tversky`, `mu_snake` | `unet_loss`, `mu_siam`, `unet_e100`, `mu_lr1e3`, `mamba_unet_sgd`, `unet_aug`, `unet_sgd`, `unet_bs8` |
| 3 | `mu_hires`, `mu_loss`, `mu_bs8`, `mu_cldice`, `proposed_sgd` | `mu_dgcs`, `mamba_unet_e100`, `mu_lr1e4`, `mamba_unet_scratch`, `unet_lr1e3`, `proposed_aug` |

The scheduler skips runs whose zip already exists, retries a failed run once at the end of its queue, kills a run
whose log stays silent for 30 min, and won't start a run with less than 1.5 h left before Kaggle's 12-hour session
limit. Every run
can also resume from its last checkpoint. To re-run selected configurations only, replace the plan in the
configuration cell, for example `GPU_JOBS = {0: ["proposed_cldice"]}`.

### A single configuration, anywhere with a GPU

The notebook's large code cell writes the whole pipeline to `dca1_experiment.py`. It reads its settings from
environment variables:

```bash
MPLBACKEND=Agg \
DCA1_VARIANT=proposed_cldice \
DCA1_DATA_DIR=/path/to/DB_Angiograms_134 \
python dca1_experiment.py
```

`MPLBACKEND=Agg` saves the figures without opening windows. `DCA1_VARIANT` takes any key of `VARIANTS`.

Without `DCA1_DATA_DIR`, the script searches nearby folders and finally downloads the dataset. Outputs go to
`dca1_work/runs/<run>/` and `dca1_work/<run>.zip`, or to `DCA1_WORK_DIR` if that is set. It needs PyTorch with CUDA,
Triton, NumPy, pandas, SciPy, scikit-image, scikit-learn, Matplotlib and Pillow. The Triton scan needs compute
capability ≥ 7.0 (T4, L4, A100…). On older GPUs such as the P100, the script stops with an explanation unless
`SCAN_BACKEND = "torch"` is set, which is about 70x slower. The notebook also runs on Colab with one GPU and keeps
its state on Google Drive.

### What each run exports

| File | Content |
|---|---|
| `<run>_best.pth` | `state_dict` of the epoch with the best validation Dice |
| `<run>_meta.json` | configuration, network class and arguments, protocol, training history, timings, memory, test means |
| `<run>_test_metrics.csv`, `<run>_test_metrics_tta.csv` | every metric for each of the 30 test images, without and with TTA |
| `<run>_test_probs.npz` | test probability maps (plain and TTA), images and expert masks |
| `<run>_history.csv`, `<run>_curves.png` | training loss and validation Dice every 5 epochs |
| `<run>_examples.png` | the worst, lower-quartile, median and best test images, with error maps |
| `split.json` | the 85 / 19 / 30 split |
| `<run>.log` | the run's full training log (written to `logs/` by the notebook; stored next to the run in `trained_models/`) |

---

## Interface

The interface opens trained models, runs them on any angiogram, and compares them. Both front-ends call the same
functions in `vessel_core.py`, so the desktop and browser apps always show the same numbers. The network and metric
code in `paper_models.py` and `paper_metrics.py` matches the notebook definition for definition. A Dice score shown
in the app is therefore computed exactly as in the results above.

It accepts a run folder such as those in `trained_models/`, a folder of runs (searched recursively), a run zip as
exported by the notebook, or a bare `<run>_best.pth`. It rebuilds the network from `<run>_meta.json`, or recognises
it from the weights. Models are listed under their configuration label; for example, Hybrid-clDice appears as
*"Proposed, clDice instead of skel"*. To open the two baselines and the five reported models:

```bash
cd interface
uv run app_desktop.py ../trained_models/baselines ../trained_models/selected_top5
```

Pass `../trained_models` instead to open all 34 runs.

The first `uv run` installs the environment from `uv.lock`. With pip instead:

```bash
pip install -r interface/requirements.txt
```

```bash
python interface/app_web.py trained_models/baselines trained_models/selected_top5
```

But using pip directly is not recommended, uv simply makes life much easier.

The browser app opens at http://127.0.0.1:7860. For Colab, use `interface/Interface_Colab.ipynb`.

The app has four tabs:

- **Models**: add and remove models, and see their network, parameter count and saved results.
- **Segment**: shows the probability map, mask, error map and every metric for one model and one image. TTA and the
  threshold are adjustable.
- **Compare on this image**: several models side by side, with a metric table and a disagreement map between any two
  of them.
- **Test-set results**: the saved per-image results of every loaded run, with mean ± std tables, the published
  values, paired Wilcoxon-Holm tests, box plots and training curves.

**Standalone desktop app.** The *Build desktop viewer* GitHub Actions workflow
(`.github/workflows/build-viewer.yml`) builds a self-contained app that needs no Python, for Linux, Windows and
macOS (Apple Silicon). It runs on every push to `main` that changes `interface/`, or by hand from the **Actions**
tab. Each build is smoke-tested, and the three archives can be downloaded from the run's **Artifacts**.

 `interface/README.md`
covers the standalone build, drag and drop, zoom and the other features.

---

## References

- F. Cervantes-Sanchez, I. Cruz-Aceves, A. Hernandez-Aguirre, M. A. Hernandez-Gonzalez, S. E. Solorio-Meza.
  *Automatic Segmentation of Coronary Arteries in X-ray Angiograms using Multiscale Analysis and Artificial Neural
  Networks.* Applied Sciences 9(24):5507, 2019. (DCA1)
- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- Z. Wang, J.-Q. Zheng, Y. Zhang, G. Cui, L. Li. *Mamba-UNet: UNet-Like Pure Visual Mamba for Medical Image
  Segmentation.* arXiv:2402.05079, 2024.
- Y. Liu et al. *VMamba: Visual State Space Model.* arXiv:2401.10166, 2024.
- A. Gu, T. Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* arXiv:2312.00752, 2023.
- S. Shit et al. *clDice: A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation.* CVPR 2021.
- Y. Kirchhoff et al. *Skeleton Recall Loss for Connectivity Conserving and Resource Efficient Segmentation of Thin
  Tubular Structures.* ECCV 2024.
- G. Bortsova, F. Dubost, L. Hogeweg, I. Katramados, M. de Bruijne. *Semi-Supervised Medical Image Segmentation via
  Learning Consistency under Transformations.* MICCAI 2019.
- N. Abraham, N. M. Khan. *A Novel Focal Tversky Loss Function with Improved Attention U-Net for Lesion
  Segmentation.* ISBI 2019.
