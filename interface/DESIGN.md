# Interface design: DCA1 vessel segmentation viewer

## Goal
A small program that lets us
1. **open any trained model**, from any folder (checkpoint, run zip, TorchScript),
2. **give it an angiogram file** (and, if we have it, the ground-truth mask),
3. **see the result** (probability map, binary mask, error map) and save it,
4. **compare models** in the ways the brief asks for (metrics, error maps,
   paired tests, distributions, training curves, efficiency).

It must run **on our laptops** (desktop window) and **on Google Colab**
(where there is no screen, only a browser).

## One core and two front-ends
```
interface/
├── vessel_core.py         all the real work, no GUI code at all
│                          (model classes, loading any checkpoint, prediction, metrics, plots)
├── paper_models.py        the networks of paper_baselines/04 (generated from the notebook)
├── paper_metrics.py       the notebooks' shared metric cell (generated from the notebook)
├── app_desktop.py         desktop window (PySide6 = Qt 6, LGPL, open source)
├── app_web.py             browser app (Gradio, Apache-2.0); also used on Colab
├── Interface_Colab.ipynb  4 cells: get the files, install, launch app_web
├── requirements.txt
└── packaging/             standalone desktop app (PyInstaller, CPU-only PyTorch): build.py, the .spec,
                           and its own small uv environment (pyproject.toml + uv.lock)
```
Both front-ends call **the same functions** in `vessel_core.py`, so the numbers
are identical whichever one we use. The GUI files only build widgets and
display what the core returns.

Why these libraries:
- **PySide6** is the official Qt 6 binding for Python and is LGPL (PyQt6 is GPL).
- **Gradio** runs in a normal browser *and* inside a Colab notebook, with very
  little code. Qt cannot open a window on Colab, so a web UI is needed there.
- Everything else (PyTorch, NumPy, SciPy, scikit-image, scikit-learn, pandas,
  Matplotlib, Pillow) is what the notebook already uses.

## Where the code comes from
- The first notebook's model classes (`DoubleConv`, `UNet`, `MambaCore`, `VSSBlock8`, `VSSStage`,
  `GatedDecoderStage`, `HybridUNet`, `ScanAdapter`, `HybridUNetV2`) are in `vessel_core.py`,
  **copied from that notebook** without changes, so its checkpoints load
  exactly. The only difference is that `MambaCore.selective_scan` is the
  parallel scan directly (the notebook swapped it in later; same output).
- The paper notebooks' classes (`RonnebergerUNet`, `MambaUNet`, `MambaUNetPlus` with the selective scan)
  are in `paper_models.py`, and the metrics (`image_metrics`, `cl_dice`, `surface_distances`, ...) in
  `paper_metrics.py`. Both files are **generated from the cells of `04_experiments.ipynb`**, so the
  checkpoints load exactly and a Dice shown in the app is computed the same way as a Dice in the report
  (`03_compare_models.ipynb` uses the same metric cell).
- Pre-processing is the notebook's: grey-scale, divide by 255, zero-pad to
  320×320 (10 px each side for a 300×300 image), crop back after prediction,
  threshold 0.5.

## The model list (nothing hard-coded)
The list starts empty, or with whatever is given on the command line (or in the `DCA1_MODELS`
environment variable). The user adds files, run zips or folders at any time. Each file becomes one entry: name →
how to build it, the checkpoint, and the per-image test CSV / `_meta.json` found **next to it**
(`<run>_best.pth` ↔ `<run>_test_metrics.csv`, `<run>_meta.json`). Loaded networks are kept in memory,
so switching back and forth is instant.

How a file becomes a network (`read_checkpoint`), in this order:
1. **TorchScript** file: runs as it is.
2. **Whole pickled model**: only if the user ticks *Trust pickled files* (unpickling can run code).
3. **state_dict** (plain, or under `state_dict` / `model` / ... inside a dict). The network is named in
   the checkpoint itself (`model_class` + `model_kwargs`), or in the run's `_meta.json` (every run of the
   paper notebooks has one). Otherwise it is **recognised from the parameter names and shapes**: Mamba-UNet
   and our variants (scan directions, gate and the convolutional high-resolution stages are read from the weights), the paper U-Net, and
   the first notebook's U-Net / Hybrid / Hybrid V2. A candidate is accepted only if every parameter name and
   shape matches.

The output is turned into a vessel probability the same way for every model: 1 channel → sigmoid,
2+ channels → softmax with class 0 = background. TTA (a checkbox) averages the 8 rotations/mirrors, as in the notebooks.

| Name shown | Network | From |
|---|---|---|
| U-Net, Hybrid, U-Net + clDice loss, Hybrid + clDice loss, U-Net + conn-loss, Hybrid V2 | the first notebook's classes | `../dca1_all` (names kept from its report) |
| the run's label, e.g. "Mamba-UNet", "Proposed (…)" | `RonnebergerUNet`, `MambaUNet`, `MambaUNetPlus` | any run zip / folder of `paper_baselines/` |
| the file name | as stored | any TorchScript / pickled model |

## The screens (same three tabs in both apps)

### Tab 1: Segment
```
┌ controls ──────────────┐ ┌ results ────────────────────────────────────┐
│ Model      [  any   ▾] │ │  Input    │ Probability │ Mask  │ Error map │
│ Image      [Open…]     │ │           │             │       │ (if GT)   │
│ GT mask    [Open…]     │ ├─────────────────────────────────────────────┤
│  (auto-found *_gt.pgm) │ │ Metric table: Dice, IoU, clDice, HD95, CC,  │
│ Threshold  ──●── 0.50  │ │ thin/thick recall, AUC, AP, time (ms) …     │
│ [ ] TTA (8 rot./mirror)│ └─────────────────────────────────────────────┘
│ [ Run ]  [ Save mask ] │
└────────────────────────┘
```
Without a GT mask, only the input, probability map and mask are shown, plus
the time and the vessel fraction.

### Tab 2: Compare on one image
- Tick any number of models, press **Compare**.
- A grid with one panel per model: the error map (white = correct, red = false
  positive, blue = missed) if a GT mask is given, otherwise the mask.
- A table, one row per model, with the best value of each column marked.
- **Disagreement map** for two chosen models A and B: white = both say vessel,
  green = only A, magenta = only B, plus how much the two masks agree (Dice
  between A and B). This works even without a GT mask.

### Tab 0: Models
Add model file(s) / Add folder (desktop: file dialogs; browser: upload, or a path on the machine running the
app), Remove, and a table of what is loaded: network, parameters, how it was loaded, whether saved test
results were found, and the file.

### Tab 3: Test-set results (the saved notebook results, no GPU needed)
Reads the per-image CSVs saved next to each loaded checkpoint for the 30 test images.
- **Summary**: mean ± std for every metric, one column per ticked model, plus
  the efficiency rows (parameters, training time, memory, inference time).
- **Published values**: our models next to Table 1 of the brief.
- **Paired test A vs B**: mean difference, Wilcoxon p, Holm-corrected p and
  "A better on k/30" for every metric, plus a per-image scatter plot (A vs B).
- **Distribution**: box plot of one chosen metric for every ticked model.
- **Training curves**: validation Dice during training (runs that saved a `_meta.json`): per epoch for the first
  notebook and for `04`/`05` (19 validation images), per iteration (top axis) for `01`/`02`.

## Style
Light background, one accent colour, rounded group boxes, images shown at
their real 300×300 size. No custom widgets, no threads, no classes beyond the
main window: a student should be able to read either app top to bottom.
