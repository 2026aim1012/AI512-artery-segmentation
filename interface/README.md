# Model viewer for the DCA1 segmentation project

Open **any** trained model, give it an angiogram, see and save the mask, and compare models.
Nothing is hard-coded: add checkpoints, run zips or whole folders from anywhere, in the app or on the
command line. The design is explained in [DESIGN.md](DESIGN.md).

| File | What it is |
|---|---|
| `vessel_core.py` | all the work: loading any checkpoint, prediction, metrics, plots (no GUI) |
| `paper_models.py` | the networks of `paper_baselines/04_experiments.ipynb` (U-Net, Mamba-UNet, our Mamba-UNet changes); generated from the notebook, do not edit |
| `paper_metrics.py` | the metric cell shared by the notebooks, so a Dice here equals a Dice in the report; generated, do not edit |
| `app_desktop.py` | desktop window, PySide6 (Qt 6) |
| `app_web.py` | the same app in the browser, Gradio; also used on Colab |
| `Interface_Colab.ipynb` | runs `app_web.py` on Google Colab |
| `pyproject.toml`, `uv.lock`, `.python-version` | uv project for the desktop app |
| `requirements.txt` | pip list for both apps (used for Colab / pip) |
| `packaging/` | builds the standalone desktop app (no Python needed) for Linux, Windows and macOS |

## Which models it opens
- **Our runs** from `paper_baselines/` (01, 02, 04, 05): the `<run>.zip` you downloaded from Kaggle, or the
  unpacked folder, or just `<run>_best.pth`. With the `<run>_meta.json` next to it the network is rebuilt
  exactly; the test-set CSVs next to it fill the "Test-set results" tab.
- **The first notebook's checkpoints** in `../dca1_all` (U-Net, Hybrid, Hybrid V2, ...), recognised from their weights.
- **Any other PyTorch model** saved as TorchScript (`torch.jit.script(model).save("x.pt")`), or as a whole model
  (`torch.save(model, "x.pt")`; tick *Trust pickled files*, because unpickling can run code). It must take a
  grey image in [0, 1] (1 or 3 channels) and return logits: 1 channel -> sigmoid, 2+ channels -> softmax with
  class 0 = background.
- A plain `state_dict` of an architecture the viewer does not know cannot be opened. The app then says so and why.

## Desktop app with uv (easiest)
This folder is a uv project for the **desktop app only** (`pyproject.toml`, `uv.lock`,
`.python-version`). From inside `interface/`:
```bash
uv run app_desktop.py
```
The first run creates `.venv/` and installs everything from `uv.lock` (PyTorch is a few GB, so it takes a while).
It starts with **no models**: add the ones you need with **Models -> Add model file(s)... / Add folder...**, or drag
them onto the window. To open models at start, give any files, zips or folders:
```bash
uv run app_desktop.py ~/Downloads/mamba_unet_s42.zip ~/Downloads/proposed_s42.zip ../dca1_all
```

## Standalone app (another computer, no Python, no uv)
The uv `.venv` is about 7 GB (mostly the CUDA libraries of PyTorch), too big to copy around. `packaging/` builds a
self-contained app instead, with the **CPU-only** PyTorch and only the Qt parts the window uses:
about **760 MB unpacked, 280 MB as an archive** (Linux; Windows and macOS are similar or smaller).
It runs every model on the CPU, on any machine, GPU or not.

**Build it** on the system you want it for (PyInstaller cannot build a Windows app on Linux, etc.):
```bash
cd interface
uv run --project packaging packaging/build.py
```
The first run downloads the build environment into `packaging/.venv` (CPU PyTorch, PyInstaller). The build takes a
few minutes, starts the finished app once with a test model to check it works, and leaves in `packaging/dist/`:

| System | App | File to copy to the other computer |
|---|---|---|
| Linux | `DCA1-Viewer/DCA1-Viewer` | `DCA1-Viewer-linux-x86_64.tar.gz` |
| Windows | `DCA1-Viewer\DCA1-Viewer.exe` | `DCA1-Viewer-windows-x64.zip` |
| macOS (Apple Silicon, macOS 14+) | `DCA1-Viewer.app` | `DCA1-Viewer-macos-arm64.zip` |

**All three without owning all three systems:** the GitHub Actions workflow `.github/workflows/build-viewer.yml`
at the root of this repository does it. It runs on every push to `main` that changes `interface/`, or by hand
(Actions -> *Build desktop viewer* -> *Run workflow*). It checks out only `interface/` (no models are needed), builds
and tests the app on Linux, Windows and macOS (Apple Silicon), and gives the three archives as downloads under the
run's *Artifacts*. Pushing a tag `viewer-v...` also attaches them to a GitHub release.

**On the other computer:** unpack and start `DCA1-Viewer` (Linux), `DCA1-Viewer.exe` (Windows) or `DCA1-Viewer.app`
(macOS). No models are built in: add them in the app (or drag them onto it).
The app is not code-signed, so the first start needs one extra click:
- Windows: "Windows protected your PC" -> *More info* -> *Run anyway*.
- macOS: if it says the app "is damaged" or "cannot be opened", run `xattr -dr com.apple.quarantine DCA1-Viewer.app`
  once (or System Settings -> Privacy & Security -> *Open Anyway*).
- Linux: if it says it could not load the Qt platform plugin "xcb", install `libxcb-cursor0`
  (`sudo apt install libxcb-cursor0`). Builds made by the GitHub workflow already contain it.

## On your computer with pip
```bash
pip install -r requirements.txt
```
Desktop window:
```bash
python app_desktop.py PATH ...
```
Browser (opens at http://127.0.0.1:7860):
```bash
python app_web.py PATH ...
```

## On Google Colab
1. Upload `interface/` and your run zips (or checkpoint folders) to Google Drive.
2. Open `interface/Interface_Colab.ipynb` in Colab, set `PROJECT_DIR` and `MODEL_PATHS`, and run the cells from top to bottom.
   More models can be uploaded in the app's **Models** tab.

## Many models at once
Adding a whole folder of dozens of checkpoints is fine: a checkpoint is only memory-mapped to recognise its network
(about 0.1 s per checkpoint, whatever its size, instead of reading it all), and a progress window shows the files with a **Stop** button.
In the Compare and Test-set results tabs nothing is ticked at first; the lists scroll and have **All / None**.
Networks that were run are kept loaded (switching back is instant) up to **1.5 GB**; beyond that the least recently
used ones are unloaded and re-read from disk when needed (under a second). Change the limit with the environment variable
`DCA1_CACHE_MB` (e.g. `DCA1_CACHE_MB=4000` on a GPU with plenty of memory).

## Drag and drop, copy and paste (desktop app)
- **Drop** an image file anywhere on the window to open it (its `*_gt` mask is found next to it, as with
  *Open image...*). Drop the image together with its mask, or drop a mask on the GT controls, to set the ground truth.
- **Drop** checkpoints, run zips or folders to add them as models.
- **Paste** with Ctrl+V (Cmd+V on macOS) or the *Paste* button: a screenshot, an image copied from a browser or
  another program, or a copied image file. Ctrl+Shift+V (or the *Paste* button next to *Open GT mask...*) pastes the
  ground-truth mask. A pasted image is read exactly like a file (same grey-scale conversion).

## Zoom (desktop app, Segment and Compare tabs)
- **Bigger images:** *Image size* at the top, Ctrl + mouse wheel over an image, or Ctrl + / Ctrl - (Ctrl 0 resets).
  Large images scroll instead of being cut off; the Compare grid uses fewer columns, and on Segment the divider
  between the images and the table can be dragged.
- **Free zoom:** click an image. A zoom window opens: mouse wheel zooms at the pointer (up to 6400 %, pixels stay
  sharp), drag to move, *Fit* / *1:1* buttons. ◀ ▶ or PageUp / PageDown switch to the other images of the tab
  **at the same zoom and place** (e.g. flip between the models' error maps). It follows new results and threshold changes.

## The tabs
0. **Models**: add checkpoints, run zips or folders (desktop: file dialogs; browser: upload or a path on the
   machine running the app), remove them, and see what each one is (network, parameters, file, saved results).
1. **Segment**: one model on one image. Shows the input, probability map, mask and
   error map (white = correct, red = false positive, blue = missed), and every metric
   of the notebooks. With no ground truth, it shows an overlay instead. You can download the mask.
2. **Compare on this image**: several models on the same image, with a metric table
   (★ = best), a bar chart, and a map of where two models disagree.
3. **Test-set results**: the saved results of every loaded model that has a `<run>_test_metrics.csv` next to
   it: mean ± std table with efficiency, published values (Table 1), paired Wilcoxon test with Holm
   correction, box plots, and training curves.

## Notes
- Pre-processing is exactly the notebooks': zero-pad to 320x320, predict, crop back,
  threshold 0.5. The threshold slider exists only for exploring; 0.50 is the protocol value.
- The TTA box averages the 8 rotations/mirrors, like the notebooks' TTA (`<run>_test_metrics_tta.csv`).
- Images larger than 320 px are resized to 300x300 first (the first notebook's Mamba blocks are built
  for a 320x320 input). DCA1 images are 300x300, so this never happens for them.
- The Mamba models use the Triton scan on a recent NVIDIA GPU and the plain-PyTorch scan otherwise (CPU included).
  On a CPU they are slow: about 5-15 s per image, and 8x that with TTA.
- The metrics are now the ones of the paper notebooks and `03_compare_models.ipynb` (`paper_metrics.py`). For the
  first notebook's models, HD95/ASD and thin/thick recall shown live can therefore differ slightly from that
  notebook's saved CSVs (its vessel-width rule and border definition were different). Dice, IoU, precision and
  recall are identical.
