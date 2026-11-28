"""
app_web.py: browser version of the model viewer (Gradio). This is the one to use on Google Colab.

Run on your computer:   python app_web.py [PATH ...]      then open the printed http://127.0.0.1:7860
                        (PATH = any checkpoint files, run zips or folders; without one, ../dca1_all if it exists)
Public link (Colab):    python app_web.py --share PATH
From a notebook:        import app_web; app_web.build_app(["/content/runs"]).launch()

Models can also be added in the app: tab "Models", by upload or by a path on the machine running the app.
Same tabs as app_desktop.py, and the same functions from vessel_core.py, so both apps always give identical numbers.
"""

import os
import shutil
import argparse
import tempfile

import numpy as np
import pandas as pd
import gradio as gr

import vessel_core as core


FILE_TYPES = [".pgm", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]
MODEL_FILE_TYPES = [".pth", ".pt", ".ckpt", ".bin", ".zip", ".json", ".csv"]


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def file_path(f):
    """Gradio 4+ gives a path string, older versions a temp-file object."""
    if f is None:
        return None
    return f if isinstance(f, str) else f.name


def read_inputs(image_file, mask_file):
    """Uploaded files -> (grey image, GT mask or None)."""
    if image_file is None:
        raise gr.Error("Upload an angiogram first (box at the top).")
    img = core.load_gray(file_path(image_file))
    gt = None
    if mask_file is not None:
        gt = core.load_mask(file_path(mask_file))
        if gt.shape != img.shape:
            raise gr.Error(f"The mask is {gt.shape} but the image is {img.shape}.")
    return img, gt


def need_model(name):
    if not name or name not in core.MODELS:
        raise gr.Error("Add a model first (tab \"Models\") and choose it.")


def fmt(v):
    """Numbers with 4 significant digits (0.7971, 17.58, 5); '-' for missing."""
    if isinstance(v, (float, np.floating, int, np.integer)):
        return "-" if np.isnan(v) else f"{v:.4g}"
    return str(v)


def as_text_table(df, first_col, star=()):
    """DataFrame -> table of strings with the index as first column. star = cells to mark with ★."""
    out = df.copy().astype(object)
    for idx in df.index:
        for col in df.columns:
            out.loc[idx, col] = fmt(df.loc[idx, col]) + (" ★" if (idx, col) in star else "")
    out = out.reset_index()
    out.columns = [first_col] + list(df.columns)
    return out


def get_prob(cache, name, img, tta):
    """Probability map of one model, from the cache if we already ran it on this image."""
    key = f"{name}|{tta}"
    if key not in cache:
        cache[key] = core.predict(name, img, tta)      # (prob, ms)
    return cache[key]


def has_metric(names, metric):
    return all(metric in core.load_test_csv(n).columns for n in names)


# ----------------------------------------------------------------------------
# Tab 0: the model list
# ----------------------------------------------------------------------------

def model_lists():
    """gr.update()s for every model chooser of the page, after models were added or removed."""
    names, saved = core.model_names(), core.models_with_csv()
    first, last = (names[0] if names else None), (names[-1] if names else None)
    return [core.model_info_table(),
            gr.update(choices=names, value=[]),                                       # remove list
            gr.update(choices=names, value=last),                                     # tab 1 model
            gr.update(choices=names, value=names[:3]),                                # tab 2 picks
            gr.update(choices=names, value=last), gr.update(choices=names, value=first),   # tab 2 A, B
            gr.update(choices=saved, value=saved),                                    # tab 3 models
            gr.update(choices=saved, value=saved[-1] if saved else None),             # tab 3 A
            gr.update(choices=saved, value=saved[0] if saved else None)]              # tab 3 B


def report(added, problems):
    text = f"**{len(added)} model(s) added.**"
    if problems:
        text += "  \nCould not use:  \n" + "  \n".join(f"- {p}" for p in problems)
    return text


def add_uploads(files, trust):
    """Uploaded files are copied into one folder first, so a checkpoint finds its _meta.json / CSVs."""
    if not files:
        raise gr.Error("Choose one or more files first.")
    folder = tempfile.mkdtemp(prefix="dca1_upload_")
    for f in files:
        shutil.copy(file_path(f), os.path.join(folder, os.path.basename(file_path(f))))
    added, problems = core.add_path(folder, trust)
    return [report(added, problems)] + model_lists()


def add_server_path(path, trust):
    if not path or not path.strip():
        raise gr.Error("Type the path of a checkpoint, run zip or folder.")
    added, problems = [], []
    for p in path.split(";"):                       # several paths separated by ';'
        a, b = core.add_path(p.strip().strip('"'), trust)
        added += a; problems += b
    return [report(added, problems)] + model_lists()


def remove(names):
    for n in names or []:
        core.remove_model(n)
    return [f"Removed {len(names or [])} model(s)."] + model_lists()


# ----------------------------------------------------------------------------
# Tab 1: segment one image with one model
# ----------------------------------------------------------------------------

def segment(image_file, mask_file, model, thr, tta, cache):
    need_model(model)
    img, gt = read_inputs(image_file, mask_file)
    prob, ms = get_prob(cache, model, img, tta)
    pred = prob > thr

    pictures = [(core.gray_rgb(img), "Input"),
                (core.prob_rgb(prob), "Probability"),
                (core.mask_rgb(pred), f"Mask (threshold {thr:.2f})")]
    if gt is not None:
        pictures.append((core.err_rgb(pred, gt), "Error map: white = correct, red = false positive, blue = missed"))
        table = core.metrics_table(core.image_metrics(prob, gt, thr))
    else:
        pictures.append((core.overlay_rgb(img, pred), "Overlay (no ground truth uploaded)"))
        stats = core.basic_stats(prob, thr)
        table = pd.DataFrame([(k, v, "") for k, v in stats.items()], columns=["Metric", "Value", "Better"])
    extra = pd.DataFrame([("Inference time (ms)", ms, "lower"),
                          ("Parameters (M)", core.count_params(model) / 1e6, "")], columns=table.columns)
    table = pd.concat([table, extra], ignore_index=True)
    table["Value"] = table["Value"].map(fmt)

    # the mask as a downloadable PNG
    stem = os.path.splitext(os.path.basename(file_path(image_file)))[0]
    safe = "".join(c for c in model if c.isalnum() or c in "-_+")
    out_path = os.path.join(tempfile.mkdtemp(), f"{stem}_pred_{safe}.png")
    core.save_mask(pred, out_path)

    status = f"**{model}**{' + TTA' if tta else ''}: {ms:.1f} ms on {core.device}"
    return pictures, table, status, out_path, cache


# ----------------------------------------------------------------------------
# Tab 2: several models on the same image
# ----------------------------------------------------------------------------

def compare(image_file, mask_file, names, thr, tta, a, b, cache):
    if not names:
        raise gr.Error("Tick at least one model.")
    img, gt = read_inputs(image_file, mask_file)

    pictures, metrics = [], {}
    for n in names:
        prob, ms = get_prob(cache, n, img, tta)
        pred = prob > thr
        if gt is not None:
            m = core.image_metrics(prob, gt, thr)
            pictures.append((core.err_rgb(pred, gt), f"{n}  (Dice {m['Dice']:.3f})"))
        else:
            m = core.basic_stats(prob, thr)
            pictures.append((core.mask_rgb(pred), n))
        m["ms"] = ms
        metrics[n] = m

    if gt is not None:
        table = core.compare_table(metrics)
        bars = core.plot_bars(table)
        best = core.best_index(table)
        star = {(best[c], core.SHORT_NAMES.get(c, c)) for c in table.columns if best[c] is not None}
        text = as_text_table(table.rename(columns=core.SHORT_NAMES), "Model", star)
    else:
        bars = None
        text = as_text_table(pd.DataFrame(metrics).T.rename(columns=core.SHORT_NAMES), "Model")

    diff_img, diff_text, cache = disagreement(image_file, a, b, thr, tta, cache)
    return pictures, text, bars, diff_img, diff_text, cache


def disagreement(image_file, a, b, thr, tta, cache):
    if image_file is None or not a or not b or a not in core.MODELS or b not in core.MODELS:
        return None, "", cache
    img = core.load_gray(file_path(image_file))
    pa = get_prob(cache, a, img, tta)[0] > thr
    pb = get_prob(cache, b, img, tta)[0] > thr
    text = (f"**Agreement** (Dice between A and B): **{core.agreement(pa, pb):.3f}**  \n"
            f"only A ({a}): {(pa & ~pb).sum()} px  ·  only B ({b}): {(~pa & pb).sum()} px  \n"
            f"white = both say vessel · green = only A · magenta = only B")
    return core.diff_rgb(pa, pb), text, cache


# ----------------------------------------------------------------------------
# Tab 3: the saved test-set results
# ----------------------------------------------------------------------------

def saved_results(names, metric, a, b):
    names = [n for n in (names or []) if n in core.MODELS and core.MODELS[n]["csv"]]
    if not names:
        return None, None, None, None, None, None
    best = core.summary_best(names)
    summary = as_text_table(core.summary_table(names), "Metric", set(best.items()))
    published = as_text_table(core.published_table(names), "Method")
    paired, scatter = None, None
    if a in core.MODELS and b in core.MODELS and core.MODELS[a]["csv"] and core.MODELS[b]["csv"]:
        p = core.paired_table(a, b).set_index("Metric")
        significant = {(i, "p (Holm)") for i in p.index if p.loc[i, "p (Holm)"] < 0.05}
        paired = as_text_table(p, "Metric", significant)
        scatter = core.plot_paired(a, b, metric) if has_metric([a, b], metric) else None
    box_names = [n for n in names if has_metric([n], metric)]
    box = core.plot_box(box_names, metric) if box_names else None
    return summary, published, paired, scatter, box, core.plot_curves(names)


# ----------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------

def build_app(paths=None, trust=False):
    """paths: checkpoint files, run zips or folders to open at start (None: vessel_core.DEFAULT_SOURCES)."""
    problems = []
    if paths:
        for p in paths:
            problems += core.add_path(p, trust)[1]
    elif not core.MODELS:
        problems += core.load_defaults()[1]
    models, saved = core.model_names(), core.models_with_csv()

    with gr.Blocks(title="DCA1 vessel segmentation") as demo:
        gr.Markdown("## DCA1 vessel segmentation: model viewer\n"
                    "Add any trained models (tab **Models**), upload an angiogram (and its `_gt` mask if you have it), "
                    f"and compare the models. Running on **{core.device}** (selective scan: {core.SCAN_BACKEND}).")
        cache = gr.State({})                     # predictions already made for the current image

        with gr.Row():
            image_file = gr.File(label="Angiogram (e.g. 12.pgm)", file_types=FILE_TYPES)
            mask_file = gr.File(label="Ground-truth mask, optional (e.g. 12_gt.pgm)", file_types=FILE_TYPES)
            with gr.Column():
                thr = gr.Slider(0.05, 0.95, value=core.THRESHOLD, step=0.05,
                                label="Threshold (protocol: 0.50)")
                tta = gr.Checkbox(label="TTA: average over the 8 rotations/mirrors (as the notebooks), slower")
        # a new image means old predictions are no longer valid
        image_file.change(lambda: {}, outputs=cache)

        # ---------------- tab 0 ----------------
        with gr.Tab("Models"):
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    uploads = gr.File(label="Upload: checkpoints (.pth/.pt), run zips, or a checkpoint together "
                                            "with its _meta.json and CSVs", file_count="multiple",
                                      file_types=MODEL_FILE_TYPES)
                    add_up = gr.Button("Add uploaded files", variant="primary")
                    server_path = gr.Textbox(label="…or a path on the machine running this app (file, zip or "
                                                   "folder; several separated by ;)",
                                             placeholder="/content/drive/MyDrive/dca1_runs")
                    add_srv = gr.Button("Add path", variant="primary")
                    trust_box = gr.Checkbox(value=trust, label="Trust pickled files (whole pickled models can run "
                                                               "code: only for files you trust)")
                    to_remove = gr.Dropdown(models, value=[], multiselect=True, label="Remove these models")
                    rm = gr.Button("Remove")
                with gr.Column(scale=3):
                    model_status = gr.Markdown(report(models, problems) if (models or problems) else
                                               "No models yet: add some on the left.")
                    model_table = gr.Dataframe(core.model_info_table(), label="Loaded models", interactive=False)

        # ---------------- tab 1 ----------------
        with gr.Tab("Segment"):
            with gr.Row():
                with gr.Column(scale=1, min_width=220):
                    model = gr.Dropdown(models, value=models[-1] if models else None, label="Model")
                    run = gr.Button("Run", variant="primary")
                    status = gr.Markdown()
                    mask_out = gr.File(label="Predicted mask (PNG)")
                with gr.Column(scale=4):
                    gallery = gr.Gallery(label="Result", columns=4, object_fit="contain", height=300)
                    seg_table = gr.Dataframe(label="Metrics on this image", interactive=False)
            run.click(segment, [image_file, mask_file, model, thr, tta, cache],
                      [gallery, seg_table, status, mask_out, cache])

        # ---------------- tab 2 ----------------
        with gr.Tab("Compare on this image"):
            with gr.Row():
                with gr.Column(scale=1, min_width=220):
                    picks = gr.CheckboxGroup(models, label="Models to compare", value=models[:3])
                    go = gr.Button("Compare", variant="primary")
                    a = gr.Dropdown(models, value=models[-1] if models else None, label="Disagreement: model A")
                    b = gr.Dropdown(models, value=models[0] if models else None, label="against model B")
                with gr.Column(scale=4):
                    cmp_gallery = gr.Gallery(label="One panel per model (error map if a mask is given)",
                                             columns=4, object_fit="contain", height=320)
                    cmp_table = gr.Dataframe(label="Metrics on this image (★ = best)", interactive=False)
                    with gr.Row():
                        bars = gr.Plot(label="Dice, clDice and thin-vessel recall")
                        with gr.Column():
                            diff_img = gr.Image(label="Disagreement A vs B", height=320)
                            diff_text = gr.Markdown()
            go.click(compare, [image_file, mask_file, picks, thr, tta, a, b, cache],
                     [cmp_gallery, cmp_table, bars, diff_img, diff_text, cache])
            for w in [a, b]:
                w.change(disagreement, [image_file, a, b, thr, tta, cache], [diff_img, diff_text, cache])

        # ---------------- tab 3 ----------------
        with gr.Tab("Test-set results"):
            with gr.Row():
                with gr.Column(scale=1, min_width=220):
                    res_models = gr.CheckboxGroup(saved, value=saved, label="Models with saved results")
                    metric = gr.Dropdown(core.METRIC_COLUMNS, value="Dice", label="Metric for the plots")
                    res_a = gr.Dropdown(saved, value=saved[-1] if saved else None, label="Paired test: model A")
                    res_b = gr.Dropdown(saved, value=saved[0] if saved else None, label="against model B")
                    gr.Markdown("Read from the per-image CSV saved next to each checkpoint "
                                "(`<run>_test_metrics.csv`: the 30 test images, threshold 0.5, no TTA). Holm "
                                "corrects over the metrics both CSVs have (the first notebook's CSVs have no "
                                "AUC/AP/MCC).")
                with gr.Column(scale=4):
                    with gr.Tab("Summary (mean ± std)"):
                        summary = gr.Dataframe(interactive=False, label="★ = best mean")
                    with gr.Tab("Published values"):
                        published = gr.Dataframe(interactive=False, label="Table 1 of the brief vs ours")
                    with gr.Tab("Paired test A vs B"):
                        paired = gr.Dataframe(interactive=False, label="Wilcoxon signed-rank, ★ = Holm p < 0.05")
                        scatter = gr.Plot()
                    with gr.Tab("Distribution"):
                        box = gr.Plot()
                    with gr.Tab("Training curves"):
                        curves = gr.Plot()
            inputs = [res_models, metric, res_a, res_b]
            outputs = [summary, published, paired, scatter, box, curves]
            for w in inputs:
                w.change(saved_results, inputs, outputs)
            demo.load(saved_results, inputs, outputs)

        # ---------------- tab 0 events (they update the model lists of every tab) ----------------
        lists = [model_table, to_remove, model, picks, a, b, res_models, res_a, res_b]
        add_up.click(add_uploads, [uploads, trust_box], [model_status] + lists)
        add_srv.click(add_server_path, [server_path, trust_box], [model_status] + lists)
        rm.click(remove, [to_remove], [model_status] + lists)

    return demo


def main():
    parser = argparse.ArgumentParser(description="Browser viewer for the DCA1 segmentation models")
    parser.add_argument("paths", nargs="*", help="checkpoint files, run zips or folders to open (any location)")
    parser.add_argument("--results", action="append", default=[], help="same as a path (kept from the old version)")
    parser.add_argument("--trust", action="store_true", help="also open whole pickled models (only trusted files)")
    parser.add_argument("--share", action="store_true", help="also create a public gradio.live link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_app(args.paths + args.results or None, trust=args.trust).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
