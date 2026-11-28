"""
paper_metrics.py: GENERATED from paper_baselines/04_experiments.ipynb by the build script. Do not edit by hand.

The evaluation metrics of the training notebooks and of 03_compare_models.ipynb (the same cell in all of them),
so that a number shown in the interface is computed exactly like the number in the report.
"""
import math

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from sklearn.metrics import roc_auc_score, average_precision_score

THRESHOLD = 0.5      # the fixed threshold of the protocol


# 🔁 shared: every evaluation metric, implemented once (the same cell is in all three notebooks)
STRUCT_EDGE = ndi.generate_binary_structure(2, 1)   # 4-neighbour cross: border pixels as in MedPy (used by the Mamba-UNet code)
STRUCT_CC = np.ones((3, 3), dtype=bool)             # 8-connectivity when counting separate vessel pieces
THIN_MAX_WIDTH = 3                                  # px: a vessel pixel is "thin" if its local vessel width is <= 3 px
MAX_DIST = float(np.hypot(300, 300))                # boundary distance used for an empty prediction (worst case)


def border(m):
    return m & ~ndi.binary_erosion(m, structure=STRUCT_EDGE)


def surface_distances(pred, gt):
    """(HD95, ASD) in pixels: distances between the two borders, both directions pooled
    (MedPy's hd95; ASD as in Eq. 9 of the Mamba-UNet paper)."""
    if not pred.any() and not gt.any():
        return 0.0, 0.0
    if not pred.any() or not gt.any():
        return MAX_DIST, MAX_DIST
    bp, bg = border(pred), border(gt)
    d = np.concatenate([ndi.distance_transform_edt(~bg)[bp], ndi.distance_transform_edt(~bp)[bg]])
    return float(np.percentile(d, 95)), float(d.mean())


def cl_dice(pred, gt):
    """Centerline Dice (Shit et al., CVPR 2021): how much of each skeleton lies inside the other mask."""
    if not pred.any() and not gt.any():
        return 1.0
    sp, sg = skeletonize(pred), skeletonize(gt)
    tprec = (sp & gt).sum() / max(sp.sum(), 1)
    tsens = (sg & pred).sum() / max(sg.sum(), 1)
    return float(2 * tprec * tsens / (tprec + tsens)) if tprec + tsens > 0 else 0.0


def n_components(m):
    return int(ndi.label(m, structure=STRUCT_CC)[1])


def vessel_width_map(gt):
    """Local vessel width (px) at every vessel pixel: 2*EDT - 1 on the centerline (exact for a straight vessel
    of odd width), copied to each vessel pixel from its nearest centerline pixel. 0 outside the vessels."""
    skel = skeletonize(gt)
    if not skel.any():
        return np.zeros(gt.shape)
    width_on_skel = np.where(skel, 2 * ndi.distance_transform_edt(gt) - 1, 0)
    _, (iy, ix) = ndi.distance_transform_edt(~skel, return_indices=True)
    return np.where(gt, width_on_skel[iy, ix], 0.0)


def thin_thick_recall(pred, gt, thr_w=None):
    thr_w = THIN_MAX_WIDTH if thr_w is None else thr_w
    w = vessel_width_map(gt)
    thin, thick = gt & (w <= thr_w), gt & (w > thr_w)
    recall = lambda part: float((pred & part).sum() / part.sum()) if part.any() else np.nan
    return recall(thin), recall(thick)


def image_metrics(prob, gt, thr=None):
    """Every per-image metric for one probability map (300x300) and its ground truth (bool)."""
    pred = prob > (THRESHOLD if thr is None else thr)
    tp, fp = float((pred & gt).sum()), float((pred & ~gt).sum())
    fn, tn = float((~pred & gt).sum()), float((~pred & ~gt).sum())
    div = lambda a, b, empty=0.0: a / b if b > 0 else empty
    precision, recall, specificity = div(tp, tp + fp), div(tp, tp + fn), div(tn, tn + fp)
    hd95, asd = surface_distances(pred, gt)
    r_thin, r_thick = thin_thick_recall(pred, gt)
    cc_pred, cc_gt = n_components(pred), n_components(gt)
    return {
        "Dice": div(2 * tp, 2 * tp + fp + fn, 1.0), "IoU": div(tp, tp + fp + fn, 1.0),
        "Precision": precision, "Recall": recall, "F1": div(2 * precision * recall, precision + recall),
        "Specificity": specificity, "HD95": hd95, "ASD": asd, "clDice": cl_dice(pred, gt),
        "CC_pred": cc_pred, "CC_gt": cc_gt, "CC_diff": abs(cc_pred - cc_gt),
        "Accuracy": (tp + tn) / (tp + tn + fp + fn), "MCA": (recall + specificity) / 2,
        "AUC": float(roc_auc_score(gt.ravel(), prob.ravel())) if 0 < gt.sum() < gt.size else np.nan,
        "AP": float(average_precision_score(gt.ravel(), prob.ravel())) if gt.any() else np.nan,
        "MCC": div(tp * tn - fp * fn, math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
        "Recall_thin": r_thin, "Recall_thick": r_thick,
    }


METRIC_ROWS = [   # (label in the tables, column, "up" = higher is better, "down" = lower is better)
    ("Dice", "Dice", "up"), ("IoU", "IoU", "up"), ("Precision", "Precision", "up"),
    ("Recall (sensitivity)", "Recall", "up"), ("F1", "F1", "up"), ("HD95 (px)", "HD95", "down"),
    ("ASD (px)", "ASD", "down"), ("Specificity", "Specificity", "up"), ("clDice", "clDice", "up"),
    ("Connected components, prediction", "CC_pred", "down"), ("Connected components, ground truth", "CC_gt", "none"),
    ("|components pred - GT|", "CC_diff", "down"), ("Accuracy", "Accuracy", "up"),
    ("Mean class accuracy", "MCA", "up"), ("AUC (ROC, per image)", "AUC", "up"),
    ("Average precision (PR-AUC)", "AP", "up"), ("MCC", "MCC", "up"),
    (f"Recall thin (width <= {THIN_MAX_WIDTH} px)", "Recall_thin", "up"),
    (f"Recall thick (width > {THIN_MAX_WIDTH} px)", "Recall_thick", "up"),
]


def summarize(df):
    """mean ± std over the images, one line per metric."""
    return pd.Series({label: f"{df[c].mean():.4f} ± {df[c].std():.4f}" for label, c, _ in METRIC_ROWS})


def err_rgb(pred, gt):
    """Error map: white = vessel found, red = false positive, blue = missed vessel."""
    rgb = np.zeros(gt.shape + (3,), np.float32)
    rgb[pred & gt] = (1, 1, 1); rgb[pred & ~gt] = (1, 0, 0); rgb[~pred & gt] = (0, 0.4, 1)
    return rgb


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o
