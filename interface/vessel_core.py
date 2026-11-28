"""
vessel_core.py
==============
Everything the two apps (app_desktop.py and app_web.py) need, with NO GUI code.

    1. Model classes          the first notebook's classes (below) + the paper notebooks' classes (paper_models.py)
    2. Loading ANY checkpoint  .pth / .pt state_dicts, TorchScript files, whole pickled models, exported run zips
    3. The model list          filled at run time from any files or folders you choose (nothing is hard-coded)
    4. Image in / mask out    load a file, pad to 320x320, predict, crop back
    5. Metrics                the shared metric cell of the notebooks (paper_metrics.py), so numbers match the report
    6. Pictures               error maps, overlays, disagreement maps (as RGB uint8 arrays)
    7. Saved test results     tables, paired tests and plots from the CSV / JSON files saved next to a checkpoint

Both apps only call the functions in this file, so they always show the same numbers.
"""

import os
import re
import sys
import json
import math
import time
import zipfile
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import wilcoxon
from matplotlib.figure import Figure      # Figure (not pyplot) works inside Qt and Gradio alike
from matplotlib import colormaps

import paper_models                       # U-Net / Mamba-UNet / MambaUNetPlus of the notebooks in paper_baselines/
from paper_metrics import image_metrics, n_components, METRIC_ROWS, THIN_MAX_WIDTH


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
PAD = 320            # every image is zero-padded to 320x320, as in the notebooks
THRESHOLD = 0.5      # the fixed threshold of the project protocol

device = "cuda" if torch.cuda.is_available() else "cpu"
SCAN_BACKEND = paper_models.choose_scan_backend(device)   # selective scan of the Mamba models: "triton" or "torch"

HERE = os.path.dirname(os.path.abspath(__file__))


def _default_sources():
    """Models opened at start-up when none are given on the command line: only the paths in the DCA1_MODELS
    environment variable (several separated by os.pathsep; DCA1_RESULTS is the old name). Otherwise the app starts
    with no models, and the user adds the ones needed (Models tab, or drag and drop)."""
    return [p for p in (os.environ.get("DCA1_MODELS") or os.environ.get("DCA1_RESULTS") or "").split(os.pathsep) if p]


DEFAULT_SOURCES = _default_sources()


# ============================================================================
# 1. Model classes of the first notebook (UNet_Mamba_.ipynb, Part 3), unchanged so its checkpoints load exactly.
#    The paper notebooks' classes (RonnebergerUNet, MambaUNet, MambaUNetPlus) are in paper_models.py.
# ============================================================================

class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        c = [base, base*2, base*4, base*8, base*16]   # 32, 64, 128, 256, 512
        self.enc1 = DoubleConv(in_ch, c[0])
        self.enc2 = DoubleConv(c[0], c[1])
        self.enc3 = DoubleConv(c[1], c[2])
        self.enc4 = DoubleConv(c[2], c[3])
        self.bottleneck = DoubleConv(c[3], c[4])
        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2)
        self.dec4 = DoubleConv(c[3]*2, c[3])
        self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.dec3 = DoubleConv(c[2]*2, c[2])
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
        self.dec2 = DoubleConv(c[1]*2, c[1])
        self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
        self.dec1 = DoubleConv(c[0]*2, c[0])
        self.head = nn.Conv2d(c[0], out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class MambaCore(nn.Module):
    """1D selective state-space block (Mamba) on sequences of shape (B, L, d_model)."""
    def __init__(self, d_model, d_state=16, expand=2, d_conv=4):
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                              groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def selective_scan(self, u, delta, A, B, C):
        # The notebook's *parallel* scan (it replaced the loop version; same output).
        # u, delta: (b, l, d)   A: (d, n)   B, C: (b, l, n)
        a = torch.exp(delta.unsqueeze(-1) * A)                         # (b, l, d, n)
        b = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)     # (b, l, d, n)
        L, k = u.shape[1], 1
        while k < L:                                                   # log2(L) steps
            a_prev = F.pad(a[:, :-k], (0, 0, 0, 0, k, 0), value=1.0)
            b_prev = F.pad(b[:, :-k], (0, 0, 0, 0, k, 0), value=0.0)
            b = b + a * b_prev
            a = a * a_prev
            k *= 2
        return (b * C.unsqueeze(2)).sum(-1)                            # (b, l, d)

    def forward(self, x):
        b, l, _ = x.shape
        xz = self.in_proj(x)
        u, z = xz.chunk(2, dim=-1)
        u = self.conv(u.transpose(1, 2))[..., :l].transpose(1, 2)
        u = F.silu(u)
        dt, B, C = torch.split(self.x_proj(u), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log)
        y = self.selective_scan(u, delta, A, B, C) + u * self.D
        return self.out_proj(y * F.silu(z))


class VSSBlock8(nn.Module):
    """2D selective-scan block with 4 or 8 scan directions (weights shared across directions)."""
    def __init__(self, dim, hw, n_dirs=8, d_state=16, expand=1):
        super().__init__()
        H, W = hw
        self.norm = nn.LayerNorm(dim)
        self.core = MambaCore(dim, d_state, expand)
        ii, jj = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        keys = [ii * W + jj,
                jj * H + ii,
                (ii + jj) * (H + W) + ii,
                (ii - jj + W) * (H + W) + ii]
        perms = [torch.argsort(k.flatten()) for k in keys[: n_dirs // 2]]
        self.register_buffer("perms", torch.stack(perms))
        self.register_buffer("invs", torch.stack([torch.argsort(p) for p in perms]))

    def forward(self, x):
        B_, C, H, W = x.shape
        t = self.norm(x.permute(0, 2, 3, 1)).reshape(B_, H * W, C)
        seqs = []
        for p in self.perms:
            s = t[:, p]
            seqs += [s, s.flip(1)]
        out = self.core(torch.cat(seqs, 0)).chunk(len(seqs), 0)
        y = 0
        for k, inv in enumerate(self.invs):
            y = y + (out[2 * k] + out[2 * k + 1].flip(1))[:, inv]
        y = (y / len(seqs)).reshape(B_, H, W, C).permute(0, 3, 1, 2)
        return x + y


class VSSStage(nn.Module):
    def __init__(self, cin, cout, hw, n_blocks, n_dirs):
        super().__init__()
        self.proj = DoubleConv(cin, cout)
        self.blocks = nn.Sequential(*[VSSBlock8(cout, hw, n_dirs) for _ in range(n_blocks)])

    def forward(self, x):
        return self.blocks(self.proj(x))


class GatedDecoderStage(nn.Module):
    def __init__(self, c_in, c_skip, c_out, gated=True):
        super().__init__()
        self.up = nn.ConvTranspose2d(c_in, c_out, 2, stride=2)
        self.gate = nn.Sequential(nn.Conv2d(c_out + c_skip, c_skip, 1), nn.Sigmoid()) if gated else None
        self.fuse = DoubleConv(c_out + c_skip, c_out)

    def forward(self, x, skip):
        u = self.up(x)
        if self.gate is not None:
            skip = skip * self.gate(torch.cat([u, skip], dim=1))
        return self.fuse(torch.cat([u, skip], dim=1))


class HybridUNet(nn.Module):
    def __init__(self, n_dirs=8, gated=True, ch=(32, 64, 128, 192, 256, 256), n_vss=(1, 2), in_ch=1):
        super().__init__()
        c = ch
        self.enc1 = DoubleConv(in_ch, c[0]); self.enc2 = DoubleConv(c[0], c[1])
        self.enc3 = DoubleConv(c[1], c[2]);  self.enc4 = DoubleConv(c[2], c[3])
        self.enc5 = VSSStage(c[3], c[4], (PAD // 16, PAD // 16), n_vss[0], n_dirs)
        self.bott = VSSStage(c[4], c[5], (PAD // 32, PAD // 32), n_vss[1], n_dirs)
        self.pool = nn.MaxPool2d(2)
        self.d5 = GatedDecoderStage(c[5], c[4], c[4], gated)
        self.d4 = GatedDecoderStage(c[4], c[3], c[3], gated)
        self.d3 = GatedDecoderStage(c[3], c[2], c[2], gated)
        self.d2 = GatedDecoderStage(c[2], c[1], c[1], gated)
        self.d1 = GatedDecoderStage(c[1], c[0], c[0], gated)
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        e5 = self.enc5(self.pool(e4)); b = self.bott(self.pool(e5))
        d = self.d5(b, e5); d = self.d4(d, e4); d = self.d3(d, e3); d = self.d2(d, e2); d = self.d1(d, e1)
        return self.head(d)


class ScanAdapter(nn.Module):
    """Residual Mamba adapter: 1x1 down -> multi-direction selective scan -> 1x1 up, scaled by a gate."""
    def __init__(self, dim, hw, mid=64, n_dirs=4, d_state=8):
        super().__init__()
        self.down = nn.Conv2d(dim, mid, 1)
        self.scan = VSSBlock8(mid, hw, n_dirs=n_dirs, d_state=d_state, expand=1)
        self.up = nn.Conv2d(mid, dim, 1)
        self.gate = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        return x + self.gate * self.up(self.scan(self.down(x)))


class HybridUNetV2(nn.Module):
    """Baseline U-Net + optional Mamba adapters (1/8 and 1/16 resolution) + training-only outputs."""
    def __init__(self, use_mamba=True, base=32, in_ch=1, dirs8=4, dirs16=8, mid=64, d_state=8, aux=True):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc1 = DoubleConv(in_ch, c[0]); self.enc2 = DoubleConv(c[0], c[1])
        self.enc3 = DoubleConv(c[1], c[2]);  self.enc4 = DoubleConv(c[2], c[3])
        self.bottleneck = DoubleConv(c[3], c[4])
        self.pool = nn.MaxPool2d(2)
        self.up4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2); self.dec4 = DoubleConv(c[3] * 2, c[3])
        self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2); self.dec3 = DoubleConv(c[2] * 2, c[2])
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2); self.dec2 = DoubleConv(c[1] * 2, c[1])
        self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2); self.dec1 = DoubleConv(c[0] * 2, c[0])
        self.head = nn.Conv2d(c[0], 1, 1)
        self.aux = aux
        if aux:
            self.head_d3 = nn.Conv2d(c[2], 1, 1)
            self.head_d2 = nn.Conv2d(c[1], 1, 1)
            self.head_cl = nn.Conv2d(c[0], 1, 1)
        self.ad8  = ScanAdapter(c[3], (PAD // 8, PAD // 8),   mid, dirs8,  d_state) if use_mamba else None
        self.ad16 = ScanAdapter(c[4], (PAD // 16, PAD // 16), mid, dirs16, d_state) if use_mamba else None

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        if self.ad8 is not None: e4 = self.ad8(e4)
        b = self.bottleneck(self.pool(e4))
        if self.ad16 is not None: b = self.ad16(b)
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        main = self.head(d1)
        if self.training and self.aux:
            up = lambda t: F.interpolate(t, size=main.shape[-2:], mode="bilinear", align_corners=False)
            return {"main": main, "aux": [up(self.head_d3(d3)), up(self.head_d2(d2))], "center": self.head_cl(d1)}
        return main


# ============================================================================
# 2. Loading any checkpoint
# ============================================================================
# How a file is turned into a network, tried in this order:
#   a) TorchScript (torch.jit.save): runs as it is, no class needed.
#   b) a whole pickled model (torch.save(model)): only if you allow it ("trust"), because unpickling can run code.
#   c) a state_dict (plain, or inside a dict under "state_dict" / "model" / ...). Its network is
#        - named in the checkpoint itself ("model_class" + "model_kwargs"), or
#        - named in the run's <stem>_meta.json next to it (every run of the paper notebooks has one), or
#        - recognised from the parameter names and shapes (all architectures of this project).

class UnknownModelError(Exception):
    pass


CHECKPOINT_TYPES = (".pth", ".pt", ".ckpt", ".bin")


def _stem(path):
    """'runs/x/mamba_unet_s42_best.pth' -> 'runs/x/mamba_unet_s42' (the prefix of the run's other files)."""
    base = os.path.splitext(path)[0]
    return re.sub(r"_(best|resume|last|final)$", "", base)


def _sidecar(path, suffix):
    p = _stem(path) + suffix
    return p if os.path.exists(p) else None


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _find_state_dict(obj):
    """The tensor dictionary inside a loaded checkpoint, and the rest of the checkpoint (or None if there is none)."""
    if isinstance(obj, dict) and obj and all(torch.is_tensor(v) for v in obj.values()):
        return obj, {}
    if isinstance(obj, dict):
        for k in ("state_dict", "model_state_dict", "model", "net", "network", "weights", "params"):
            v = obj.get(k)
            if isinstance(v, dict) and v and all(torch.is_tensor(t) for t in v.values()):
                return v, {kk: vv for kk, vv in obj.items() if kk != k}
    return None, None


def _clean_keys(sd):
    """Remove the prefixes added by DataParallel ('module.') and torch.compile ('_orig_mod.')."""
    out = {}
    for k, v in sd.items():
        for p in ("module.", "_orig_mod."):
            if k.startswith(p):
                k = k[len(p):]
        out[k] = v
    return out


def _matches(model, sd):
    own = model.state_dict()
    return set(own) == set(sd) and all(own[k].shape == sd[k].shape for k in own)


def _mamba_kwargs_from_weights(sd):
    """MambaUNet / MambaUNetPlus settings read from the parameter shapes."""
    w = sd["patch_embed.proj.weight"]                                  # (embed_dim, in, p, p)
    depths = []
    for i in range(8):
        blocks = {int(m.group(1)) for k in sd for m in [re.match(rf"layers\.{i}\.blocks\.(\d+)\.", k)] if m}
        if not blocks:
            break
        depths.append(max(blocks) + 1)
    a = next(v for k, v in sd.items() if k.endswith("self_attention.A_logs"))
    head = sd.get("output.weight", sd.get("conv_head.weight"))
    kw = dict(in_chans=1 if w.shape[1] == 3 else w.shape[1], gray_to_rgb=w.shape[1] == 3, num_classes=head.shape[0],
              patch_size=w.shape[2], embed_dim=w.shape[0], depths=tuple(depths), d_state=a.shape[1])
    gate = any(".self_attention.gate." in k for k in sd)
    hires = any(k.startswith("conv_enc1.") for k in sd)              # convolutional high-resolution stages
    ks = {k: v.shape[0] for k, v in sd.items() if k.endswith("self_attention.x_proj_weight")}
    if not gate and not hires and set(ks.values()) == {4}:
        return "MambaUNet", kw, "plain Mamba-UNet (if it was a 4-direction snake scan, add its _meta.json)"
    k8 = any(v == 8 for v in ks.values())
    stage1 = [v for k, v in ks.items() if k.startswith(("layers.0.", f"layers_up.{len(depths) - 1}."))]
    kw.update(scan="snake8" if k8 else "raster4", gate=gate, hires=hires,
              stage1_scan="snake4" if (k8 and stage1 and set(stage1) == {4}) else None,
              hires_ch=sd["conv_enc1.block.0.weight"].shape[0] if hires else 32)
    note = "" if k8 or not gate else " (4-direction scans assumed to be VMamba's; add its _meta.json if not)"
    return "MambaUNetPlus", kw, "Mamba-UNet + " + ", ".join(
        [s for s, on in (("conv high-res stages", hires), ("continuous 8-direction scan" if k8 else "", k8),
                         ("direction gate", gate)) if on]) + note


def _candidates(sd):
    """(description, builder) pairs worth trying for a state_dict, best guesses first."""
    out = []
    if "patch_embed.proj.weight" in sd and any(k.startswith("layers_up.") for k in sd):
        cls, kw, desc = _mamba_kwargs_from_weights(sd)
        out.append((desc, lambda: paper_models.PAPER_CLASSES[cls](**kw), (cls, kw)))
    if "enc1.block.0.weight" in sd and "head.weight" in sd:
        w, head = sd["enc1.block.0.weight"], sd["head.weight"]
        bn = "enc1.block.1.running_mean" in sd
        cin, base, ncls = w.shape[1], w.shape[0], head.shape[0]
        kw = dict(in_channels=cin, num_classes=ncls, base=base, batch_norm=bn)
        paper_unet = ("U-Net (Ronneberger 2015, paper notebooks)",
                      lambda: paper_models.RonnebergerUNet(**kw), ("RonnebergerUNet", kw))
        first_unet = ("U-Net (first notebook)", lambda: UNet(in_ch=cin, out_ch=ncls, base=base), None)
        # The two U-Nets with BatchNorm have identical parameter names and shapes, but concatenate the skip
        # connection in a different order. The paper U-Net has no BatchNorm (and its runs have a _meta.json),
        # so with BatchNorm the first notebook's U-Net is the one meant.
        out += [first_unet, paper_unet] if bn else [paper_unet, first_unet]
        for mamba in (True, False):
            for aux in (True, False):
                out.append((f"HybridUNetV2 (use_mamba={mamba}, first notebook)",
                            lambda m=mamba, a=aux: HybridUNetV2(use_mamba=m, aux=a), None))
        for n_dirs in (8, 4):
            for gated in (True, False):
                out.append((f"HybridUNet ({n_dirs} directions, gated={gated}, first notebook)",
                            lambda n=n_dirs, g=gated: HybridUNet(n_dirs=n, gated=g), None))
    return out


def _is_torchscript(path):
    """TorchScript files are zip archives with a code/ folder and constants.pkl (checked without reading them)."""
    try:
        with zipfile.ZipFile(path) as zf:
            return any(n.endswith("/constants.pkl") or "/code/" in n for n in zf.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def _load_weights(path):
    """torch.load (weights only), memory-mapped when the file allows it: to recognise a network only the names and
    shapes are needed, so a 140 MB checkpoint (with optimizer state etc.) is not read into memory."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as e:
        if "mmap" not in str(e).lower() and "zipfile" not in str(e).lower():
            raise
        return torch.load(path, map_location="cpu", weights_only=True)   # old (non-zip) checkpoint format


def _shape_only(builder):
    """Build a network only to compare its parameter names and shapes with a checkpoint (_matches): the random
    initialisation is skipped, which is most of the time for 20M-parameter Mamba models. Never used to predict."""
    names = [n for n in dir(nn.init) if n.endswith("_") and not n.startswith("_") and callable(getattr(nn.init, n))]
    saved = {n: getattr(nn.init, n) for n in names}
    try:
        for n in names:
            setattr(nn.init, n, lambda tensor, *a, **k: tensor)
        return builder()
    finally:
        for n, f in saved.items():
            setattr(nn.init, n, f)


def read_checkpoint(path, trust=False):
    """Load a checkpoint file and work out how to rebuild its network. Returns a dict:
       kind ("torchscript" | "pickled model" | "state_dict"), arch (text), build (callable -> nn.Module with
       the weights loaded), spec ((class name, kwargs) or None), meta (the run's _meta.json or None)."""
    name = os.path.basename(path)
    if _is_torchscript(path):                                # a) TorchScript
        try:
            ts = torch.jit.load(path, map_location="cpu")
            return dict(kind="torchscript", arch="TorchScript model", spec=None, meta=None,
                        build=lambda: torch.jit.load(path, map_location="cpu"),
                        n_params=sum(p.numel() for p in ts.parameters()))
        except Exception:
            pass
    try:
        obj = _load_weights(path)
    except Exception as e:
        if "Unsupported global" not in str(e):           # not a refused class: the file itself is unreadable
            raise UnknownModelError(f"{name}: not a readable PyTorch checkpoint ({type(e).__name__})") from e
        if not trust:
            raise UnknownModelError(
                f"{name} is not a plain checkpoint: it contains Python objects (for example a whole pickled model). "
                "Loading it can run code, so it is only done if you tick 'trust pickled files' and trust where the "
                f"file comes from. ({type(e).__name__})") from e
        obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, nn.Module):                           # b) a whole pickled model
        return dict(kind="pickled model", arch=type(obj).__name__, spec=None, meta=None,
                    build=lambda: torch.load(path, map_location="cpu", weights_only=False),
                    n_params=sum(p.numel() for p in obj.parameters()))
    sd, rest = _find_state_dict(obj)                          # c) a state_dict
    if sd is None:
        raise UnknownModelError(f"{name}: no tensors found, this does not look like a model checkpoint.")
    sd = _clean_keys(sd)
    meta_path = _sidecar(path, "_meta.json")
    meta = _read_json(meta_path) if meta_path else None
    specs = []
    for src in (rest, meta or {}):                           # the network named in the file or in its _meta.json
        if src.get("model_class") in paper_models.PAPER_CLASSES:
            specs.append((f"{src['model_class']} (from {'the checkpoint' if src is rest else os.path.basename(meta_path)})",
                          src["model_class"], dict(src.get("model_kwargs") or {})))
    tried = []
    for desc, cls, kw in specs:
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()}
        kw.pop("use_checkpoint", None)
        model = _shape_only(lambda: paper_models.PAPER_CLASSES[cls](**kw))
        if _matches(model, sd):
            return _state_dict_entry(path, desc, (cls, kw), meta, lambda c=cls, k=kw: paper_models.PAPER_CLASSES[c](**k), sd)
        tried.append(desc)
    for desc, builder, spec in _candidates(sd):              # recognised from the parameter names and shapes
        try:
            model = _shape_only(builder)
        except Exception:
            continue
        if _matches(model, sd):
            return _state_dict_entry(path, desc + " (recognised from the weights)", spec, meta, builder, sd)
        tried.append(desc)
    raise UnknownModelError(
        f"{name}: a state_dict of an architecture this viewer does not know"
        + (f" (tried: {', '.join(tried)})" if tried else "") + ". Put its <name>_meta.json next to it, or save the "
        "model as TorchScript (torch.jit.script(model).save('x.pt')) or as a whole model (torch.save(model, 'x.pt')).")


def _state_dict_entry(path, arch, spec, meta, builder, sd):
    def build():
        model = builder()
        state = _clean_keys(_find_state_dict(torch.load(path, map_location="cpu", weights_only=True))[0])
        model.load_state_dict(state)
        return model
    return dict(kind="state_dict", arch=arch, spec=spec, meta=meta, build=build,
                n_params=sum(v.numel() for k, v in sd.items() if not k.endswith(("running_mean", "running_var",
                                                                                   "num_batches_tracked", "perms", "invs"))))


# ============================================================================
# 3. The model list: whatever the user adds, from any folder
# ============================================================================
MODELS = {}          # display name -> entry (dict); filled by add_path()
_model_cache = {}    # display name -> loaded network (most recently used last), so switching back is instant
# Networks kept loaded at the same time (GPU or RAM). With dozens of models, keeping them all would fill the GPU
# (34 Mamba-UNets ~ 5 GB); the least recently used ones are dropped and re-read from disk when needed again.
CACHE_MB = float(os.environ.get("DCA1_CACHE_MB", 1500))

# the first notebook's checkpoints keep the names its report used
KNOWN_NAMES = {"unet_best.pth": "U-Net", "hyb8_gated_best.pth": "Hybrid",
               "unet_cldice_best.pth": "U-Net + clDice loss", "hyb8_gated_cldice_best.pth": "Hybrid + clDice loss",
               "unet_connloss_best.pth": "U-Net + conn-loss", "hybrid_v2_best.pth": "Hybrid V2"}


def model_names():
    return list(MODELS)


def _unique_name(name, path):
    if name not in MODELS:
        return name
    alt = f"{name} ({os.path.basename(_stem(path))})"
    k = 2
    while alt in MODELS:
        alt = f"{name} ({os.path.basename(_stem(path))} {k})"; k += 1
    return alt


def add_model_file(path, trust=False, name=None):
    """Add one checkpoint file. Returns its display name; raises UnknownModelError if it cannot be used."""
    path = os.path.abspath(path)
    for n, e in MODELS.items():
        if e["path"] == path:
            return n                                          # already in the list
    info = read_checkpoint(path, trust)
    meta = info["meta"] or {}
    if name is None:
        if os.path.basename(path) in KNOWN_NAMES:
            name = KNOWN_NAMES[os.path.basename(path)]
        elif meta.get("model_label"):
            name = meta["model_label"]
        else:
            name = os.path.basename(_stem(path))
    name = _unique_name(name, path)
    MODELS[name] = dict(info, path=path, name=name,
                        csv=_sidecar(path, "_test_metrics.csv"), csv_tta=_sidecar(path, "_test_metrics_tta.csv"),
                        meta_path=_sidecar(path, "_meta.json"), in_ch=None)
    return name


def _safe_extract(zip_path):
    """Unpack a zip into a new temporary folder (refusing paths that would leave it). Returns the folder."""
    dest = tempfile.mkdtemp(prefix="dca1_viewer_")
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = os.path.abspath(os.path.join(dest, member))
            if not target.startswith(os.path.abspath(dest) + os.sep):
                raise UnknownModelError(f"{os.path.basename(zip_path)}: unsafe path inside the zip ({member})")
        zf.extractall(dest)
    return dest


def _model_files(path):
    """The checkpoint files (and run zips that hold one) inside a folder, searched with its sub-folders."""
    out = []
    for cur, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "site-packages", ".venv"))
        for f in sorted(files):
            full = os.path.join(cur, f)
            if f.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(full) as zf:
                        if any(n.lower().endswith(CHECKPOINT_TYPES) for n in zf.namelist()):
                            out.append(full)
                except zipfile.BadZipFile:
                    pass
            elif f.lower().endswith(CHECKPOINT_TYPES) and not f.endswith("_resume.pth"):   # _resume = training state
                out.append(full)
    return out


def add_path(path, trust=False, progress=None):
    """Add a checkpoint file, an exported run zip, or every checkpoint inside a folder (searched recursively).
    Returns (added names, problems): problems is a list of 'file: reason' for files that could not be used.
    progress(done, total, file name) is called before each file; if it returns False, the rest is skipped."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        return [], [f"{path}: does not exist"]
    files = [path] if os.path.isfile(path) else _model_files(path)
    added, problems = [], []
    for i, full in enumerate(files):
        if progress is not None and progress(i, len(files), os.path.basename(full)) is False:
            problems.append(f"stopped by the user: {len(files) - i} file(s) not added")
            break
        label = os.path.relpath(full, path) if full != path else os.path.basename(full)
        try:
            if full.lower().endswith(".zip"):
                a, b = add_path(_safe_extract(full), trust)
                added += a; problems += b
            else:
                added.append(add_model_file(full, trust))
        except Exception as e:
            problems.append(f"{label}: {e}")
    if progress is not None:
        progress(len(files), len(files), "")
    return added, problems


def remove_model(name):
    MODELS.pop(name, None)
    _model_cache.pop(name, None)


def clear_models():
    MODELS.clear()
    _model_cache.clear()


def load_defaults():
    """Add DEFAULT_SOURCES (see Settings). Returns (added names, problems)."""
    added, problems = [], []
    for p in DEFAULT_SOURCES:
        a, b = add_path(p)
        added += a; problems += b
    return added, problems


def model_info_table():
    """One row per loaded model: what it is and where it comes from."""
    rows = []
    for n, e in MODELS.items():
        rows.append({"Model": n, "Network": e["arch"], "Parameters (M)": round(e["n_params"] / 1e6, 2),
                     "Loaded as": e["kind"], "Saved test results": "yes" if e["csv"] else "no",
                     "File": e["path"]})
    return pd.DataFrame(rows, columns=["Model", "Network", "Parameters (M)", "Loaded as", "Saved test results", "File"])


def get_model(name):
    global SCAN_BACKEND
    if name in _model_cache:
        _model_cache[name] = _model_cache.pop(name)          # mark as most recently used
    else:
        _trim_cache(MODELS[name]["n_params"] * 4 / 2**20)
        model = MODELS[name]["build"]().to(device).eval()
        try:
            _warm_up(name, model)
        except Exception:
            if SCAN_BACKEND != "triton":
                raise
            SCAN_BACKEND = paper_models.choose_scan_backend("cpu")   # Triton failed on this GPU: plain PyTorch scan
            _warm_up(name, model)
        _model_cache[name] = model
    return _model_cache[name]


@torch.no_grad()
def _warm_up(name, model):
    """First forward pass (so the first timing is fair); also finds out whether the model wants 1 or 3 channels."""
    x = torch.zeros(1, 1, PAD, PAD, device=device)
    if MODELS[name]["in_ch"] is None:
        try:
            model(x)
            MODELS[name]["in_ch"] = 1
        except RuntimeError:
            model(x.repeat(1, 3, 1, 1))
            MODELS[name]["in_ch"] = 3
    else:
        model(x.repeat(1, MODELS[name]["in_ch"], 1, 1))


def _trim_cache(new_mb):
    """Drop least recently used networks until a new one of new_mb MB fits in CACHE_MB (always keeps room for 1)."""
    def used():
        return sum(MODELS[n]["n_params"] * 4 / 2**20 for n in _model_cache if n in MODELS)
    while _model_cache and used() + new_mb > CACHE_MB:
        _model_cache.pop(next(iter(_model_cache)))
    if device == "cuda":
        torch.cuda.empty_cache()


def count_params(name):
    return MODELS[name]["n_params"]


# ============================================================================
# 4. Image in / mask out
# ============================================================================

IMAGE_TYPES = "*.pgm *.png *.jpg *.jpeg *.bmp *.tif *.tiff"


def load_gray(path):
    """Any image file -> 2D uint8 array (grey-scale)."""
    return np.array(Image.open(path).convert("L"))


def load_mask(path):
    """Mask file -> 2D bool array, using the notebook's rule: value > 127 means vessel."""
    return np.array(Image.open(path).convert("L")) > 127


def find_gt(image_path):
    """DCA1 stores the mask of '12.pgm' as '12_gt.pgm'. Return that path if it exists."""
    stem, ext = os.path.splitext(image_path)
    for e in [ext, ".pgm", ".png", ".jpg", ".tif", ".bmp"]:
        if os.path.exists(stem + "_gt" + e):
            return stem + "_gt" + e
    return None


def pad_to_input(img):
    """Zero-pad a grey image to PAD x PAD, centred like the notebooks' pad_to.
    Returns the (1, 1, PAD, PAD) tensor and the box (top, left, h, w) to crop back."""
    h, w = img.shape
    top, left = (PAD - h) // 2, (PAD - w) // 2
    canvas = np.zeros((PAD, PAD), np.float32)
    canvas[top:top + h, left:left + w] = img.astype(np.float32) / 255.0
    x = torch.from_numpy(canvas)[None, None].to(device)
    return x, (top, left, h, w)


def to_probability(out, recognised=True):
    """Network output -> vessel probability map (N, 1, H, W).
    1 channel: sigmoid of the logits. 2 or more channels: softmax, vessel = everything that is not class 0.
    Models loaded from TorchScript / pickles may already output probabilities: a 1-channel output that lies
    entirely in [0, 1] is then used as it is."""
    if isinstance(out, dict):
        out = out.get("main", out.get("out", next(iter(out.values()))))
    if isinstance(out, (tuple, list)):
        out = out[0]
    out = out.float()
    if out.ndim == 3:
        out = out[:, None]
    if out.shape[1] == 1:
        if not recognised and out.min() >= 0 and out.max() <= 1:
            return out
        return torch.sigmoid(out)
    return 1 - torch.softmax(out, dim=1)[:, :1]


DIHEDRAL = [(k, f) for k in range(4) for f in (False, True)]   # identity + 7 rotations/mirrors (as in 04)


@torch.no_grad()
def predict(name, img, tta=False):
    """Run one model on one grey image. Returns (probability map, time in ms).
    The probability map has the same size as the input image. tta=True averages the 8 rotations/mirrors,
    exactly like the notebooks' test-time augmentation."""
    model = get_model(name)
    entry = MODELS[name]
    recognised = entry["kind"] == "state_dict"

    # DCA1 images are 300x300. Bigger images are shrunk to 300x300 first (and the result is enlarged back),
    # because some networks (the first notebook's hybrids) were built for a 320x320 input.
    h0, w0 = img.shape
    small = img
    if h0 > PAD or w0 > PAD:
        small = np.array(Image.fromarray(img).resize((300, 300), Image.BILINEAR))

    x, (top, left, h, w) = pad_to_input(small)
    run = lambda t: to_probability(model(t.repeat(1, entry["in_ch"], 1, 1)), recognised)
    if device == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    if tta:
        p = 0
        for k, flip in DIHEDRAL:
            t = torch.rot90(x, k, dims=(-2, -1))
            pk = run(t.flip(-1) if flip else t)
            p = p + torch.rot90(pk.flip(-1) if flip else pk, -k, dims=(-2, -1))
        p = p / len(DIHEDRAL)
    else:
        p = run(x)
    if device == "cuda": torch.cuda.synchronize()
    ms = 1000 * (time.time() - t0)

    prob = p[0, 0].cpu().numpy()[top:top + h, left:left + w]
    if small is not img:
        prob = np.array(Image.fromarray(prob).resize((w0, h0), Image.BILINEAR))
    return prob, ms


def save_mask(pred, path):
    """Save a binary mask as 0/255 grey image (same format as the DCA1 masks)."""
    Image.fromarray((pred.astype(np.uint8) * 255)).save(path)


# ============================================================================
# 5. Metrics: image_metrics() comes from paper_metrics.py (the notebooks' shared metric cell)
# ============================================================================

def basic_stats(prob, thr=THRESHOLD):
    """What we can say about a prediction when there is no ground truth."""
    pred = prob > thr
    return {"Vessel fraction": pred.mean(), "Connected components": n_components(pred)}


# The rows of the comparison tables: (label, column, which way is better), as in the notebooks
ROWS = [(lab, c, d) for lab, c, d in METRIC_ROWS]
LOWER_BETTER = {c for _, c, d in ROWS if d == "down"}
METRIC_COLUMNS = [c for _, c, d in ROWS if d != "none"]      # e.g. for a "choose a metric" dropdown


def metrics_table(m):
    """One image's metrics dict -> table with columns Metric / Value / Better."""
    better = {"up": "higher", "down": "lower", "none": ""}
    rows = [(lab, m[c], better[d]) for lab, c, d in ROWS if c in m]
    return pd.DataFrame(rows, columns=["Metric", "Value", "Better"])


# short column titles for the "one row per model" tables
SHORT_NAMES = {"CC_pred": "Pieces", "Recall_thin": "Thin recall", "Recall_thick": "Thick recall",
               "HD95": "HD95 (px)", "ASD": "ASD (px)", "ms": "Time (ms)"}


def compare_table(metrics_by_model):
    """{model name: metrics dict} -> table with one row per model (for Tab 2)."""
    cols = ["Dice", "IoU", "clDice", "Precision", "Recall", "HD95", "ASD",
            "CC_pred", "Recall_thin", "Recall_thick", "AUC", "AP", "MCC", "ms"]
    df = pd.DataFrame(metrics_by_model).T
    return df[[c for c in cols if c in df.columns]].astype(float)


def best_index(df):
    """For every column of a table with one row per model, the row that wins."""
    best = {}
    for c in df.columns:
        if df[c].isna().all():
            best[c] = None
        elif c in LOWER_BETTER or c == "ms":          # distances, pieces and time: smaller wins
            best[c] = df[c].idxmin()
        else:
            best[c] = df[c].idxmax()
    return best


# ============================================================================
# 6. Pictures (all return RGB uint8 arrays, ready to show)
# ============================================================================

def gray_rgb(img):
    return np.stack([img] * 3, axis=-1).astype(np.uint8)


def prob_rgb(prob):
    """Probability map in the 'inferno' colour map (black = 0, yellow = 1)."""
    return (colormaps["inferno"](prob)[..., :3] * 255).astype(np.uint8)


def mask_rgb(pred):
    return gray_rgb(pred.astype(np.uint8) * 255)


def err_rgb(pred, gt):
    """Notebook colours: white = TP, red = FP, blue = missed vessel (FN)."""
    rgb = np.zeros(gt.shape + (3,), np.float32)
    rgb[pred & gt] = (1, 1, 1); rgb[pred & ~gt] = (1, 0, 0); rgb[~pred & gt] = (0, 0.4, 1)
    return (rgb * 255).astype(np.uint8)


def overlay_rgb(img, pred, alpha=0.55):
    """Predicted vessels drawn in red on top of the angiogram."""
    rgb = gray_rgb(img).astype(np.float32)
    rgb[pred] = (1 - alpha) * rgb[pred] + alpha * np.array([255, 40, 40])
    return rgb.astype(np.uint8)


def diff_rgb(pred_a, pred_b):
    """Where two models disagree: white = both, green = only A, magenta = only B."""
    rgb = np.zeros(pred_a.shape + (3,), np.uint8)
    rgb[pred_a & pred_b] = (255, 255, 255)
    rgb[pred_a & ~pred_b] = (40, 200, 90)
    rgb[~pred_a & pred_b] = (220, 60, 220)
    return rgb


def agreement(pred_a, pred_b, eps=1e-6):
    """Dice between two predictions (1 = identical masks)."""
    inter = (pred_a & pred_b).sum()
    return 2 * inter / (pred_a.sum() + pred_b.sum() + eps)


# ============================================================================
# 7. Saved test-set results (the CSV / JSON files saved next to each checkpoint)
# ============================================================================

_csv_cache = {}      # (path, modification time) -> DataFrame: the results tab re-reads them at every click


def load_test_csv(name, tta=False):
    path = MODELS[name]["csv_tta" if tta else "csv"]
    if not path or not os.path.exists(path):
        return None
    key = (path, os.path.getmtime(path))
    if key not in _csv_cache:
        _csv_cache[key] = pd.read_csv(path)
    return _csv_cache[key]


def load_history(name):
    """Validation Dice during training: (x values, Dice values, x label, what the Dice is measured on) or None.
    - 04/05 runs: per epoch, on their 19 validation images;
    - 01/02 runs: per iteration, on their validation images;
    - the first notebook: per epoch, on its 15 validation images ("hist");
    - (a 04 version without validation recorded the fit on 25 training images, "train_dice")."""
    meta = MODELS[name]["meta"]
    if meta is None and MODELS[name]["meta_path"]:
        meta = _read_json(MODELS[name]["meta_path"])
    if not meta:
        return None
    if isinstance(meta.get("history"), list) and meta["history"]:
        h = meta["history"]
        if any("train_dice" in r for r in h):
            h = [r for r in h if r.get("train_dice") is not None]
            return [r["epoch"] for r in h], [r["train_dice"] for r in h], "epoch", "training images"
        h = [r for r in h if r.get("val_dice") is not None]
        if h and "epoch" in h[0]:
            return [r["epoch"] for r in h], [r["val_dice"] for r in h], "epoch", "validation"
        return [r["iter"] for r in h], [r["val_dice"] for r in h], "iteration", "validation"
    if isinstance(meta.get("hist"), dict) and meta["hist"].get("val_dice"):
        d = meta["hist"]["val_dice"]
        return list(range(1, len(d) + 1)), d, "epoch", "validation"
    return None


def models_with_csv():
    return [n for n in MODELS if MODELS[n]["csv"]]


# efficiency rows: from the run's _meta.json (paper notebooks) or the first notebook's comparison_all_runs.csv
EFFICIENCY_ROWS = ["Parameters (M)", "Training time (min)", "Best epoch",
                   "Training GPU memory (GB)", "Inference time (ms/img)", "Inference GPU memory (GB)"]


def _efficiency(name):
    e = MODELS[name]
    meta = e["meta"] or (_read_json(e["meta_path"]) if e["meta_path"] else None)
    if meta and "train_info" in meta:
        ti = meta["train_info"]
        return {"Parameters (M)": f"{meta.get('params', e['n_params']) / 1e6:.2f}",
                "Training time (min)": f"{ti.get('train_time_s', float('nan')) / 60:.1f}",
                "Best epoch": (f"{ti['best_epoch']} (of {ti.get('epochs_done', '?')} trained)" if "best_epoch" in ti
                               else f"final weights after {ti['epochs_done']} epochs" if "epochs_done" in ti
                               else f"iteration {ti.get('best_iter', '?')}"),
                "Training GPU memory (GB)": f"{ti.get('peak_train_mem_gb', float('nan')):.2f}",
                "Inference time (ms/img)": f"{meta.get('inference_ms', float('nan')):.1f}",
                "Inference GPU memory (GB)": f"{meta.get('inference_mem_gb', float('nan')):.2f}",
                "GPU": str(meta.get("gpu", ""))}
    folder = os.path.dirname(e["path"])
    for d in (folder, os.path.dirname(folder)):                # the first notebook: comparison_all_runs.csv
        p = os.path.join(d, "comparison_all_runs.csv")
        if os.path.exists(p):
            eff = pd.read_csv(p, index_col=0)
            if name in eff.columns:
                return {r: str(eff.loc[r, name]) for r in EFFICIENCY_ROWS if r in eff.index}
    return {"Parameters (M)": f"{e['n_params'] / 1e6:.2f}"}


def summary_table(names):
    """mean ± std over the test images for every metric, one column per model, plus efficiency."""
    out = {}
    for n in names:
        df = load_test_csv(n)
        col = {lab: f"{df[c].mean():.4f} ± {df[c].std():.4f}" for lab, c, _ in ROWS if c in df.columns}
        col.update(_efficiency(n))
        out[n] = col
    return pd.DataFrame(out).fillna("")


def summary_best(names):
    """For every metric row of summary_table, the model with the best mean."""
    means = {n: load_test_csv(n).mean(numeric_only=True) for n in names}
    best = {}
    for lab, c, d in ROWS:
        if d == "none":
            continue
        vals = {n: means[n].get(c, np.nan) for n in names}
        vals = {n: v for n, v in vals.items() if not np.isnan(v)}
        if vals:
            best[lab] = (min if d == "down" else max)(vals, key=vals.get)
    return best


# Table 1 of the brief (published values on DCA1)
PUBLISHED = pd.DataFrame(
    {"Accuracy": [0.9698, 0.9669, 0.9645], "MCA": [0.8122, 0.8314, 0.7079],
     "Sensitivity": [0.6364, 0.6803, 0.4216], "Specificity": [0.9880, 0.9825, 0.9941],
     "PPV": [0.7434, 0.6804, 0.7974], "Dice": [0.6857, 0.6803, 0.5515]},
    index=["[2] Multiscale filters + MLP", "[2] Matched filter + entropy threshold", "[2] U-Net (patch-based)"])


def published_table(names):
    rows = {}
    for n in names:
        df = load_test_csv(n)
        rows[f"Ours: {n}"] = {"Accuracy": df.Accuracy.mean(), "MCA": df.MCA.mean(),
                              "Sensitivity": df.Recall.mean(), "Specificity": df.Specificity.mean(),
                              "PPV": df.Precision.mean(), "Dice": df.Dice.mean()}
    return pd.concat([PUBLISHED, pd.DataFrame(rows).T]).round(4)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def paired_table(name_a, name_b):
    """Paired Wilcoxon test of model A against model B on the same test images (matched by image id)."""
    da, db = load_test_csv(name_a), load_test_csv(name_b)
    if "id" in da.columns and "id" in db.columns:             # compare the same images, in the same order
        common = sorted(set(da["id"]) & set(db["id"]))
        da, db = da.set_index("id").loc[common], db.set_index("id").loc[common]
    rows = []
    for lab, c, d in ROWS:
        if d == "none" or c not in da.columns or c not in db.columns:
            continue
        a, b = da[c].values.astype(float), db[c].values.astype(float)
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b = a[ok], b[ok]
        try:
            p = wilcoxon(a, b).pvalue
        except ValueError:          # all differences are zero (e.g. A == B)
            p = 1.0
        if not np.isfinite(p):      # newer SciPy returns NaN instead of raising
            p = 1.0
        better = (a < b) if c in LOWER_BETTER else (a > b)
        rows.append({"Metric": lab, "Mean A": a.mean(), "Mean B": b.mean(), "Mean diff (A - B)": (a - b).mean(),
                     "p": p, "A better on": f"{int(better.sum())}/{len(a)}"})
    t = pd.DataFrame(rows)
    t["p (Holm)"] = holm(t["p"])
    return t.round({"Mean A": 4, "Mean B": 4, "Mean diff (A - B)": 4})   # p-values not rounded: 3e-06 must not become 0


# ----------------------------------------------------------------------------
# Plots (matplotlib Figures)
# ----------------------------------------------------------------------------
COLORS = ["#2f6fde", "#e8833a", "#3aa76d", "#c0504d", "#8e6bbf", "#4bb3c4", "#d4a017", "#7f7f7f"]


def color_of(name):
    names = list(MODELS)
    return COLORS[(names.index(name) if name in names else 0) % len(COLORS)]


def plot_box(names, metric):
    """Distribution of one metric over the test images, one box per model."""
    fig = Figure(figsize=(7, 4), tight_layout=True)
    ax = fig.add_subplot()
    data = [load_test_csv(n)[metric].dropna().values for n in names]
    box = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)   # dots show every image
    for patch, n in zip(box["boxes"], names):
        patch.set_facecolor(color_of(n)); patch.set_alpha(0.45)
    for i, d in enumerate(data):                       # every test image as a dot
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(d))
        ax.scatter(np.full(len(d), i + 1) + jitter, d, s=10, color=color_of(names[i]), zorder=3)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, rotation=15, ha="right")
    better = "lower is better" if metric in LOWER_BETTER else "higher is better"
    ax.set_title(f"{metric} on the test images ({better})")
    ax.grid(axis="y", alpha=0.3)
    return fig


def plot_paired(name_a, name_b, metric):
    """Each dot is one test image: A's score against B's score."""
    da, db = load_test_csv(name_a), load_test_csv(name_b)
    if "id" in da.columns and "id" in db.columns:
        common = sorted(set(da["id"]) & set(db["id"]))
        da, db = da.set_index("id").loc[common], db.set_index("id").loc[common]
    a, b = da[metric].values, db[metric].values
    fig = Figure(figsize=(5, 4.6), tight_layout=True)
    ax = fig.add_subplot()
    a_wins = (a < b) if metric in LOWER_BETTER else (a > b)
    ax.scatter(b[a_wins], a[a_wins], color=color_of(name_a), label=f"{name_a} better", s=22)
    ax.scatter(b[~a_wins], a[~a_wins], color=color_of(name_b), label=f"{name_b} better (or tie)", s=22)
    lo, hi = np.nanmin([a, b]), np.nanmax([a, b])
    ax.plot([lo, hi], [lo, hi], "--", color="grey", lw=1)
    ax.set_xlabel(f"{name_b}"); ax.set_ylabel(f"{name_a}")
    ax.set_title(f"{metric}, per test image")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return fig


def plot_curves(names):
    """Validation Dice during training (runs that saved a _meta.json). x = epochs (01/02 runs: iterations, top axis)."""
    fig = Figure(figsize=(7, 4), tight_layout=True)
    ax = fig.add_subplot()
    ax2, missing, units = None, [], set()
    for n in names:
        h = load_history(n)
        if h is None:
            missing.append(n); continue
        x, y, unit, on = h
        units.add(unit)
        style = ":" if on == "training images" else "-"
        label = f"{n} ({'fit on training images' if on == 'training images' else 'validation'})"
        if unit == "iteration":                            # 01/02 runs: iterations on the top axis
            ax2 = ax2 or ax.twiny()
            ax2.plot(x, y, color=color_of(n), ls="--", label=f"{n} (validation, iterations: top axis)")
        else:
            ax.plot(x, y, color=color_of(n), ls=style, marker="." if on == "training images" else None, label=label)
    ax.set_xlabel("epoch"); ax.set_ylabel("Dice")
    title = "Validation Dice during training"
    if missing:
        title += f"\n(no saved history for: {', '.join(missing)})"
    ax.set_title(title, fontsize=10)
    if len(missing) < len(names):
        ax.legend(fontsize=8, loc="lower right")
        if ax2 is not None:
            ax2.legend(fontsize=8, loc="lower center")
    ax.grid(alpha=0.3)
    return fig


def plot_bars(table, metrics=("Dice", "clDice", "Recall_thin")):
    """Bar chart of a few metrics for the models compared on one image (Tab 2)."""
    fig = Figure(figsize=(7, 3.4), tight_layout=True)
    ax = fig.add_subplot()
    metrics = [m for m in metrics if m in table.columns]
    width = 0.8 / max(len(table), 1)
    for i, name in enumerate(table.index):
        xs = np.arange(len(metrics)) + i * width
        ax.bar(xs, table.loc[name, metrics].values, width, color=color_of(name), label=name)
    ax.set_xticks(np.arange(len(metrics)) + width * (len(table) - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    return fig
