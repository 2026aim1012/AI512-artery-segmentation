"""
paper_models.py: GENERATED from paper_baselines/04_experiments.ipynb by the build script. Do not edit by hand.

The network code of the training notebooks, copied cell by cell, so their checkpoints load here exactly:
    RonnebergerUNet   U-Net (01, and 04 Section 4.1)
    MambaUNet         Mamba-UNet with the selective scan (02, and 04 Section 4.2)
    MambaUNetPlus     Mamba-UNet + convolutional high-resolution stages and/or DGCS (04 Section 4.3)
The selective scan uses the Triton kernel on an NVIDIA GPU with compute capability >= 7.0, else plain PyTorch
(CPU included); both compute the same function.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- U-Net (04, Section 4.1) ----
class RonnebergerDoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by a ReLU (optionally BatchNorm in between, not in the paper)."""
    def __init__(self, cin, cout, batch_norm=False):
        super().__init__()
        layers = []
        for k in range(2):
            layers.append(nn.Conv2d(cin if k == 0 else cout, cout, kernel_size=3, padding=1, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class RonnebergerUNet(nn.Module):
    """The original U-Net: 4 down-sampling steps, 64 -> 1024 channels, 23 convolutions, logits out."""
    def __init__(self, in_channels=1, num_classes=1, base=64, dropout=0.5, batch_norm=False):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]           # 64, 128, 256, 512, 1024
        self.enc1 = RonnebergerDoubleConv(in_channels, c[0], batch_norm)
        self.enc2 = RonnebergerDoubleConv(c[0], c[1], batch_norm)
        self.enc3 = RonnebergerDoubleConv(c[1], c[2], batch_norm)
        self.enc4 = RonnebergerDoubleConv(c[2], c[3], batch_norm)
        self.bottleneck = RonnebergerDoubleConv(c[3], c[4], batch_norm)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop = nn.Dropout(dropout)                               # "drop-out at the end of the contracting path"
        self.up4 = nn.ConvTranspose2d(c[4], c[3], kernel_size=2, stride=2)   # 2x2 up-convolution, halves the channels
        self.dec4 = RonnebergerDoubleConv(c[4], c[3], batch_norm)
        self.up3 = nn.ConvTranspose2d(c[3], c[2], kernel_size=2, stride=2)
        self.dec3 = RonnebergerDoubleConv(c[3], c[2], batch_norm)
        self.up2 = nn.ConvTranspose2d(c[2], c[1], kernel_size=2, stride=2)
        self.dec2 = RonnebergerDoubleConv(c[2], c[1], batch_norm)
        self.up1 = nn.ConvTranspose2d(c[1], c[0], kernel_size=2, stride=2)
        self.dec1 = RonnebergerDoubleConv(c[1], c[0], batch_norm)
        self.head = nn.Conv2d(c[0], num_classes, kernel_size=1)       # 1x1 convolution to the classes
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        """Gaussian with std sqrt(2/N), N = incoming connections of one output neuron (paper, Sec. 3)."""
        if isinstance(m, nn.Conv2d):
            n_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.ConvTranspose2d):     # 2x2 stride-2 up-convolution: one kernel tap per input channel
            n_in = m.in_channels * (m.kernel_size[0] // m.stride[0]) * (m.kernel_size[1] // m.stride[1])
        else:
            return
        nn.init.normal_(m.weight, 0.0, math.sqrt(2.0 / n_in))
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, x):
        e1 = self.enc1(x)                                    # 320 x 320, 64
        e2 = self.enc2(self.pool(e1))                        # 160 x 160, 128
        e3 = self.enc3(self.pool(e2))                        #  80 x  80, 256
        e4 = self.drop(self.enc4(self.pool(e3)))             #  40 x  40, 512
        b = self.drop(self.bottleneck(self.pool(e4)))        #  20 x  20, 1024
        d4 = self.dec4(torch.cat([e4, self.up4(b)], dim=1))
        d3 = self.dec3(torch.cat([e3, self.up3(d4)], dim=1))
        d2 = self.dec2(torch.cat([e2, self.up2(d3)], dim=1))
        d1 = self.dec1(torch.cat([e1, self.up1(d2)], dim=1))
        return self.head(d1)                                 # logits, 320 x 320, 1 channel


# ---- selective scan (04, Section 4.2.2) ----
# Selective scan (S6): reference loop, chunked PyTorch, and a fused Triton kernel
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def selective_scan_ref(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False):
    """S6 written as a loop over time (like mamba_ssm's selective_scan_ref). Shapes (VMamba convention):
    u, delta: (batch, K*d, L)   A: (K*d, N)   B, C: (batch, K, N, L)   D, delta_bias: (K*d,)
    Channel c belongs to scan direction c // d and uses that direction's B and C.   Returns y: (batch, K*d, L)."""
    ftype = torch.float64 if u.dtype == torch.float64 else torch.float32
    u, delta, A, B, C = u.to(ftype), delta.to(ftype), A.to(ftype), B.to(ftype), C.to(ftype)
    if delta_bias is not None:
        delta = delta + delta_bias.to(ftype)[None, :, None]
    if delta_softplus:
        delta = F.softplus(delta)
    b, KD, L = u.shape
    K, N = B.shape[1], A.shape[1]
    Bc, Cc = B.repeat_interleave(KD // K, dim=1), C.repeat_interleave(KD // K, dim=1)   # (batch, K*d, N, L)
    h = u.new_zeros(b, KD, N)
    ys = []
    for t in range(L):
        h = torch.exp(delta[:, :, t, None] * A) * h + (delta[:, :, t] * u[:, :, t])[:, :, None] * Bc[:, :, :, t]
        ys.append((h * Cc[:, :, :, t]).sum(-1))
    y = torch.stack(ys, dim=-1)
    return y + u * D.to(ftype)[None, :, None] if D is not None else y


def _scan_chunk_torch(u, dt, A, B, C, h0):
    """One chunk of the scan. u, dt: (b, K, d, T)  A: (K, d, N)  B, C: (b, K, N, T)  h0: (b, K, d, N)."""
    a = torch.exp(dt.unsqueeze(3) * A[None, :, :, :, None])          # (b, K, d, N, T)
    x = (dt * u).unsqueeze(3) * B.unsqueeze(2)                        # (b, K, d, N, T)
    T, k = u.shape[-1], 1
    while k < T:                                                      # parallel (Hillis-Steele) scan: log2(T) rounds
        x = x + a * F.pad(x[..., :-k], (k, 0))
        a = a * F.pad(a[..., :-k], (k, 0), value=1.0)
        k *= 2
    h = x + a * h0.unsqueeze(-1)                                      # add the state carried in from the last chunk
    return (h * C.unsqueeze(2)).sum(3), h[..., -1]


def selective_scan_torch(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False, chunk=64):
    """Same function as selective_scan_ref, chunk by chunk with gradient checkpointing. Works on any device."""
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias.float()[None, :, None]
    if delta_softplus:
        delta = F.softplus(delta)
    b, KD, L = u.shape
    K, N = B.shape[1], A.shape[1]
    d = KD // K
    u4, dt4, A4 = u.view(b, K, d, L), delta.view(b, K, d, L), A.float().view(K, d, N)
    Bf, Cf, h, ys = B.float(), C.float(), u.new_zeros(b, K, d, N), []
    for s in range(0, L, chunk):
        args = (u4[..., s:s + chunk], dt4[..., s:s + chunk], A4, Bf[..., s:s + chunk], Cf[..., s:s + chunk], h)
        if torch.is_grad_enabled():
            y_c, h = torch.utils.checkpoint.checkpoint(_scan_chunk_torch, *args, use_reentrant=False)
        else:
            y_c, h = _scan_chunk_torch(*args)
        ys.append(y_c)
    y = torch.cat(ys, dim=-1).reshape(b, KD, L)
    return y + u * D.float()[None, :, None] if D is not None else y


if HAS_TRITON:
    @triton.jit
    def _softplus(x):
        return tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)

    @triton.jit
    def _ss_fwd_kernel(u_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, D_ptr, bias_ptr, y_ptr, hck_ptr, L, Dg,
                       s_ub, s_uc, s_Bb, s_Bk, s_Bn, s_hb, s_hc, s_hj,
                       N: tl.constexpr, BLOCK_D: tl.constexpr, CHUNK: tl.constexpr,
                       HAS_D: tl.constexpr, HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr):
        # one program = one batch element x BLOCK_D channels; it walks the whole sequence keeping h (BLOCK_D x N)
        pid_b, pid_c = tl.program_id(0), tl.program_id(1)
        c0 = pid_c * BLOCK_D
        offs_c, offs_n = c0 + tl.arange(0, BLOCK_D), tl.arange(0, N)
        k = c0 // Dg                                              # scan direction of these channels
        A = tl.load(A_ptr + offs_c[:, None] * N + offs_n[None, :])
        if HAS_D:
            Dv = tl.load(D_ptr + offs_c)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_c)
        row = pid_b * s_ub + offs_c * s_uc
        B_row = B_ptr + pid_b * s_Bb + k * s_Bk + offs_n * s_Bn
        C_row = C_ptr + pid_b * s_Bb + k * s_Bk + offs_n * s_Bn
        h_ptrs = hck_ptr + pid_b * s_hb + offs_c[:, None] * s_hc + offs_n[None, :]
        h = tl.zeros((BLOCK_D, N), dtype=tl.float32)
        for j in range(0, tl.cdiv(L, CHUNK)):
            tl.store(h_ptrs + j * s_hj, h)                          # checkpoint: the state entering chunk j
            t0 = j * CHUNK
            for t in range(t0, tl.minimum(t0 + CHUNK, L)):
                u = tl.load(u_ptr + row + t)
                dt = tl.load(dt_ptr + row + t)
                if HAS_BIAS:
                    dt = dt + bias
                if SOFTPLUS:
                    dt = _softplus(dt)
                h = tl.exp(dt[:, None] * A) * h + (dt * u)[:, None] * tl.load(B_row + t)[None, :]
                y = tl.sum(h * tl.load(C_row + t)[None, :], axis=1)
                if HAS_D:
                    y = y + Dv * u
                tl.store(y_ptr + row + t, y)

    @triton.jit
    def _ss_bwd_kernel(u_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, D_ptr, bias_ptr, hck_ptr, dy_ptr,
                       du_ptr, ddt_ptr, dAp_ptr, dBp_ptr, dCp_ptr, dDp_ptr, dbp_ptr, hbuf_ptr, L, Dg,
                       s_ub, s_uc, s_Bb, s_Bk, s_Bn, s_hb, s_hc, s_hj,
                       s_pb, s_pc, s_pn, s_wb, s_wc, s_wt, s_ab, s_ac, s_vb,
                       N: tl.constexpr, BLOCK_D: tl.constexpr, CHUNK: tl.constexpr,
                       HAS_D: tl.constexpr, HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr):
        # walks the sequence backwards, chunk by chunk: (1) recompute the chunk's states from its checkpoint,
        # (2) step back through the chunk accumulating dL/dh and all parameter gradients
        pid_b, pid_c = tl.program_id(0), tl.program_id(1)
        c0 = pid_c * BLOCK_D
        offs_c, offs_n = c0 + tl.arange(0, BLOCK_D), tl.arange(0, N)
        k = c0 // Dg
        A = tl.load(A_ptr + offs_c[:, None] * N + offs_n[None, :])
        if HAS_D:
            Dv = tl.load(D_ptr + offs_c)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_c)
        row = pid_b * s_ub + offs_c * s_uc
        B_row = B_ptr + pid_b * s_Bb + k * s_Bk + offs_n * s_Bn
        C_row = C_ptr + pid_b * s_Bb + k * s_Bk + offs_n * s_Bn
        h_ptrs = hck_ptr + pid_b * s_hb + offs_c[:, None] * s_hc + offs_n[None, :]
        w_ptrs = hbuf_ptr + pid_b * s_wb + offs_c[:, None] * s_wc + offs_n[None, :]
        pB = dBp_ptr + pid_b * s_pb + pid_c * s_pc + offs_n * s_pn
        pC = dCp_ptr + pid_b * s_pb + pid_c * s_pc + offs_n * s_pn
        dh = tl.zeros((BLOCK_D, N), dtype=tl.float32)
        dA_acc = tl.zeros((BLOCK_D, N), dtype=tl.float32)
        dD_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        n_chunks = tl.cdiv(L, CHUNK)
        for jj in range(0, n_chunks):
            j = n_chunks - 1 - jj
            t0 = j * CHUNK
            t1 = tl.minimum(t0 + CHUNK, L)
            h = tl.load(h_ptrs + j * s_hj)
            tl.store(w_ptrs, h)                                     # slot 0: the state before the chunk
            for t in range(t0, t1):
                u = tl.load(u_ptr + row + t)
                dt = tl.load(dt_ptr + row + t)
                if HAS_BIAS:
                    dt = dt + bias
                if SOFTPLUS:
                    dt = _softplus(dt)
                h = tl.exp(dt[:, None] * A) * h + (dt * u)[:, None] * tl.load(B_row + t)[None, :]
                tl.store(w_ptrs + (t - t0 + 1) * s_wt, h)
            tl.debug_barrier()
            for i in range(0, t1 - t0):
                t = t1 - 1 - i
                u = tl.load(u_ptr + row + t)
                dt_raw = tl.load(dt_ptr + row + t)
                if HAS_BIAS:
                    dt_raw = dt_raw + bias
                if SOFTPLUS:
                    dt = _softplus(dt_raw)
                else:
                    dt = dt_raw
                Bt = tl.load(B_row + t)
                g = tl.load(dy_ptr + row + t)
                h_t = tl.load(w_ptrs + (t - t0 + 1) * s_wt)
                h_prev = tl.load(w_ptrs + (t - t0) * s_wt)
                dh = dh + g[:, None] * tl.load(C_row + t)[None, :]  # now dh = dL/dh_t
                dA_t = tl.exp(dt[:, None] * A)
                tl.store(pB + t, tl.sum(dh * (dt * u)[:, None], axis=0))
                tl.store(pC + t, tl.sum(h_t * g[:, None], axis=0))
                dhB = tl.sum(dh * Bt[None, :], axis=1)
                du = dhB * dt
                if HAS_D:
                    du = du + Dv * g
                    dD_acc += g * u
                tmp = dh * dA_t * h_prev
                ddt = tl.sum(tmp * A, axis=1) + dhB * u
                dA_acc += tmp * dt[:, None]
                if SOFTPLUS:
                    ddt = ddt * tl.sigmoid(dt_raw)
                tl.store(du_ptr + row + t, du)
                tl.store(ddt_ptr + row + t, ddt)
                if HAS_BIAS:
                    db_acc += ddt
                dh = dh * dA_t                                      # dL/dh_{t-1} (before adding C_{t-1} g_{t-1})
            tl.debug_barrier()
        tl.store(dAp_ptr + pid_b * s_ab + offs_c[:, None] * s_ac + offs_n[None, :], dA_acc)
        tl.store(dDp_ptr + pid_b * s_vb + offs_c, dD_acc)
        tl.store(dbp_ptr + pid_b * s_vb + offs_c, db_acc)


class SelectiveScanTriton(torch.autograd.Function):
    """Autograd wrapper around the two Triton kernels (float32 inside, like the official kernel)."""
    CHUNK = 64

    @staticmethod
    def forward(ctx, u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False):
        u, delta, A = u.float().contiguous(), delta.float().contiguous(), A.float().contiguous()
        B, C = B.float().contiguous(), C.float().contiguous()
        has_D, has_bias = D is not None, delta_bias is not None
        Dc = D.float().contiguous() if has_D else u.new_zeros(1)
        bc = delta_bias.float().contiguous() if has_bias else u.new_zeros(1)
        b, KD, L = u.shape
        K, N = B.shape[1], A.shape[1]
        Dg = KD // K
        BD = next(bd for bd in (32, 16, 8, 4, 2, 1) if Dg % bd == 0)
        y = torch.empty_like(u)
        hck = torch.empty((b, KD, triton.cdiv(L, SelectiveScanTriton.CHUNK), N), device=u.device, dtype=torch.float32)
        _ss_fwd_kernel[(b, KD // BD)](
            u, delta, A, B, C, Dc, bc, y, hck, L, Dg,
            u.stride(0), u.stride(1), B.stride(0), B.stride(1), B.stride(2),
            hck.stride(0), hck.stride(1), hck.stride(2),
            N=N, BLOCK_D=BD, CHUNK=SelectiveScanTriton.CHUNK, HAS_D=has_D, HAS_BIAS=has_bias,
            SOFTPLUS=bool(delta_softplus))
        ctx.save_for_backward(u, delta, A, B, C, Dc, bc, hck)
        ctx.flags = (has_D, has_bias, bool(delta_softplus), BD)
        return y

    @staticmethod
    def backward(ctx, dy):
        u, delta, A, B, C, Dc, bc, hck = ctx.saved_tensors
        has_D, has_bias, softplus, BD = ctx.flags
        CH = SelectiveScanTriton.CHUNK
        dy = dy.float().contiguous()
        b, KD, L = u.shape
        K, N = B.shape[1], A.shape[1]
        Dg, ncb = KD // K, KD // BD
        f32 = dict(device=u.device, dtype=torch.float32)
        du, ddt = torch.empty_like(u), torch.empty_like(u)
        dAp, dDp, dbp = torch.empty((b, KD, N), **f32), torch.empty((b, KD), **f32), torch.empty((b, KD), **f32)
        dBp, dCp = torch.empty((b, ncb, N, L), **f32), torch.empty((b, ncb, N, L), **f32)
        hbuf = torch.empty((b, KD, CH + 1, N), **f32)
        _ss_bwd_kernel[(b, ncb)](
            u, delta, A, B, C, Dc, bc, hck, dy, du, ddt, dAp, dBp, dCp, dDp, dbp, hbuf, L, Dg,
            u.stride(0), u.stride(1), B.stride(0), B.stride(1), B.stride(2),
            hck.stride(0), hck.stride(1), hck.stride(2), dBp.stride(0), dBp.stride(1), dBp.stride(2),
            hbuf.stride(0), hbuf.stride(1), hbuf.stride(2), dAp.stride(0), dAp.stride(1), dDp.stride(0),
            N=N, BLOCK_D=BD, CHUNK=CH, HAS_D=has_D, HAS_BIAS=has_bias, SOFTPLUS=softplus)
        dB = dBp.view(b, K, ncb // K, N, L).sum(2)                  # B and C are shared by all channels of a direction
        dC = dCp.view(b, K, ncb // K, N, L).sum(2)
        return (du, ddt, dAp.sum(0), dB, dC,
                dDp.sum(0) if has_D else None, dbp.sum(0) if has_bias else None, None)


SCAN_BACKEND_USED = "torch"     # chosen in the next cell
_mamba_ssm_scan = None


def selective_scan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False):
    """The S6 scan used by the model; dispatches to the backend chosen below."""
    if SCAN_BACKEND_USED == "triton" and u.is_cuda:
        return SelectiveScanTriton.apply(u, delta, A, B, C, D, delta_bias, delta_softplus)
    if SCAN_BACKEND_USED == "mamba_ssm" and u.is_cuda:
        return _mamba_ssm_scan(u.contiguous(), delta.contiguous(), A.contiguous(), B.contiguous(), C.contiguous(),
                               D, None, delta_bias, delta_softplus)
    return selective_scan_torch(u, delta, A, B, C, D, delta_bias, delta_softplus)


def choose_scan_backend(device):
    """'triton' on a recent NVIDIA GPU (fast), else 'torch' (any device). Returns the name."""
    global SCAN_BACKEND_USED
    ok = device == "cuda" and HAS_TRITON and torch.cuda.get_device_capability()[0] >= 7
    SCAN_BACKEND_USED = "triton" if ok else "torch"
    return SCAN_BACKEND_USED


# ---- VSS block, SS2D and Mamba-UNet (04, Section 4.2.3) ----
class DropPath(nn.Module):
    """Stochastic depth: drop the whole residual branch for a random subset of the batch (timm)."""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class SS2D(nn.Module):
    """2D selective scan (VMamba): in_proj -> depth-wise conv -> SiLU -> 4-direction S6 -> sum -> LayerNorm
    -> times SiLU(gate) -> out_proj. Each direction has its own x_proj, dt_proj, A and D."""
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, dt_rank="auto", dt_min=0.001, dt_max=0.1,
                 dt_scale=1.0, dt_init_floor=1e-4, dropout=0.0, conv_bias=True, bias=False):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        K = 4
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv2d = nn.Conv2d(self.d_inner, self.d_inner, kernel_size=d_conv, padding=(d_conv - 1) // 2,
                                groups=self.d_inner, bias=conv_bias)
        self.act = nn.SiLU()
        x_proj = [nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False) for _ in range(K)]
        self.x_proj_weight = nn.Parameter(torch.stack([l.weight for l in x_proj], 0))      # (K, R + 2N, d_inner)
        dt_projs = [self._dt_init(self.dt_rank, self.d_inner, dt_scale, dt_min, dt_max, dt_init_floor) for _ in range(K)]
        self.dt_projs_weight = nn.Parameter(torch.stack([l.weight for l in dt_projs], 0))  # (K, d_inner, R)
        self.dt_projs_bias = nn.Parameter(torch.stack([l.bias for l in dt_projs], 0))      # (K, d_inner)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(K * self.d_inner, 1)
        self.A_logs = nn.Parameter(torch.log(A))         # S4D-Real: A = -exp(A_logs) = -(1, 2, ..., N)
        self.Ds = nn.Parameter(torch.ones(K * self.d_inner))
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    @staticmethod
    def _dt_init(dt_rank, d_inner, dt_scale, dt_min, dt_max, dt_init_floor):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        std = dt_rank ** -0.5 * dt_scale
        nn.init.uniform_(dt_proj.weight, -std, std)
        dt = torch.exp(torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        with torch.no_grad():
            dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))      # inverse softplus: softplus(bias) = dt
        return dt_proj

    def forward_core(self, x):                     # x: (B, d_inner, H, W)
        B, D, H, W = x.shape
        L, K = H * W, 4
        x_hwwh = torch.stack([x.view(B, -1, L), x.transpose(2, 3).contiguous().view(B, -1, L)], dim=1)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)            # (B, 4, d_inner, L): cross-scan
        x_dbl = torch.einsum("bkdl,kcd->bkcl", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_projs_weight)
        out_y = selective_scan(
            xs.float().reshape(B, -1, L), dts.contiguous().float().reshape(B, -1, L),
            -torch.exp(self.A_logs.float()), Bs.float().contiguous(), Cs.float().contiguous(), self.Ds.float(),
            delta_bias=self.dt_projs_bias.float().view(-1), delta_softplus=True,
        ).view(B, K, -1, L)
        inv_y = torch.flip(out_y[:, 2:4], dims=[-1])                               # cross-merge: undo the orders
        wh_y = out_y[:, 1].view(B, -1, W, H).transpose(2, 3).contiguous().view(B, -1, L)
        invwh_y = inv_y[:, 1].view(B, -1, W, H).transpose(2, 3).contiguous().view(B, -1, L)
        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x):                          # x: (B, H, W, C)
        B, H, W, C = x.shape
        x, z = self.in_proj(x).chunk(2, dim=-1)
        x = self.act(self.conv2d(x.permute(0, 3, 1, 2).contiguous()))
        y1, y2, y3, y4 = self.forward_core(x)
        y = (y1 + y2 + y3 + y4).transpose(1, 2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y) * F.silu(z)
        out = self.out_proj(y)
        return self.dropout(out) if self.dropout is not None else out


class VSSBlock(nn.Module):
    def __init__(self, hidden_dim, drop_path=0.0, norm_layer=nn.LayerNorm, attn_drop_rate=0.0, d_state=16):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        return x + self.drop_path(self.self_attention(self.ln_1(x)))


class PatchEmbed2D(nn.Module):
    """Patch partition into 4x4 patches + linear embedding (= a 4x4 convolution with stride 4) + LayerNorm."""
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=nn.LayerNorm):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)       # (B, H/4, W/4, C)
        return self.norm(x) if self.norm is not None else x


class PatchMerging2D(nn.Module):
    """Concatenate each 2x2 neighbourhood (4C), LayerNorm, Linear to 2C: half the resolution, twice the channels."""
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        x0, x1 = x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :]
        x2, x3 = x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]
        return self.reduction(self.norm(torch.cat([x0, x1, x2, x3], dim=-1)))


def _to_pixels(x, p):
    """(B, H, W, p*p*c) -> (B, H*p, W*p, c), i.e. einops 'b h w (p1 p2 c) -> b (h p1) (w p2) c'."""
    B, H, W, C = x.shape
    c = C // (p * p)
    return x.view(B, H, W, p, p, c).permute(0, 1, 3, 2, 4, 5).reshape(B, H * p, W * p, c)


class PatchExpand(nn.Module):
    """Linear (C -> 2C), rearranged to 2x2 pixels of C/2 channels, LayerNorm: twice the resolution, half the channels."""
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.expand = nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x):
        return self.norm(_to_pixels(self.expand(x), 2))


class FinalPatchExpandX4(nn.Module):
    """Linear (C -> 16C), rearranged to 4x4 pixels of C channels, LayerNorm: back to the input resolution."""
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim_scale = dim_scale
        self.expand = nn.Linear(dim, dim_scale * dim_scale * dim, bias=False)
        self.norm = norm_layer(dim)

    def forward(self, x):
        return self.norm(_to_pixels(self.expand(x), self.dim_scale))


def _run_blocks(blocks, x, use_checkpoint):
    for blk in blocks:
        if use_checkpoint and x.requires_grad:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
        else:
            x = blk(x)
    return x


class VSSLayer(nn.Module):
    """Encoder stage: `depth` VSS blocks, then (optionally) patch merging."""
    def __init__(self, dim, depth, drop_path, norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 d_state=16, attn_drop=0.0):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([VSSBlock(dim, drop_path[i], norm_layer, attn_drop, d_state) for i in range(depth)])
        self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample is not None else None

    def forward(self, x):
        x = _run_blocks(self.blocks, x, self.use_checkpoint)
        return self.downsample(x) if self.downsample is not None else x


class VSSLayerUp(nn.Module):
    """Decoder stage: `depth` VSS blocks, then (optionally) patch expanding."""
    def __init__(self, dim, depth, drop_path, norm_layer=nn.LayerNorm, upsample=None, use_checkpoint=False,
                 d_state=16, attn_drop=0.0):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([VSSBlock(dim, drop_path[i], norm_layer, attn_drop, d_state) for i in range(depth)])
        self.upsample = upsample(dim=dim, dim_scale=2, norm_layer=norm_layer) if upsample is not None else None

    def forward(self, x):
        x = _run_blocks(self.blocks, x, self.use_checkpoint)
        return self.upsample(x) if self.upsample is not None else x


class MambaUNet(nn.Module):
    """Mamba-UNet (Wang et al., 2024): a U-shaped network built only from VSS blocks (Fig. 2 of the paper)."""
    def __init__(self, in_chans=1, num_classes=1, patch_size=4, embed_dim=96, depths=(2, 2, 2, 2), d_state=16,
                 drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.1, norm_layer=nn.LayerNorm,
                 use_checkpoint=False, gray_to_rgb=True):
        super().__init__()
        self.num_layers = len(depths)
        self.gray_to_rgb = gray_to_rgb and in_chans == 1
        dims = [embed_dim * 2 ** i for i in range(self.num_layers)]                 # 96, 192, 384, 768
        self.patch_embed = PatchEmbed2D(patch_size, 3 if self.gray_to_rgb else in_chans, embed_dim, norm_layer)
        self.pos_drop = nn.Dropout(drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth, rising with depth
        self.layers = nn.ModuleList()                                              # encoder stages + bottleneck
        for i in range(self.num_layers):
            self.layers.append(VSSLayer(
                dims[i], depths[i], dpr[sum(depths[:i]):sum(depths[:i + 1])], norm_layer,
                downsample=PatchMerging2D if i < self.num_layers - 1 else None,
                use_checkpoint=use_checkpoint, d_state=d_state, attn_drop=attn_drop_rate))
        self.layers_up = nn.ModuleList()                                           # decoder stages
        self.concat_back_dim = nn.ModuleList()                                     # Linear after each skip concat
        for i in range(self.num_layers):
            j = self.num_layers - 1 - i
            self.concat_back_dim.append(nn.Linear(2 * dims[j], dims[j]) if i > 0 else nn.Identity())
            if i == 0:
                self.layers_up.append(PatchExpand(dims[j], dim_scale=2, norm_layer=norm_layer))
            else:
                self.layers_up.append(VSSLayerUp(
                    dims[j], depths[j], dpr[sum(depths[:j]):sum(depths[:j + 1])], norm_layer,
                    upsample=PatchExpand if i < self.num_layers - 1 else None,
                    use_checkpoint=use_checkpoint, d_state=d_state, attn_drop=attn_drop_rate))
        self.norm = norm_layer(dims[-1])
        self.norm_up = norm_layer(embed_dim)
        self.up = FinalPatchExpandX4(embed_dim, dim_scale=patch_size, norm_layer=norm_layer)
        self.output = nn.Conv2d(embed_dim, num_classes, kernel_size=1, bias=False)  # linear projection to the classes
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):                           # x: (B, 1, H, W), H and W divisible by 32
        if self.gray_to_rgb and x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = self.pos_drop(self.patch_embed(x))      # (B, H/4, W/4, C)
        skips = []
        for layer in self.layers:
            skips.append(x)                         # what enters each stage is its skip connection
            x = layer(x)
        x = self.norm(x)                            # bottleneck output, (B, H/32, W/32, 8C)
        for i, layer_up in enumerate(self.layers_up):
            if i > 0:
                x = self.concat_back_dim[i](torch.cat([x, skips[self.num_layers - 1 - i]], dim=-1))
            x = layer_up(x)
        x = self.up(self.norm_up(x))                # (B, H, W, C)
        return self.output(x.permute(0, 3, 1, 2))   # logits (B, num_classes, H, W)


# ---- our changes: continuous scans, direction gate, convolutional high-resolution stages (04, Section 4.3) ----
_SCAN_ORDERS = {}


def scan_orders(kind, H, W, device):
    """(perm, inv) for the K scans of an H x W map: perm[k, s] = pixel (row-major index) visited at step s of scan k.
    raster4: VMamba's cross-scan (rows, columns, both reversed). snake4: the same two directions as continuous snakes.
    snake8: snake4 plus the two diagonal zig-zags. Every scan is also run backwards (the second half of the K scans)."""
    key = (kind, H, W, str(device))
    if key not in _SCAN_ORDERS:
        idx = torch.arange(H * W).view(H, W)
        if kind == "raster4":                     # VMamba: rows, columns (and both reversed below)
            base = [idx.flatten(), idx.t().flatten()]
        elif kind in ("snake4", "snake8"):        # continuous scans: every step moves to a neighbouring pixel
            rows = idx.clone(); rows[1::2] = rows[1::2].flip(1)              # horizontal snake
            cols = idx.t().clone(); cols[1::2] = cols[1::2].flip(1)          # vertical snake
            base = [rows.flatten(), cols.flatten()]
            if kind == "snake8":
                def zigzag(a):                                               # diagonal snake (JPEG zig-zag order)
                    h, w = a.shape
                    out = []
                    for s in range(h + w - 1):
                        d = [a[i, s - i] for i in range(max(0, s - w + 1), min(h, s + 1))]
                        out += d if s % 2 == 0 else d[::-1]
                    return torch.stack(out)
                base += [zigzag(idx), zigzag(idx.flip(1))]
        else:
            raise ValueError(kind)
        perm = torch.stack(base + [b.flip(0) for b in base])                 # each order forwards and backwards
        _SCAN_ORDERS[key] = (perm.to(device), torch.argsort(perm, dim=1).to(device))
    return _SCAN_ORDERS[key]


# which VMamba direction each scan direction starts from when the pretrained weights are loaded
# (VMamba order: rows, columns, rows reversed, columns reversed; the diagonals start from rows / columns)
PRETRAINED_DIRECTION = {"raster4": [0, 1, 2, 3], "snake4": [0, 1, 2, 3], "snake8": [0, 1, 0, 1, 2, 3, 2, 3]}


class PermuteScan(torch.autograd.Function):
    """out[b, k, d, s] = x[b, k, d, idx[k, s]], where every row of idx is a permutation and inv is its inverse.
    The gradient of a permutation is the inverse permutation, so the backward pass is one more gather. (torch.gather's
    own backward is an atomic scatter-add, which made DGCS ~45% slower; the result is the same.)"""
    @staticmethod
    def forward(ctx, x, idx, inv):
        ctx.save_for_backward(inv)
        B, K, D, L = x.shape
        return torch.gather(x, 3, idx.view(1, K, 1, L).expand(B, K, D, L))

    @staticmethod
    def backward(ctx, grad):
        (inv,) = ctx.saved_tensors
        B, K, D, L = grad.shape
        return torch.gather(grad, 3, inv.view(1, K, 1, L).expand(B, K, D, L)), None, None


class ScanSS2D(nn.Module):
    """SS2D (VMamba, 4.2.3) with selectable scan orders and an optional direction gate.
    scan="raster4", gate=False reproduces VMamba's SS2D exactly (same parameters and names; checked numerically).
    gate=True: a 1x1 convolution gives every pixel one logit per scan direction, and the K directions are merged
    with these softmax weights instead of being summed. Zero-initialised, so it starts as the plain average."""
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, scan="snake8", gate=True,
                 dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4):
        super().__init__()
        self.scan, self.K = scan, (8 if scan == "snake8" else 4)
        K = self.K
        self.d_state, self.d_inner = d_state, int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv2d = nn.Conv2d(self.d_inner, self.d_inner, d_conv, padding=(d_conv - 1) // 2, groups=self.d_inner)
        self.act = nn.SiLU()
        x_proj = [nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False) for _ in range(K)]
        self.x_proj_weight = nn.Parameter(torch.stack([l.weight for l in x_proj], 0))
        dt_projs = [SS2D._dt_init(self.dt_rank, self.d_inner, 1.0, dt_min, dt_max, dt_init_floor) for _ in range(K)]
        self.dt_projs_weight = nn.Parameter(torch.stack([l.weight for l in dt_projs], 0))
        self.dt_projs_bias = nn.Parameter(torch.stack([l.bias for l in dt_projs], 0))
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(K * self.d_inner, 1)
        self.A_logs = nn.Parameter(torch.log(A))
        self.Ds = nn.Parameter(torch.ones(K * self.d_inner))
        self.gate = nn.Conv2d(self.d_inner, K, kernel_size=1) if gate else None
        if gate:                                            # zero init: uniform weights at the start
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):                                   # (B, H, W, C)
        B, H, W, _ = x.shape
        L, K, D = H * W, self.K, self.d_inner
        x, z = self.in_proj(x).chunk(2, dim=-1)
        x = self.act(self.conv2d(x.permute(0, 3, 1, 2).contiguous()))               # (B, D, H, W)
        perm, inv = scan_orders(self.scan, H, W, x.device)
        xs = PermuteScan.apply(x.flatten(2).unsqueeze(1).expand(B, K, D, L), perm, inv)   # (B, K, D, L) scan order
        x_dbl = torch.einsum("bkdl,kcd->bkcl", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_projs_weight)
        out = selective_scan(
            xs.float().view(B, -1, L), dts.contiguous().float().view(B, -1, L), -torch.exp(self.A_logs.float()),
            Bs.float().contiguous(), Cs.float().contiguous(), self.Ds.float(),
            delta_bias=self.dt_projs_bias.float().view(-1), delta_softplus=True).view(B, K, D, L)
        out = PermuteScan.apply(out, inv, perm)                                     # back to image order
        if self.gate is not None:                                                   # direction-gated merge
            with torch.autocast(device_type=x.device.type, enabled=False):         # float32: its gradients are tiny
                weights = torch.softmax(self.gate(x.float()).view(B, K, 1, L), dim=1)
            y = (out * weights).sum(1)
        else:                                                                       # VMamba: plain sum
            y = out.sum(1)
        y = y.transpose(1, 2).contiguous().view(B, H, W, D)
        return self.out_proj(self.out_norm(y) * F.silu(z))


class ConvGN(nn.Module):
    """Two 3x3 convolutions, each followed by GroupNorm and GELU (the convolutional high-resolution stages)."""
    def __init__(self, cin, cout, groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout), nn.GELU())

    def forward(self, x):
        return self.block(x)


class MambaUNetPlus(MambaUNet):
    """Mamba-UNet (4.2, unchanged) with our two architecture changes, each of which can be switched off:
    * hires: convolutional stages at full and 1/2 resolution. An encoder (two ConvGN blocks on the grey image, at 1/1 and
      1/2) and a decoder (2x2 up-convolution + ConvGN at 1/2, then at 1/1, each with the encoder's skip) take Mamba-UNet's
      1/4-resolution decoder output to full resolution. They replace its single linear 4x4 patch expanding.
    * scan / gate: every VSS block uses ScanSS2D. scan="raster4", gate=False is VMamba's SS2D, i.e. plain Mamba-UNet.
    With both off, the network is exactly Mamba-UNet (same parameters, same output)."""
    def __init__(self, scan="raster4", gate=False, stage1_scan=None, hires=False, hires_ch=32, **kwargs):
        super().__init__(**kwargs)
        self.scan, self.use_gate, self.use_hires = scan, gate, hires
        embed_dim = self.norm_up.normalized_shape[0]
        if scan != "raster4" or gate:
            for blk in self.modules():
                if isinstance(blk, VSSBlock):
                    dim = blk.ln_1.normalized_shape[0]
                    kind = stage1_scan if (stage1_scan and dim == embed_dim) else scan   # dim == embed_dim: 1/4 stage
                    ss2d = ScanSS2D(dim, d_state=kwargs.get("d_state", 16), scan=kind, gate=gate)
                    ss2d.apply(MambaUNet._init_weights)          # same initialisation as the SS2D it replaces
                    blk.self_attention = ss2d
        if hires:
            c1, c2, num_classes = hires_ch, 2 * hires_ch, self.output.out_channels
            self.conv_enc1 = ConvGN(1 if self.gray_to_rgb else kwargs.get("in_chans", 1), c1)    # 1/1  (320 x 320)
            self.conv_enc2 = ConvGN(c1, c2)                                                      # 1/2  (160 x 160)
            self.conv_up2 = nn.ConvTranspose2d(embed_dim, c2, kernel_size=2, stride=2)          # 1/4 -> 1/2
            self.conv_dec2 = ConvGN(2 * c2, c2)
            self.conv_up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)                 # 1/2 -> 1/1
            self.conv_dec1 = ConvGN(2 * c1, c1)
            self.conv_head = nn.Conv2d(c1, num_classes, kernel_size=1)
            del self.up, self.output                     # the 4x4 patch expanding and its 1x1 projection are replaced

    def forward(self, x):                           # as MambaUNet.forward, with the convolutional stages at the ends
        x_in = x
        if self.gray_to_rgb and x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = self.pos_drop(self.patch_embed(x))
        skips = []
        for layer in self.layers:
            skips.append(x)
            x = layer(x)
        x = self.norm(x)
        for i, layer_up in enumerate(self.layers_up):
            if i > 0:
                x = self.concat_back_dim[i](torch.cat([x, skips[self.num_layers - 1 - i]], dim=-1))
            x = layer_up(x)
        x = self.norm_up(x)                                            # (B, H/4, W/4, C)
        if not self.use_hires:
            return self.output(self.up(x).permute(0, 3, 1, 2))         # Mamba-UNet: 4x4 patch expanding, 1x1 projection
        e1 = self.conv_enc1(x_in)                                      # convolutional high-resolution stages
        e2 = self.conv_enc2(F.max_pool2d(e1, 2))
        d2 = self.conv_dec2(torch.cat([self.conv_up2(x.permute(0, 3, 1, 2)), e2], dim=1))
        d1 = self.conv_dec1(torch.cat([self.conv_up1(d2), e1], dim=1))
        return self.conv_head(d1)


PAPER_CLASSES = {"RonnebergerUNet": RonnebergerUNet, "MambaUNet": MambaUNet, "MambaUNetPlus": MambaUNetPlus}
