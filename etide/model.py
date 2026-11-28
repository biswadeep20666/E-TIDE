"""E-TIDE network: shared encoder -> TIDE interaction core -> decoder (Sec. III-B, Fig. 1).

Shapes (eTraM, 10 -> 10):
    X  : [B, T_in, 2, H, W]            polarity-separated event occurrence maps
    e_t: [B*T_in, C_s, H', W']         per-step encoder features (Eq. 5)
    Z  : [B, D, H', W'], D = T_in*C_s  time packed into channels (Eq. 6)
    Z+ : [B, D, H', W']                output of the interaction core C(.) (Eq. 7)
    S  : [B, T_out, 2, H, W]           future logits, Y_hat = sigmoid(S)
"""

import math

import torch
from torch import nn


# ----------------------------------------------------------------------------
# Generic layers
# ----------------------------------------------------------------------------
class DropPath(nn.Module):
    """Stochastic depth: drops the whole residual branch per sample."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep_prob)
        return x * mask.div_(keep_prob)

    def extra_repr(self):
        return f"drop_prob={self.drop_prob:.3f}"


class ConvBlock(nn.Module):
    """Conv -> GroupNorm -> SiLU.

    mode: 'same' (stride 1), 'down' (stride 2) or 'up' (conv + PixelShuffle x2).
    """

    def __init__(self, c_in, c_out, kernel_size=3, mode="same"):
        super().__init__()
        stride = 2 if mode == "down" else 1
        padding = (kernel_size - stride + 1) // 2
        if mode == "up":
            self.conv = nn.Sequential(
                nn.Conv2d(c_in, c_out * 4, kernel_size, stride=1, padding=padding),
                nn.PixelShuffle(2),
            )
        else:
            self.conv = nn.Conv2d(c_in, c_out, kernel_size, stride=stride, padding=padding)
        self.norm = nn.GroupNorm(2, c_out)
        self.act = nn.SiLU()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


def resampling_pattern(n_s):
    """Which of the n_s encoder layers are strided: [same, down, same, down, ...]."""
    if n_s < 2 or n_s % 2:
        raise ValueError(f"n_s must be an even number >= 2, got {n_s}")
    return [i % 2 == 1 for i in range(n_s)]


# ----------------------------------------------------------------------------
# Encoder / decoder
# ----------------------------------------------------------------------------
class EventEncoder(nn.Module):
    """Shared per-step encoder Enc(.) (Eq. 5): x_t [2, H, W] -> e_t [C_s, H', W'].

    Returns the latent e_t and the full-resolution features of the first layer,
    which the decoder adds back before its last layer.
    """

    def __init__(self, in_channels, c_s, n_s, kernel_size=3):
        super().__init__()
        self.layers = nn.ModuleList([
            ConvBlock(in_channels if i == 0 else c_s, c_s, kernel_size,
                      mode="down" if down else "same")
            for i, down in enumerate(resampling_pattern(n_s))
        ])

    def forward(self, x):
        skip = self.layers[0](x)
        e = skip
        for layer in self.layers[1:]:
            e = layer(e)
        return e, skip


class EventDecoder(nn.Module):
    """Decoder Dec(.) (Eq. 7): per-step features [C_s, H', W'] -> logits [2, H, W]."""

    def __init__(self, c_s, out_channels, n_s, kernel_size=3):
        super().__init__()
        self.layers = nn.ModuleList([
            ConvBlock(c_s, c_s, kernel_size, mode="up" if up else "same")
            for up in reversed(resampling_pattern(n_s))
        ])
        self.readout = nn.Conv2d(c_s, out_channels, 1)

    def forward(self, h, skip):
        for layer in self.layers[:-1]:
            h = layer(h)
        h = self.layers[-1](h + skip)
        return self.readout(h)


# ----------------------------------------------------------------------------
# TIDE block (Sec. III-C, Fig. 2)
# ----------------------------------------------------------------------------
class StaticMixing(nn.Module):
    """Large-kernel depthwise mixing (Eqs. 8-10).

    A1 = DWConv_k1(U);  A2 = DWConv^{dil(rho)}_k2(A1);  F = PWConv(A2)
    """

    def __init__(self, dim, k1=5, k2=7, dilation=3):
        super().__init__()
        self.large_kernel_dw = nn.Conv2d(dim, dim, k1, padding=(k1 - 1) // 2, groups=dim)
        self.dilated_dw = nn.Conv2d(dim, dim, k2, padding=dilation * (k2 - 1) // 2,
                                    dilation=dilation, groups=dim)
        self.pointwise = nn.Conv2d(dim, dim, 1)

    def forward(self, u):
        return self.pointwise(self.dilated_dw(self.large_kernel_dw(u)))


GATE_POOLING = ("global", "activity")


class DynamicGating(nn.Module):
    """Channel gate g = sigmoid(W2 relu(W1 Pool(U))) (Eq. 14), g in [B, D, 1, 1].

    pooling='global'  : average of U over all (H', W') locations.
    pooling='activity': activity-masked pooling (Eqs. 11-13); average of U over the
                        locations whose activity m = mean_j |U_j| is >= its q-quantile.
    """

    def __init__(self, dim, reduction=16, pooling="global", quantile=0.98, eps=1e-6):
        super().__init__()
        if pooling not in GATE_POOLING:
            raise ValueError(f"Unknown gate pooling '{pooling}', expected one of {GATE_POOLING}")
        self.pooling = pooling
        self.quantile = float(quantile)
        self.eps = float(eps)
        hidden = dim // max(dim // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),   # W1
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim, bias=False),   # W2
            nn.Sigmoid(),
        )

    def pool(self, u):
        """Spatial pooling of U over (H', W') -> [B, D]."""
        if self.pooling == "global":
            return u.mean(dim=(2, 3))
        b, _, h, w = u.shape
        m = u.detach().abs().mean(dim=1).flatten(1)                      # Eq. 11: [B, H'W']
        delta = torch.quantile(m, self.quantile, dim=1, keepdim=True)    # Eq. 12
        mask = (m >= delta).to(u.dtype).view(b, 1, h, w)                 # M
        return (u * mask).sum(dim=(2, 3)) / (mask.sum(dim=(2, 3)) + self.eps)  # Eq. 13

    def forward(self, u):
        b, d = u.shape[:2]
        return self.mlp(self.pool(u)).view(b, d, 1, 1)

    def extra_repr(self):
        return f"pooling={self.pooling}" + (f", q={self.quantile}" if self.pooling == "activity" else "")


class TIDE(nn.Module):
    """TIDE module: static mixing and dynamic gating fused by a multiplicative interaction.

    U = GELU(PW_in(x));  F = StaticMixing(U);  g = DynamicGating(U)
    TIDE(x) = PW_out(g * F * U) + x
    """

    def __init__(self, dim, k1=5, k2=7, dilation=3, gate_reduction=16,
                 gate_pooling="global", activity_quantile=0.98):
        super().__init__()
        self.proj_in = nn.Conv2d(dim, dim, 1)
        self.act = nn.GELU()
        self.static_mixing = StaticMixing(dim, k1, k2, dilation)
        self.dynamic_gating = DynamicGating(dim, gate_reduction, gate_pooling, activity_quantile)
        self.proj_out = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        u = self.act(self.proj_in(x))
        f = self.static_mixing(u)
        g = self.dynamic_gating(u)
        return self.proj_out(g * f * u) + x


class ConvFFN(nn.Module):
    """FFN: pointwise -> 3x3 depthwise -> GELU -> pointwise, expansion ratio e."""

    def __init__(self, dim, ratio=8.0, drop=0.0):
        super().__init__()
        hidden = int(dim * ratio)
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class TIDEBlock(nn.Module):
    """Pre-norm residual block with layer scale and stochastic depth (Eqs. 16-17).

    U'  = U  + DropPath(gamma_tide * TIDE(Norm(U)))
    U+  = U' + DropPath(gamma_ffn  * FFN(Norm(U')))

    An optional 1x1 `transition` maps the block output from `dim` to `out_dim`.
    """

    def __init__(self, dim, out_dim, k1=5, k2=7, dilation=3, gate_reduction=16,
                 ffn_ratio=8.0, drop=0.0, drop_path=0.0, layer_scale_init=1e-2,
                 gate_pooling="global", activity_quantile=0.98):
        super().__init__()
        self.norm_tide = nn.BatchNorm2d(dim)
        self.tide = TIDE(dim, k1, k2, dilation, gate_reduction, gate_pooling, activity_quantile)
        self.gamma_tide = nn.Parameter(layer_scale_init * torch.ones(dim))

        self.norm_ffn = nn.BatchNorm2d(dim)
        self.ffn = ConvFFN(dim, ffn_ratio, drop)
        self.gamma_ffn = nn.Parameter(layer_scale_init * torch.ones(dim))

        self.drop_path = DropPath(drop_path)
        self.transition = nn.Conv2d(dim, out_dim, 1) if out_dim != dim else nn.Identity()

        for m in self.ffn.modules():
            if isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
                nn.init.normal_(m.weight, 0.0, math.sqrt(2.0 / fan_out))
                nn.init.zeros_(m.bias)

    def forward(self, u):
        u = u + self.drop_path(self.gamma_tide.view(1, -1, 1, 1) * self.tide(self.norm_tide(u)))
        u = u + self.drop_path(self.gamma_ffn.view(1, -1, 1, 1) * self.ffn(self.norm_ffn(u)))
        return self.transition(u)


class TIDEInteractionCore(nn.Module):
    """Interaction core C(.): a stack of N_T TIDE blocks on the packed tensor Z.

    Channel widths: D -> core_dim -> ... -> core_dim -> D. Stochastic depth grows
    linearly from 0.01 to `drop_path` over the blocks.
    """

    def __init__(self, d, core_dim, n_t, k1=5, k2=7, dilation=3, gate_reduction=16,
                 ffn_ratio=8.0, drop=0.0, drop_path=0.2, layer_scale_init=1e-2,
                 gate_pooling="global", activity_quantile=0.98):
        super().__init__()
        if n_t < 2:
            raise ValueError(f"n_t must be >= 2, got {n_t}")
        dpr = torch.linspace(1e-2, drop_path, n_t).tolist()
        dims = [d] + [core_dim] * (n_t - 1) + [d]
        self.blocks = nn.ModuleList([
            TIDEBlock(dims[i], dims[i + 1], k1, k2, dilation, gate_reduction,
                      ffn_ratio, drop, dpr[i], layer_scale_init, gate_pooling, activity_quantile)
            for i in range(n_t)
        ])

    def forward(self, z):
        for block in self.blocks:
            z = block(z)
        return z


# ----------------------------------------------------------------------------
# Full model
# ----------------------------------------------------------------------------
def pack_time(e, batch, t):
    """phi(.): [B*T, C_s, H', W'] -> [B, T*C_s, H', W'] (Eq. 6)."""
    _, c, h, w = e.shape
    return e.reshape(batch, t * c, h, w)


def unpack_time(z, batch, t):
    """Inverse of `pack_time`: [B, T*C_s, H', W'] -> [B*T, C_s, H', W']."""
    _, d, h, w = z.shape
    return z.reshape(batch * t, d // t, h, w)


class ETIDE(nn.Module):
    """E-TIDE: S_hat = Dec(C(Enc(X))) (Eq. 4). Returns logits; Y_hat = sigmoid(S_hat)."""

    def __init__(self, t_in=10, in_channels=2, c_s=8, n_s=2, enc_kernel=3, dec_kernel=3,
                 core_dim=64, n_t=4, k1=5, k2=7, dilation=3, gate_reduction=16,
                 ffn_ratio=8.0, drop=0.0, drop_path=0.2, layer_scale_init=1e-2,
                 gate_pooling="global", activity_quantile=0.98):
        super().__init__()
        self.t_in = t_in
        self.encoder = EventEncoder(in_channels, c_s, n_s, enc_kernel)
        self.core = TIDEInteractionCore(t_in * c_s, core_dim, n_t, k1, k2, dilation,
                                        gate_reduction, ffn_ratio, drop, drop_path,
                                        layer_scale_init, gate_pooling, activity_quantile)
        self.decoder = EventDecoder(c_s, in_channels, n_s, dec_kernel)

    def forward(self, x):
        """x: [B, T_in, 2, H, W] -> logits [B, T_in, 2, H, W] (T_out = T_in)."""
        b, t, c, h, w = x.shape
        e, skip = self.encoder(x.reshape(b * t, c, h, w))
        z = self.core(pack_time(e, b, t))
        logits = self.decoder(unpack_time(z, b, t), skip)
        return logits.reshape(b, t, c, h, w)


# Model sizes: C_s (per-step channels), n_s (encoder/decoder layers), core width, N_T (TIDE blocks).
MODEL_SIZES = {
    "normal": {"c_s": 8, "n_s": 2, "core_dim": 64, "n_t": 4},     # 0.43M parameters, H' = H / 2
    "large": {"c_s": 64, "n_s": 4, "core_dim": 512, "n_t": 8},    # 44.7M parameters, H' = H / 4
}


def resolve_model_size(model_cfg):
    """Return (size, architecture keys) for model_cfg['size'] (default 'normal').

    Explicit c_s / n_s / core_dim / n_t entries are allowed only if they agree with the size.
    """
    size = str(model_cfg.get("size", "normal")).lower()
    if size not in MODEL_SIZES:
        raise ValueError(f"Unknown model size '{size}', expected one of {tuple(MODEL_SIZES)}")
    arch = MODEL_SIZES[size]
    for key, value in arch.items():
        if key in model_cfg and int(model_cfg[key]) != value:
            raise ValueError(f"model.{key}={model_cfg[key]} conflicts with model.size={size} "
                             f"({key}={value}); remove model.{key} or change model.size")
    return size, dict(arch)


def build_model(cfg):
    """Build E-TIDE from a full config dict (uses cfg['data']['t_in'] and cfg['model'])."""
    m = cfg["model"]
    _, arch = resolve_model_size(m)
    return ETIDE(
        t_in=int(cfg["data"]["t_in"]),
        in_channels=int(m["in_channels"]),
        **arch,
        enc_kernel=int(m["enc_kernel"]),
        dec_kernel=int(m["dec_kernel"]),
        k1=int(m["k1"]),
        k2=int(m["k2"]),
        dilation=int(m["dilation"]),
        gate_reduction=int(m["gate_reduction"]),
        ffn_ratio=float(m["ffn_ratio"]),
        drop=float(m["drop"]),
        drop_path=float(m["drop_path"]),
        layer_scale_init=float(m["layer_scale_init"]),
        gate_pooling=str(m.get("gate_pooling", "global")).lower(),
        activity_quantile=float(m.get("activity_quantile", 0.98)),
    )
