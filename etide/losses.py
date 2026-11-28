"""Training objective (Sec. III-D): L = L_base + alpha_DDR * L_DDR (Eq. 23).

The network output S is turned into the prediction Y_hat according to the data:
    occurrence maps : Y_hat = sigmoid(S)   (S are logits)
    event histograms: Y_hat = S            (direct regression of normalised counts)

L_base is selected with `loss.type`:
    plfl     polarity-aware focal loss on the logits S (Eqs. 18-19)               occurrence maps
    focal    standard sigmoid focal loss on the logits S (Lin et al., 2017)       occurrence maps
    bce      binary cross-entropy on the logits S, optional positive weight      occurrence maps
    dice     soft Dice loss on Y_hat                                              occurrence maps
    iou      soft IoU (Jaccard) loss on Y_hat                                     occurrence maps
    mse      mean squared error between Y_hat and Y                               both
    l1       mean absolute error between Y_hat and Y                              both
    l1_ssim  (1 - w) * L1 + w * clamp((1 - SSIM) / 2, 0, 1) between Y_hat and Y   both
L_DDR is computed on the network output S.
"""

import torch
import torch.nn.functional as F
from torch import nn

LOSS_TYPES = ("plfl", "focal", "bce", "dice", "iou", "mse", "l1", "l1_ssim")
LOSS_NAMES = {"plfl": "pol-FL", "focal": "Focal", "bce": "BCE", "dice": "Dice", "iou": "Soft-IoU",
              "mse": "MSE", "l1": "L1", "l1_ssim": "L1+SSIM"}
BINARY_ONLY_LOSSES = ("plfl", "focal", "bce", "dice", "iou")  # need binary occurrence targets
LOGIT_LOSSES = ("plfl", "focal", "bce")                        # computed on the logits S


def _binary(target, like):
    return (target > 0.5).to(like.dtype)


def focal_elementwise(logits, target, alpha, gamma):
    """Per-element sigmoid focal loss, in the numerically stable BCE-with-logits form."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    return alpha_t * ce * (1 - p_t) ** gamma


class FocalLoss(nn.Module):
    """Standard sigmoid focal loss, averaged over all elements (both polarities alike)."""

    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits, target):
        return focal_elementwise(logits, _binary(target, logits), self.alpha, self.gamma).mean()


class PolarityAwareFocalLoss(nn.Module):
    """Polarity-aware weighted focal loss (Eqs. 18-19).

    Per-element focal loss with balance `alpha` and focusing `gamma`, weighted per
    polarity channel by (lambda_+, lambda_-) (normalised to sum to 1), summed over
    channels and averaged over batch, time and pixels.
    """

    def __init__(self, alpha=0.75, gamma=2.0, polarity_weights=(0.5, 0.5)):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        w = torch.as_tensor(polarity_weights, dtype=torch.float32)
        self.register_buffer("polarity_weights", w / w.sum(), persistent=False)

    def forward(self, logits, target):
        """logits, target: [B, T, 2, H, W]; target is binarised at 0.5."""
        focal = focal_elementwise(logits, _binary(target, logits), self.alpha, self.gamma)
        lam = self.polarity_weights.view(1, 1, -1, 1, 1)
        return (focal * lam).sum(dim=2).mean()


class BCELoss(nn.Module):
    """Binary cross-entropy on logits; pos_weight > 1 up-weights the (rare) event pixels."""

    def __init__(self, pos_weight=1.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)), persistent=False)

    def forward(self, logits, target):
        return F.binary_cross_entropy_with_logits(logits, _binary(target, logits),
                                                  pos_weight=self.pos_weight)


class SoftDiceLoss(nn.Module):
    """1 - soft Dice between Y_hat and the binary target, per sample, averaged over the batch."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, pred, target):
        p = pred.flatten(1)
        t = _binary(target, pred).flatten(1)
        inter = (p * t).sum(1)
        dice = (2 * inter + self.smooth) / (p.sum(1) + t.sum(1) + self.smooth)
        return 1 - dice.mean()


class SoftIoULoss(nn.Module):
    """1 - soft IoU (Jaccard) between Y_hat and the binary target, per sample, averaged."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, pred, target):
        p = pred.flatten(1)
        t = _binary(target, pred).flatten(1)
        inter = (p * t).sum(1)
        union = p.sum(1) + t.sum(1) - inter
        return 1 - ((inter + self.smooth) / (union + self.smooth)).mean()


def ssim(x, y, window, data_range=1.0):
    """Mean SSIM (Wang et al., 2004) over all images and channels.

    x, y: [N, C, H, W] in [0, data_range]; window: 1-D Gaussian (separable, zero padding,
    so the SSIM map keeps the full H x W size).
    """
    c = x.shape[1]
    k = window.numel()
    kh = window.view(1, 1, 1, k).expand(c, 1, 1, k)
    kv = window.view(1, 1, k, 1).expand(c, 1, k, 1)

    def blur(t):
        t = F.conv2d(t, kh, padding=(0, k // 2), groups=c)
        return F.conv2d(t, kv, padding=(k // 2, 0), groups=c)

    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x ** 2
    var_y = blur(y * y) - mu_y ** 2
    cov_xy = blur(x * y) - mu_x * mu_y
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / \
        ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
    return s.mean()


class L1SSIMLoss(nn.Module):
    """(1 - w) * |Y_hat - Y| + w * clamp((1 - SSIM(Y_hat, Y)) / 2, 0, 1).

    w = ssim_weight in [0, 1]. SSIM uses an 11x11 Gaussian window (sigma 1.5), population
    covariance and zero padding, per frame and polarity channel, with data range 1.
    """

    def __init__(self, ssim_weight=0.5, window_size=11, sigma=1.5):
        super().__init__()
        if not 0.0 <= ssim_weight <= 1.0:
            raise ValueError(f"ssim_weight must be in [0, 1], got {ssim_weight}")
        if window_size % 2 != 1:
            raise ValueError(f"ssim_window must be odd, got {window_size}")
        self.ssim_weight = float(ssim_weight)
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
        self.register_buffer("window", g / g.sum(), persistent=False)

    def forward(self, pred, target):
        """pred, target: [B, T, C, H, W] predictions Y_hat and targets Y."""
        b, t, c, h, w = pred.shape
        l1 = F.l1_loss(pred, target)
        s = ssim(pred.reshape(b * t, c, h, w), target.reshape(b * t, c, h, w), self.window)
        structural = ((1 - s) / 2).clamp(0.0, 1.0)
        return (1 - self.ssim_weight) * l1 + self.ssim_weight * structural


class DifferenceDivergenceRegularizer(nn.Module):
    """Temporal difference regularizer L_DDR (Eqs. 20-22).

    Inter-frame differences of the predicted sequence and of the ground truth are
    flattened per step, turned into distributions with softmax(. / tau), and
    compared with KL(p || q). The result is averaged over batch, steps and elements.
    Applied to the predicted output sequence as returned by the network.
    """

    def __init__(self, tau=0.1, eps=1e-12):
        super().__init__()
        self.tau = float(tau)
        self.eps = float(eps)

    def forward(self, pred, target):
        b, t = pred.shape[:2]
        if t <= 2:
            return pred.new_zeros(())
        d_pred = (pred[:, 1:] - pred[:, :-1]).reshape(b, t - 1, -1)
        d_true = (target[:, 1:] - target[:, :-1]).reshape(b, t - 1, -1)
        p = F.softmax(d_pred / self.tau, dim=-1)
        q = F.softmax(d_true / self.tau, dim=-1)
        return (p * torch.log(p / (q + self.eps) + self.eps)).mean()


class ETIDELoss(nn.Module):
    """L = L_base + alpha_DDR * L_DDR. Returns (total, {'base': ..., 'ddr': ...}).

    `name` is the display name of the selected base loss; `predict` maps the network
    output to the prediction Y_hat for the configured data representation.
    """

    def __init__(self, loss_type="plfl", representation="occurrence", focal_alpha=0.75,
                 focal_gamma=2.0, polarity_weights=(0.5, 0.5), bce_pos_weight=1.0,
                 ssim_weight=0.5, ssim_window=11, ddr_weight=0.1, ddr_tau=0.1):
        super().__init__()
        if representation not in ("occurrence", "histogram"):
            raise ValueError(f"Unknown data representation '{representation}'")
        if loss_type not in LOSS_TYPES:
            raise ValueError(f"Unknown loss type '{loss_type}', expected one of {LOSS_TYPES}")
        if loss_type in BINARY_ONLY_LOSSES and representation != "occurrence":
            raise ValueError(f"loss.type={loss_type} needs binary occurrence maps; "
                             "use mse, l1 or l1_ssim for event histograms")
        self.base = {
            "plfl": lambda: PolarityAwareFocalLoss(focal_alpha, focal_gamma, polarity_weights),
            "focal": lambda: FocalLoss(focal_alpha, focal_gamma),
            "bce": lambda: BCELoss(bce_pos_weight),
            "dice": lambda: SoftDiceLoss(),
            "iou": lambda: SoftIoULoss(),
            "mse": lambda: nn.MSELoss(),
            "l1": lambda: nn.L1Loss(),
            "l1_ssim": lambda: L1SSIMLoss(ssim_weight, ssim_window),
        }[loss_type]()
        self.loss_type = loss_type
        self.representation = representation
        self.name = LOSS_NAMES[loss_type]
        self.ddr = DifferenceDivergenceRegularizer(ddr_tau)
        self.ddr_weight = float(ddr_weight)

    def predict(self, output):
        """Network output S -> prediction Y_hat (sigmoid for occurrence maps, identity for histograms)."""
        return torch.sigmoid(output) if self.representation == "occurrence" else output

    def forward(self, output, target):
        if self.loss_type in LOGIT_LOSSES:
            l_base = self.base(output, target)
        else:
            l_base = self.base(self.predict(output), target)
        l_ddr = self.ddr(output, target)
        total = l_base + self.ddr_weight * l_ddr
        return total, {"base": l_base.detach(), "ddr": l_ddr.detach()}


def build_loss(cfg):
    lc = cfg["loss"]
    return ETIDELoss(
        loss_type=str(lc.get("type", "plfl")).lower(),
        representation=str(cfg["data"].get("representation", "occurrence")).lower(),
        focal_alpha=float(lc.get("focal_alpha", 0.75)),
        focal_gamma=float(lc.get("focal_gamma", 2.0)),
        polarity_weights=[float(v) for v in lc.get("polarity_weights", (0.5, 0.5))],
        bce_pos_weight=float(lc.get("bce_pos_weight", 1.0)),
        ssim_weight=float(lc.get("ssim_weight", 0.5)),
        ssim_window=int(lc.get("ssim_window", 11)),
        ddr_weight=float(lc.get("ddr_weight", 0.1)),
        ddr_tau=float(lc.get("ddr_tau", 0.1)),
    )
