"""Cross-Window Contrast (CWC) decoder for a frozen ECHO-AV checkpoint."""
import numpy as np
import torch
from torch.nn import functional as F

from data import BENCH
from .jso import select_track
from .echo_av import Evidence


def window_mean(x, valid, width):
    # Truncate both ends of each window and ignore padded seconds.
    stack = torch.stack((x.masked_fill(~valid, 0.), valid.to(x.dtype)), dim=1)
    pooled = F.avg_pool1d(stack, width, stride=1, padding=width // 2)
    return (pooled[:, 0] / pooled[:, 1].clamp_min(1e-8)).masked_fill(~valid, 0.)


def vote(e: Evidence, stats):
    """Choose one class per video and standardize its unmodified score track."""
    votes = (torch.softmax(e.sa / 0.04, dim=-1) * torch.softmax(e.sv / 0.05, dim=-1)
             * e.z.clamp_min(0.01))
    name = votes.masked_fill(~e.valid[..., None], 0.).sum(1).argmax(1)
    mu, sd = stats["s_stats"]
    u = ((select_track(e.z, name) - mu) / (sd + 1e-8)).masked_fill(~e.valid, 0.)
    return name, u


def contrast_score(e, stats, u):
    """Symmetric pairwise contrast, pooled over three and five seconds."""
    valid = e.valid
    n = valid.sum(1, keepdim=True).to(u.dtype)
    mu, sd = stats["g_stats"]
    h = ((e.g - mu) / (sd + 1e-8)).masked_fill(~valid, 0.)
    baseline = (u - 0.15 * h).sum(1, keepdim=True) / n

    aa = e.a @ e.a.transpose(1, 2)
    vv = e.v @ e.v.transpose(1, 2)
    keep = valid[:, :, None] & valid[:, None, :]
    distance = ((2. - aa - vv) * 0.5).masked_fill(~keep, 0.).clamp(0., 2.)
    response = ((u[:, :, None] - u[:, None, :]) * distance).sum(2) / n
    contrast = (window_mean(response, valid, 3) + window_mean(response, valid, 5)) / 2
    return baseline + torch.sqrt(n * 0.5) * contrast


def protect_runs(e, u, base, tau_v):
    """Use two-sided evidence to protect gaps and short events from smoothing."""
    fg = (u > tau_v) & e.valid
    idx = torch.arange(u.shape[1], device=u.device)[None, :].expand_as(u)
    change = fg[:, 1:] != fg[:, :-1]
    edge = torch.ones_like(fg[:, :1])
    start = idx.masked_fill(~torch.cat((edge, change), 1), 0).cummax(1).values
    end = idx.masked_fill(~torch.cat((change, edge), 1), u.shape[1] - 1)
    last = e.valid.sum(1, keepdim=True) - 1
    end = torch.minimum(end.flip(1).cummin(1).values.flip(1), last)
    inside = (start > 0) & (end < last) & e.valid
    left, right = (start - 1).clamp_min(0), (end + 1).clamp_max(u.shape[1] - 1)
    width = (end - start + 1).clamp_min(1)

    def run_mean(x):
        prefix = torch.cat((torch.zeros_like(x[:, :1]), x.cumsum(1)), 1)
        return (prefix.gather(1, end + 1) - prefix.gather(1, start)) / width

    def excess(z):
        # Discount ordinary drift between the two neighboring seconds.
        a = z.gather(1, left[..., None].expand_as(z))
        b = z.gather(1, right[..., None].expand_as(z))
        between = (1 - (a * b).sum(-1)).clamp(0, 2)
        center = run_mean((1 - 0.5 * (z * (a + b)).sum(-1)).clamp(0, 2))
        return (center - 0.5 * between).clamp_min(0)

    a, b = u.gather(1, left), u.gather(1, right)
    bound = torch.where(fg, torch.maximum(a, b), torch.minimum(a, b))
    drop = (run_mean(u) - bound).abs() / (1 + abs(tau_v))
    drift = (excess(e.a) + excess(e.v)) / 0.3
    strength = (drop.clamp_max(1.5) * drift.square()).pow(1 / 3)
    weight = torch.sigmoid(12 * (strength - 0.75))
    weight = weight.masked_fill(~(inside & (~fg | (width <= 2))), 0.)

    # A protected gap also protects the foreground second on each side.
    gap = weight.masked_fill(fg, 0.)
    zero = torch.zeros_like(gap[:, :1])
    neighbor = torch.maximum(torch.cat((gap[:, 1:], zero), 1),
                             torch.cat((zero, gap[:, :-1]), 1))
    weight = torch.maximum(weight, neighbor.masked_fill(~fg, 0.))
    hint = tau_v + torch.where(fg, 0.5, -0.5)
    return ((1 - weight) * base + weight * hint).masked_fill(~e.valid, 0.)


def cwc(e: Evidence, stats, tau_v):
    """Return the voted class and the final guarded score. No labels enter CWC."""
    name, u = vote(e, stats)
    return name, protect_runs(e, u, contrast_score(e, stats, u), tau_v)


def batches(model, data):
    model.eval()
    size = 256 if data.dataset == BENCH else 128
    for i in range(0, len(data), size):
        audio, vision, *mask = (x[i:i+size] for x in data.inputs)
        yield model(audio, vision, data.text, *mask)


@torch.inference_mode()
def scores(model, data, stats, tau_v=None):
    """Omit tau_v only for the first stage of validation calibration."""
    parts = [vote(e, stats) if tau_v is None else cwc(e, stats, tau_v)
             for e in batches(model, data)]
    name, q = (torch.cat(items).cpu().numpy() for items in zip(*parts))
    if not np.isfinite(q).all():
        raise FloatingPointError("Non-finite CWC scores")
    return name, q


def decode(name, q, valid, bg, tau):
    """Strict threshold. A tie predicts background, padding is -1."""
    return np.where(valid, np.where(q > tau, name[:, None], bg), -1)
