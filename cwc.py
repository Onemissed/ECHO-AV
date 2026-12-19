"""Cross-Window Contrast (CWC) decoder for a frozen ECHO-AV checkpoint."""
import numpy as np
import torch
from torch.nn import functional as F

from data import BENCH
from jso import select_track
from model import Evidence


def window_mean(x, valid, width):
    # Truncate both ends of each window and ignore padded seconds.
    stack = torch.stack((x.masked_fill(~valid, 0.), valid.to(x.dtype)), dim=1)
    pooled = F.avg_pool1d(stack, width, stride=1, padding=width // 2)
    return (pooled[:, 0] / pooled[:, 1].clamp_min(1e-8)).masked_fill(~valid, 0.)


def cwc(e: Evidence, stats):
    """Return the video class and a score per second. No labels enter CWC."""
    valid = e.valid
    n = valid.sum(1, keepdim=True).to(e.z.dtype)

    # Cross-Window Contrast (CWC) decoder, eq:vote. Both modalities vote over names.
    votes = (torch.softmax(e.sa / 0.04, dim=-1) * torch.softmax(e.sv / 0.05, dim=-1)
             * e.z.clamp_min(0.01))
    name = votes.masked_fill(~valid[..., None], 0.).sum(1).argmax(1)

    # The 0.01 floor is only for voting. Reuse the reference validation statistics.
    mu_g, sd_g = stats["g_stats"]
    mu_s, sd_s = stats["s_stats"]
    h = ((e.g - mu_g) / (sd_g + 1e-8)).masked_fill(~valid, 0.)
    u = ((select_track(e.z, name) - mu_s) / (sd_s + 1e-8)).masked_fill(~valid, 0.)
    baseline = (u - 0.15 * h).sum(1, keepdim=True) / n

    # Pairwise response r_i (eq:response). The distance is symmetric.
    aa = e.a @ e.a.transpose(1, 2)
    vv = e.v @ e.v.transpose(1, 2)
    keep = valid[:, :, None] & valid[:, None, :]
    distance = ((2. - aa - vv) * 0.5).masked_fill(~keep, 0.).clamp(0., 2.)
    response = ((u[:, :, None] - u[:, None, :]) * distance).sum(2) / n
    # Internal pairs cancel (eq:cut). Combine both windows for eq:decision.
    contrast = (window_mean(response, valid, 3) + window_mean(response, valid, 5)) / 2
    q = baseline + torch.sqrt(n * 0.5) * contrast
    return name, q.masked_fill(~valid, 0.)


def batches(model, data):
    model.eval()
    size = 256 if data.dataset == BENCH else 128
    for i in range(0, len(data), size):
        audio, vision, *mask = (x[i:i+size] for x in data.inputs)
        yield model(audio, vision, data.text, *mask)


@torch.inference_mode()
def scores(model, data, stats):
    parts = [cwc(e, stats) for e in batches(model, data)]
    name, q = (torch.cat(items).cpu().numpy() for items in zip(*parts))
    if not np.isfinite(q).all():
        raise FloatingPointError("Non-finite CWC scores")
    return name, q


def decode(name, q, valid, bg, tau):
    """Strict threshold. A tie predicts background, padding is -1."""
    return np.where(valid, np.where(q > tau, name[:, None], bg), -1)
