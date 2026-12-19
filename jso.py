"""Joint Separation and Occupancy (JSO) objective for ECHO-AV."""
import math

import torch
from torch import nn
from torch.nn import functional as F


DEFAULTS = {
    "OV-AVEBench": dict(alpha=0.05, temperature=0.01, beta=0.75),
    "OV-UnAV": dict(alpha=0.05, temperature=0.01, beta=0.75),
    "AVE-OV": dict(alpha=0.40, temperature=0.04, beta=0.50),
}


def select_track(z, category):
    index = category[:, None, None].expand(-1, z.size(1), 1)
    return z.gather(2, index).squeeze(-1)


def separation_terms(track, active, valid):
    """Signed separation across clips and inside mixed clips, before video CE."""
    # Each clip with a nonempty group gets equal weight within that group.
    pos = active * valid
    neg = (1 - active) * valid
    n_pos = pos.sum(1, keepdim=True)
    n_neg = neg.sum(1, keepdim=True)
    wp = pos / n_pos.clamp_min(1)
    wn = neg / n_neg.clamp_min(1)

    # Signed Separation Loss (eq:sep). The sign preserves the foreground ordering.
    def correlation(p, n, dim):
        mu_p = (p * track).sum(dim, keepdim=True)
        mu_n = (n * track).sum(dim, keepdim=True)
        var = (p * (track - mu_p).square() + n * (track - mu_n).square()).sum(dim, keepdim=True)
        diff = mu_p - mu_n
        return diff * torch.rsqrt(diff.square() + 2 * var + 4 * 0.02**2)

    has_pos, has_neg = n_pos > 0, n_neg > 0
    batch_r = correlation(wp / has_pos.sum().clamp_min(1),
                          wn / has_neg.sum().clamp_min(1), (0, 1))
    mixed = has_pos & has_neg
    local_r = (correlation(wp, wn, 1) * mixed).sum() / mixed.sum().clamp_min(1)
    batch_loss = (1 - batch_r.squeeze()) * (has_pos.any() & has_neg.any())
    return batch_loss + 0.25 * (1 - local_r) * mixed.any()


def multiscale_occupancy_loss(z, valid, category, active, temperature):
    """Match class proportions by squared Hellinger distance."""
    # Multiscale Occupancy Loss (eq:bg, eq:hellinger). Keep the background differentiable.
    reference = (z.max(-1).values * valid).sum() / valid.sum()
    logits = torch.cat((z, reference.expand_as(z[:, :, :1])), dim=-1)
    p = (logits / temperature).softmax(-1)
    py = select_track(p, category)
    values = torch.stack((py, p[:, :, -1], active, valid.float()), dim=1) * valid[:, None]

    def distance(pooled):
        # Divide by the valid fraction to ignore both clip boundaries and padding.
        py, pb, f = (pooled[:, :3] / pooled[:, 3:4].clamp_min(1e-7)).unbind(1)
        return 1 - ((f * py + 1e-12).sqrt() + ((1 - f) * pb + 1e-12).sqrt())

    losses = []
    for width in (1, 3, 7, 0):  # 0 denotes the full clip
        if width == 0:
            losses.append(distance(values.sum(-1, keepdim=True)).mean())
        else:
            pooled = values if width == 1 else F.avg_pool1d(
                values, width, stride=1, padding=width // 2)
            losses.append(((distance(pooled) * valid).sum(1) / valid.sum(1)).mean())
    return torch.stack(losses).mean()


class JSO(nn.Module):
    """Joint Separation and Occupancy (JSO) objective."""

    def __init__(self, dataset):
        super().__init__()
        self.log_tau_cls = nn.Parameter(torch.tensor(math.log(0.07)))
        self.alpha = DEFAULTS[dataset]["alpha"]
        self.temperature = DEFAULTS[dataset]["temperature"]
        self.beta = DEFAULTS[dataset]["beta"]

    def signed_separation_loss(self, z, g, valid, category, active):
        """Signed Separation Loss, including the classification term."""
        # Training uses batch statistics and temperature 0.25.
        n = valid.sum()
        mean = g.masked_fill(~valid, 0).sum() / n
        var = (g - mean).masked_fill(~valid, 0).square().sum() / (n - 1).clamp_min(1)
        logits = (g - mean) / (var.clamp_min(1e-20).sqrt() + 1e-8) / 0.25
        weight = logits.masked_fill(~valid, -torch.inf).softmax(1)
        vote = (weight.unsqueeze(-1) * z).sum(1)

        bg = z.size(-1)
        temperature = self.log_tau_cls.clamp(-5, 0).exp()
        ce = F.cross_entropy(vote / temperature, category, ignore_index=bg, reduction="sum")
        ce = ce / (category != bg).sum().clamp_min(1)

        # Select one rival for the whole background clip. Keep the track differentiable.
        selected = torch.where(category != bg, category, vote.detach().argmax(1))
        track = select_track(z, selected)
        return separation_terms(track, active, valid) + self.alpha * ce

    def forward(self, z, g, valid, category, active, anchor):
        sep = self.signed_separation_loss(z, g, valid, category, active)
        occ = multiscale_occupancy_loss(z, valid, category, active, self.temperature)
        # Joint Separation and Occupancy (JSO) objective (eq:objective). Add the anchor once.
        return (1 - self.beta) * sep + self.beta * occ + anchor
