"""Per-video macro F1 including other. Event matches require temporal IoU >= 0.5."""
import numpy as np
from numba import njit


@njit(cache=True)
def event_f1(pred, truth, n, state):
    # Two pointers over maximal runs. At IoU >= 0.5 a run matches at most one
    # run in the other sequence, since distinct runs have at least one gap.
    a = b = matches = num_pred = num_true = 0
    while a < n or b < n:
        while a < n and pred[a] != state:
            a += 1
        while b < n and truth[b] != state:
            b += 1
        i, j = a, b
        while i < n and pred[i] == state:
            i += 1
        while j < n and truth[j] == state:
            j += 1
        if a == b == n:
            break
        if a < n and b < n and 2 * (min(i, j) - max(a, b)) >= max(i, j) - min(a, b):
            matches += 1
        if i <= j and a < n:
            num_pred += 1
            a = i
        if j <= i and b < n:
            num_true += 1
            b = j
    return 2 * matches / max(1, num_pred + num_true)


@njit(cache=True)
def per_video(pred, truth, lengths, same):
    """Both inputs are binary masks. 'same' compares predicted and true class IDs."""
    out = np.empty((len(pred), 4))
    for i in range(len(pred)):
        p, y, n = pred[i], truth[i], lengths[i]
        u = v = hit = 0
        for t in range(n):
            u += p[t]
            v += y[t]
            hit += p[t] and y[t]
        shared = same[i] and u > 0 and v > 0
        bg = u + v < 2 * n
        classes = int(u > 0) + int(v > 0) - int(shared) + int(bg)
        tn = n - u - v + hit
        acc = (tn + same[i] * hit) / n
        seg = (2 * tn / max(1, 2 * n - u - v) + 2 * shared * hit / max(1, u + v)) / classes
        eve = ((event_f1(p, y, n, False) if bg else 0.) +
               (event_f1(p, y, n, True) if shared else 0.)) / classes
        out[i] = acc, seg, eve, (acc + seg + eve) / 3
    return out


def evaluate(name, foreground, data):
    """Fractions, equal weight per annotation row. Only valid seconds contribute."""
    scores = per_video(foreground, data.active, data.lengths, name == data.category)
    result = {}
    for key, idx in (("seen", data.seen), ("unseen", ~data.seen),
                     ("total", np.ones(len(scores), dtype=bool))):
        if not idx.any():
            raise ValueError(f"No {key} examples in {data.split}")
        result[key] = scores[idx].mean(0).tolist()
    a, b = result["seen"][3], result["unseen"][3]
    result["hm"] = 2 * a * b / max(a + b, 1e-12)
    return result, scores
