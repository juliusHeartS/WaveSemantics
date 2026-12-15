"""Estimate local predictability from observed samples."""

from functools import lru_cache

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.ndimage import uniform_filter1d

from . import N


@lru_cache(maxsize=256)
def weights(nodes, d):
    nodes = np.array(nodes, dtype="d")
    basis = BarycentricInterpolator(nodes, np.eye(len(nodes)), rng=19)
    return basis(np.arange(d) / d)


def leg(y, k, order):
    n = len(y)
    d = N // k
    r = order // 2
    offsets = np.arange(-r + 1, r + 1)
    res = np.empty((n, k, d))
    for loc in range(k):
        if r <= loc < k - r:
            continue
        start = np.clip(loc - r + 1, 0, k - order)
        nodes = np.arange(start, start + order)
        if loc == k - 1:
            u = np.arange(d) / d
            res[:, loc] = y[:, loc, None] + (y[:, loc] - y[:, loc - 1])[:, None] * u
        else:
            res[:, loc] = y[:, nodes] @ weights(tuple(nodes - loc), d).T
    W = weights(tuple(offsets), d)
    sliding = np.lib.stride_tricks.sliding_window_view(y, order, axis=-1)
    res[:, r : k - r] = sliding[:, 1 : 1 + k - 2 * r] @ W.T
    return res


def reliability(y):
    z = y.astype("d")
    k = z.shape[-1]
    pads = np.pad(z, ((0, 0), (9, 9)), mode="edge")
    st = np.stack(
        [pads[:, 9 + j : 9 + j + k] for j in (-7, -5, -3, -1, 1, 3, 5, 7)], -1
    )
    coef = weights(tuple((-7, -5, -3, -1, 1, 3, 5, 7)), 2)[0]
    miss = abs(z - st @ coef)
    rms = np.sqrt(
        np.maximum(
            0,
            uniform_filter1d(
                np.diff(z, axis=-1, append=z[:, -1:]) ** 2, 9, axis=-1, mode="nearest"
            ),
        )
    )
    return (miss, rms)
