"""Learn and sample transitions between native frequency zones."""

import numpy as np

from . import N
from .frames import OUT, partitions, spectra, targets


def buckets(y, k):
    centered = (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True).clip(1e-06)
    z = np.abs(spectra(centered, k)) ** 2
    h = z.argmax(-1) / (z.shape[-1] - 1)
    past = np.pad(h, ((0, 0), (2, 0)), mode="edge")[:, :-2]
    future = np.pad(h, ((0, 0), (0, 2)), mode="edge")[:, 2:]
    bins = np.digitize(h, [0.1, 0.3, 0.65, 0.85])
    quant = lambda x: np.digitize(x, [-0.06, 0.06])
    return bins * 9 + quant(h - past) * 3 + quant(future - h)


def train(k):
    w, ids, _, _ = partitions()
    d = N // k
    b = min(d, 6)
    counts = np.zeros((45, b, b), dtype="d")
    for off in range(0, len(ids), 64):
        x = w[ids[off : off + 64]]
        y = x[:, ::d]
        state = buckets(y, k)
        _, classes, _ = targets(
            (x - y.mean(1, keepdims=True)) / y.std(1, keepdims=True).clip(1e-06), k
        )
        np.add.at(
            counts,
            (state[:, 1:].ravel(), classes[:, :-1].ravel(), classes[:, 1:].ravel()),
            1,
        )
    base = counts.sum(0) + 0.5
    base /= base.sum(1, keepdims=True)
    a = counts + 15 * base[None]
    trans = a / a.sum(-1, keepdims=True)
    marginal = counts.sum(1) + 1.0
    marginal /= marginal.sum(-1, keepdims=True)
    np.savez_compressed(
        OUT / "models" / f"transiciones_{k}.npz",
        ratio=trans / marginal[:, None],
        marginal=marginal,
        conteo=counts,
    )


def sample(prob, states, learned, beta, rng):
    odds = learned["ratio"][states] ** beta
    alpha = np.empty_like(prob)
    alpha[:, 0] = prob[:, 0]
    for j in range(1, prob.shape[1]):
        value = prob[:, j] * np.einsum("bi,bij->bj", alpha[:, j - 1], odds[:, j])
        alpha[:, j] = value / value.sum(-1, keepdims=True).clip(1e-25)
    b, t, c = prob.shape
    out = np.empty((b, t), dtype=int)
    row = np.arange(b)
    q = rng.random((b, t))
    draw = lambda p, u: np.minimum((p.cumsum(1) < u[:, None]).sum(1), c - 1)
    out[:, -1] = draw(alpha[:, -1], q[:, -1])
    for j in reversed(range(t - 1)):
        p = alpha[:, j] * odds[row, j + 1, :, out[:, j + 1]]
        out[:, j] = draw(p / p.sum(1, keepdims=True).clip(1e-25), q[:, j])
    return out
