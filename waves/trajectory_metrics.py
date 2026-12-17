"""Evaluation on aligned signals and search in the training Fourier bank."""

import numpy as np
import torch

from waves import ridges
from waves.metrics import metricas, shared, transform, tres
from waves.ranking import amplitud


def unique(a):

    rows = a.reshape(-1, a.shape[-1])
    seen = {}
    inv = np.array([seen.setdefault(b.tobytes(), len(seen)) for b in rows])
    return np.frombuffer(b"".join(seen), dtype=rows.dtype).reshape(len(seen), -1), inv


def dice(a, b):
    return (
        2
        * np.minimum(a, b).sum((-1, -2), dtype="d")
        / (a.sum((-1, -2), dtype="d") + b.sum((-1, -2), dtype="d")).clip(1.0e-24)
    )


def measure(x, g, k):
    n, j, _ = g.shape
    xx = np.concatenate((x[:, None], g), axis=1)
    raw = xx.reshape(-1, 5000)
    idx = np.arange(len(raw))
    mor, sl, _ = ridges.maps(raw, 5000)
    s = sl[idx].reshape(n, j + 1, 60, 100) ** 2
    r = mor[idx].reshape(n, j + 1, 60, 100)
    a, b = s[:, :1], s[:, 1:]
    d = dict(superlet=dice(a, b), morlet=dice(abs(r[:, :1]) ** 2, abs(r[:, 1:]) ** 2))
    joint = np.minimum(a, b)
    cross = r[:, 1:] * r[:, :1].conj()
    d["phase"] = (joint * (cross.real / np.maximum(np.abs(cross), 1.0e-20))).sum(
        (-1, -2)
    ) / joint.sum((-1, -2)).clip(1e-20)
    d["fourier"] = shared(x, g)
    sx = x - x.mean(-1, keepdims=True)
    sg = g - g.mean(-1, keepdims=True)
    d["corr"] = (sx[:, None] * sg).sum(-1) / np.maximum(
        np.linalg.norm(sg, axis=-1) * np.linalg.norm(sx, axis=-1)[:, None], 1.0e-20
    )
    t = metricas(x, g)
    high = (t["real"] > k / 2 + 25) & (t["ref_sharp"] >= 0.5)
    joint_ok = t["both"] & high[:, None] & (t["hz"] > k / 2)
    d.update(
        hi=high.sum(-1),
        hi3=tres(high).sum(-1),
        ok=joint_ok.sum(-1),
        ok3=tres(joint_ok).sum(-1),
    )
    ref = t["high"]
    hit = t["both"] & ref[:, None]
    d["fixed"] = tres(hit).sum(-1)
    d["opportunities"] = tres(ref).sum(-1)
    quiet = abs(transform(x, 200)) ** 2
    q = (
        (t["real"] < 100)
        & (t["ref_sharp"] >= 0.5)
        & (quiet[..., 12:].sum(-1) < 0.01 * quiet[..., 1:].sum(-1).clip(1e-20))
    )
    gp = abs(transform(g, 200)) ** 2
    d["quiet"] = q.sum(-1)
    d["false"] = (
        q[:, None] & (gp[..., 12:].sum(-1) > 0.1 * gp[..., 1:].sum(-1).clip(1e-20))
    ).sum(-1)
    return d


class Minimo:
    """Screen in float32 and recompute distances to all close candidates in float64."""

    def __init__(self, bank, dev):
        self.b = bank
        self.dev = dev
        self.centro = bank.espectros.mean(0)
        a = bank.espectros - self.centro
        n = (a * a).sum(1)
        self.nmax = n.max()
        self.size = len(n)
        self.m = torch.tensor(np.column_stack([a, n]).astype("f"), device=dev)

    def distances(self, x):
        v, inv = unique(x)
        x0 = np.log1p(amplitud(v) / self.b.a0)
        p = x0.shape[1]
        d = []
        step = 512 if self.size > 10000 else 1024
        for j in range(0, len(v), step):
            raw = x0[j : j + step]
            q = raw - self.centro
            eps = np.finfo("f").eps
            tol = (
                2
                * (p + 8)
                * eps
                * (
                    self.nmax
                    + 2 * np.sqrt(self.nmax * (q * q).sum(1, keepdims=True))
                    + 1
                )
            )
            a = torch.tensor(
                np.column_stack([-2 * q, np.ones(len(q))]).astype("f"), device=self.dev
            )
            z = a @ self.m.T
            mask = z <= (
                z.amin(1, keepdim=True) + torch.tensor(tol.astype("f"), device=self.dev)
            )
            ix = np.flatnonzero(mask.cpu().numpy())
            rows, cols = np.divmod(ix, self.size)
            starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
            assert np.array_equal(rows[starts], np.arange(len(raw)))
            dist = np.concatenate(
                [
                    np.linalg.norm(
                        raw[rows[t : t + 1024]] - self.b.espectros[cols[t : t + 1024]],
                        axis=1,
                    )
                    for t in range(0, len(rows), 1024)
                ]
            )
            d.append(np.minimum.reduceat(dist, starts))
        return np.concatenate(d)[inv].reshape(x.shape[:-1])
