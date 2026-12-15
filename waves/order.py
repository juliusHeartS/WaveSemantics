"""Shuffle the interior temporal context and restore positions before decoding."""

import numpy as np
import torch
from scipy.ndimage import convolve1d

from . import zoom
from .metrics import metricas, tres
from .relation import contexto
from .zones import features


def tuplas(y, r, k):
    return (*zoom.entrada(y), contexto(y, r)) if k == 250 else features(y, r)


def network(c, k):
    return c.model.network if k == 250 else c.model


def orden(ids, n, k, ep=0):
    rng = np.random.default_rng(120000 + n * 100 + k + int(ids[0]) + ep * 100000)
    ix = np.tile(np.arange(n), (len(ids), 1))
    ix[:, 2:-2] = rng.random((len(ids), n - 4)).argsort(1) + 2
    return ix


def local(net, x, z, r):
    b = net.anterior
    grid = b.weight
    h = b.net[:-1](torch.cat([x, (grid @ b.zoom(z)).transpose(1, 2)], dim=1))
    m = net.inicio(torch.cat([h, r], dim=1))
    return (m, m @ (grid / grid.sum(0)), net.peso * b.net[-1](h))


def salida(net, p, loc, blocks, base, index=None):
    if index is not None:
        inv = torch.argsort(index, dim=1)
        blocks = blocks.gather(2, index[:, None, :].expand_as(blocks))
    temp = p(blocks)
    if index is not None:
        temp = temp.gather(2, inv[:, None, :].expand_as(temp))
    z = net.final(loc + temp @ net.anterior.weight.T)
    h = z[:, :21] + base
    return (h[:, :20].contiguous(), h[:, 20].contiguous(), z[:, 21].contiguous())


def low_count(k, ll, seed):
    h = np.hanning(11)
    w = np.exp(ll - ll.max(-1, keepdims=True))
    a = convolve1d(w / w.sum(-1, keepdims=True), h / h.sum(), axis=1, mode="nearest")
    if k != 250:
        loc = ((np.arange(k) + 0.5) * 250 / k - 0.5).clip(0, 249)
        l = loc.astype(int)
        f = (loc - l)[None, :, None]
        a = a[:, l] * (1 - f) + a[:, (l + 1).clip(0, 249)] * f
    u = (
        np.random.default_rng(seed + 90017).random((len(ll), 1))
        + np.arange(8)[None] / 8
    ) % 1
    return a[:, :, 0].min(1)[:, None] >= u


def score(x, g, k):
    t = metricas(x, g)
    hi = (t["ref_sharp"] >= 0.5) & (t["real"] > k / 2 + 25)
    ok = t["both"] & hi[:, None] & (t["hz"] > k / 2)
    return np.column_stack(
        [hi.sum(-1), tres(hi).sum(-1), ok.sum((1, 2)), tres(ok).sum((1, 2))]
    )
