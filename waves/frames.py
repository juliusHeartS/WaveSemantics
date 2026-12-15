"""Compute local alias sums and training partitions."""

import json

import numpy as np
from scipy import fft

from . import WORK, N
from .paths import load

OUT = WORK / "paths"
L = 400
HOP = 80
POS = np.arange(0, N, HOP)
HALF = L // 2
WINDOW = np.sqrt(np.hanning(L + 1)[:-1]).astype("f")
F = np.arange(HALF + 1) * N / L


def partitions():
    w, s, _ = load()
    perm = np.random.default_rng(67491).permutation(s["training"])
    return (w, perm[:-768], perm[-768:], np.sort(s["validation"]))


def dump(file, obj):
    p = OUT / file
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(p)


def spectra(x, k):
    d = N // k
    m = L // d
    padded = np.pad(x, ((0, 0), (m // 2, m // 2)))
    v = np.lib.stride_tricks.sliding_window_view(padded, m, axis=-1)[:, :: HOP // d][
        :, : len(POS)
    ]
    return fft.rfft(v * WINDOW[::d], axis=-1) / m


def get_fold(y, k):
    m = L // (N // k)
    ix = np.arange(HALF + 1) % m
    return np.where(
        ix <= m // 2,
        y[..., np.minimum(ix, m - ix)],
        y[..., np.minimum(ix, m - ix)].conj(),
    )


def context(raw, k):
    mu = raw.mean(-1, keepdims=True)
    sd = np.maximum(raw.std(-1, keepdims=True), 1e-06)
    y = spectra((raw - mu) / sd, k)
    power = np.abs(y) ** 2
    p = power / (power.sum(-1, keepdims=True) + 1e-10)
    sz = y.shape[-1]
    peak = power[..., 1:].argmax(-1) + 1
    bins = np.arange(sz)
    f = peak * N / L
    feats = [
        f / k,
        power.sum(-1) ** 0.5,
        p.max(-1),
        p[..., 0],
        (p * bins).sum(-1) / sz,
        (p * (bins / sz) ** 2).sum(-1),
        np.log(sd).repeat(len(POS), 1),
    ]
    z = np.take_along_axis(y, peak[..., None], -1)[..., 0]
    z = z / (np.abs(z) + 1e-08)
    feats.extend([z.real, z.imag])
    for a in np.array_split(bins, min(12, sz)):
        feats.append(np.log1p(100 * p[..., a].sum(-1)))
    for lag in [-12, -6, -3, -1, 1, 3, 6, 12]:
        j = np.clip(np.arange(len(POS)) + lag, 0, len(POS) - 1)
        feats.extend([f[:, j] / k, power[:, j].sum(-1) ** 0.5, p[:, j].max(-1)])
    for a in (f / k, power.sum(-1) ** 0.5):
        for q in (0.1, 0.5, 0.9):
            feats.append(np.broadcast_to(np.quantile(a, q, axis=1)[:, None], f.shape))
    from .ridges import CLOCK, ridges

    tracks = np.nan_to_num(
        ridges((raw - mu) / sd, k)[
            :, np.rint(POS * CLOCK / N).astype(int).clip(0, CLOCK - 1)
        ]
    )
    for lag in (-4, 0, 4):
        rr = tracks[:, np.clip(np.arange(len(POS)) + lag, 0, len(POS) - 1)]
        feats.extend(
            [
                rr[..., 0] / k,
                rr[..., 1],
                rr[..., 4] / k,
                rr[..., 5],
                rr[..., 1] * np.cos(rr[..., 2]),
                rr[..., 1] * np.sin(rr[..., 2]),
                rr[..., 5] * np.cos(rr[..., 6] - rr[..., 2]),
                rr[..., 5] * np.sin(rr[..., 6] - rr[..., 2]),
            ]
        )
    return (np.stack(feats, -1).astype("f"), y, mu, sd)


def targets(x, k):
    d = N // k
    z = spectra(x, N)
    p = np.abs(z) ** 2
    main = p[..., 1:].argmax(-1) + 1
    zones = np.minimum((2 * F / k).astype(int), d - 1)
    branch = np.minimum(zones[main], 5)
    band = [p[..., j].sum(-1) for j in np.array_split(np.arange(len(F)), 20)]
    band = np.stack(band, -1)
    band = np.sqrt(band / (band.sum(-1, keepdims=True) + 1e-12))
    label = np.concatenate([band, np.eye(min(d, 6), dtype="f")[branch] * 1.4], -1)
    return (z, branch, label.astype("f"))
