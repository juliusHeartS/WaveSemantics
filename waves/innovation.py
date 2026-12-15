"""Estimate residual distributions for each observed alias class."""

import joblib
import numpy as np
from scipy import fft

from . import N
from .conditional import Traductor
from .frames import HALF, OUT, POS, WINDOW, F, L, context, get_fold, partitions, targets


def fit_residual(k):
    w, ids, _, _ = partitions()
    model = Traductor(k)
    model.__dict__.update(joblib.load(OUT / "models" / f"K{k}.joblib"))
    d = N // k
    zones = min(d, 6)
    rng = np.random.default_rng(3371 + k)
    donors = 8
    priority = []
    record = []
    for h, _ in model.tables:
        priority.append(np.ones((len(h) * zones, donors)))
        record.append(np.full(priority[-1].shape, -1, dtype=np.int32))
    for j in range(0, len(ids), 80):
        wave_ids = ids[j : j + 80]
        x = w[wave_ids]
        feat, _, mu, sd = context(x[:, ::d], k)
        _, label, _ = targets((x - mu) / sd, k)
        index = (wave_ids[:, None] * len(POS) + np.arange(len(POS))).ravel()
        for n, tree in enumerate(model.trees):
            leaves = model.maps[n][tree.apply(feat.reshape(-1, feat.shape[-1]))]
            key = leaves * zones + label.ravel()
            rv = rng.random(len(key))
            order = np.lexsort((rv, key))
            uv, sz, cc = np.unique(key[order], return_index=True, return_counts=True)
            off = np.arange(donors)
            take = order[np.minimum(sz[:, None] + off, len(key) - 1)]
            weights = np.concatenate(
                [priority[n][uv], np.where(off < cc[:, None], rv[take], 2)], axis=1
            )
            ptr = np.concatenate([record[n][uv], index[take]], axis=1)
            select = np.argsort(weights, axis=1)[:, :donors]
            priority[n][uv] = np.take_along_axis(weights, select, axis=1)
            record[n][uv] = np.take_along_axis(ptr, select, axis=1)
    tables = []
    for n, rows in enumerate(record):
        h, count = model.tables[n]
        out = np.zeros((len(rows), donors, len(F), 2), dtype="float16")
        for group in range(0, len(rows), 64):
            ptr = rows[group : group + 64].copy()
            good = ptr >= 0
            ptr = np.where(good, ptr, ptr[:, 0:1]).clip(0)
            wid, frame = (ptr.ravel() // len(POS), ptr.ravel() % len(POS))
            y = w[wid, ::d]
            mu = y.mean(1, keepdims=True)
            sd = np.maximum(y.std(1, keepdims=True), 1e-06)
            ix = POS[frame, None] + np.arange(-HALF, HALF)
            v = np.where(
                (ix >= 0) & (ix < N), (w[wid[:, None], ix.clip(0, N - 1)] - mu) / sd, 0
            )
            z = fft.rfft(v * WINDOW) / L
            yy = fft.rfft(v[:, ::d] * WINDOW[::d]) / (L // d)
            folded = get_fold(yy, k)
            hh = h.reshape(-1, 2, len(F))[group : group + len(ptr)].mean(axis=1)
            resid = z - folded * hh.repeat(donors, axis=0)
            power = np.sqrt((np.abs(yy) ** 2).sum(1, keepdims=True)).clip(0.015)
            phase = folded.conj() / np.maximum(np.abs(folded), 1e-09)
            normalized = (resid * phase / power).reshape(len(ptr), donors, len(F))
            out[group : group + len(ptr), :, :, 0] = normalized.real
            out[group : group + len(ptr), :, :, 1] = normalized.imag
        tables.append(out.reshape(len(h), zones, donors, len(F), 2))
    path = OUT / "models" / f"innovacion_{k}.joblib"
    tmp = path.with_suffix(".tmp")
    joblib.dump(tables, tmp, compress=2)
    tmp.replace(path)
    print("Progress", k, len(ids), flush=True)
