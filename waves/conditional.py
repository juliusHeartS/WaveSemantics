"""Fit and sample conditional complex transfer coefficients."""

import joblib
import numpy as np
from scipy import fft
from scipy.special import ndtr
from sklearn.ensemble import ExtraTreesRegressor

from . import N
from .frames import HALF, OUT, POS, WINDOW, F, L, context, get_fold, targets


class Traductor:
    def __init__(self, k):
        self.k = k

    def ajustar(self, waves, ids):
        k = self.k
        d = N // k
        rng = np.random.default_rng(1937 + k)
        feats = []
        labels = []
        for j in range(0, len(ids), 48):
            x = waves[ids[j : j + 48]]
            feat, _, mu, sd = context(x[:, ::d], k)
            _, _, label = targets((x - mu) / sd, k)
            t = rng.integers(len(POS), size=(len(x), 14))
            rows = np.arange(len(x))[:, None]
            feats.append(feat[rows, t].reshape(-1, feat.shape[-1]))
            labels.append(label[rows, t].reshape(-1, label.shape[-1]))
        forest = ExtraTreesRegressor(
            n_estimators=5,
            max_leaf_nodes=448,
            min_samples_leaf=18,
            max_features=0.8,
            n_jobs=2,
            random_state=713 + k,
        )
        forest.fit(np.concatenate(feats), np.concatenate(labels))
        self.trees = forest.estimators_
        self.maps = []
        acc = []
        zones = min(d, 6)
        for tree in self.trees:
            leaves = np.flatnonzero(tree.tree_.children_left < 0)
            mapping = np.zeros(tree.tree_.node_count, dtype=int)
            mapping[leaves] = np.arange(len(leaves))
            self.maps.append(mapping)
            size = len(leaves) * zones * 2
            acc.append(
                [
                    np.zeros((size, len(F)), dtype="complex64"),
                    np.zeros((size, len(F)), dtype="f"),
                    np.zeros(size, dtype="i"),
                ]
            )
        for j in range(0, len(ids), 64):
            wave_ids = ids[j : j + 64]
            x = waves[wave_ids]
            feat, y, mu, sd = context(x[:, ::d], k)
            z, branch, _ = targets((x - mu) / sd, k)
            folded = get_fold(y, k)
            cross = (z * folded.conj()).reshape(-1, len(F))
            energy = (np.abs(folded) ** 2).reshape(-1, len(F))
            feat = feat.reshape(-1, feat.shape[-1])
            for n, tree in enumerate(self.trees):
                leaf = self.maps[n][tree.apply(feat)]
                ix = (leaf * zones + branch.ravel()) * 2 + np.repeat(
                    wave_ids % 2, len(POS)
                )
                order = np.argsort(ix)
                bins, start = np.unique(ix[order], return_index=True)
                for a, values in zip(acc[n][:2], (cross, energy)):
                    a[bins] += np.add.reduceat(values[order], start, axis=0)
                acc[n][2] += np.bincount(ix, minlength=len(acc[n][2]))
        self.tables = []
        for cross, energy, count in acc:
            shape = (-1, zones, 2, len(F))
            cross = cross.reshape(shape)
            energy = energy.reshape(shape)
            count = count.reshape(shape[:-1])
            den = energy.sum(2, keepdims=True)
            prior = cross.sum(2, keepdims=True) / (den + 1e-15)
            ridge = 0.015 * den + 1e-08
            h = (cross + ridge * prior) / (energy + ridge)
            self.tables.append((h.astype("complex64"), count.sum(2)))
        return self

    def generar(self, y, draws=8, seed=0, mode="contexto", innovation=None, beta=0.0):
        raw = np.asarray(y, dtype="f")
        k = self.k
        d = N // k
        if (
            raw.ndim != 2
            or raw.shape[1] != k
            or (not np.isfinite(raw).all())
            or (draws < 1)
        ):
            raise ValueError("Supply a finite matrix of K observations per record")
        feat, obs, mu, sd = context(raw, k)
        if mode == "fase_permutada":
            cols = [7, 8] + [
                feat.shape[-1] - 24 + 8 * group + j
                for group in range(3)
                for j in range(4, 8)
            ]
            feat[..., cols] = np.roll(feat[..., cols], 1, axis=0)
        fy = get_fold(obs, k)
        if beta or mode == "cadena_independiente":
            from .transition import buckets, sample

            states = buckets(raw, k)
            if not hasattr(self, "transition"):
                with np.load(OUT / "models" / f"transiciones_{k}.npz") as z:
                    self.transition = {name: z[name] for name in ("ratio", "marginal")}
        if innovation is None:
            innovation = getattr(self, "innovation", 0.0)
        if innovation and (not hasattr(self, "residuals")):
            self.residuals = joblib.load(OUT / "models" / f"innovacion_{k}.joblib")
        norm = np.zeros(N + L, dtype="f")
        for pos in POS:
            norm[pos : pos + L] += WINDOW**2
        leaves = [
            self.maps[n][tree.apply(feat.reshape(-1, feat.shape[-1]))].reshape(
                feat.shape[:2]
            )
            for n, tree in enumerate(self.trees)
        ]
        rng = np.random.default_rng(seed)
        results = []
        for j in range(draws):
            n = int(rng.integers(len(self.trees)))
            h, count = self.tables[n]
            ll = leaves[n]
            if mode == "sin_contexto":
                ll = np.broadcast_to(np.argmax(count.sum(-1)), ll.shape)
            probs = count[ll] / np.maximum(count[ll].sum(-1, keepdims=True), 1)
            knots = rng.standard_normal((len(raw), 5))
            clock = np.linspace(0, 4, len(POS))
            left = np.minimum(clock.astype(int), 3)
            alpha = clock - left
            u = ndtr(
                (knots[:, left] * (1 - alpha) + knots[:, left + 1] * alpha)
                / np.sqrt((1 - alpha) ** 2 + alpha**2)
            )
            branch = np.minimum(
                (probs.cumsum(-1) < u[..., None]).sum(-1), probs.shape[-1] - 1
            )
            if beta or mode == "cadena_independiente":
                branch = sample(probs, states, self.transition, beta, rng)
            weight = rng.random((len(raw), 1, 1)).astype("f")
            gain = h[ll, branch, 0] * weight + h[ll, branch, 1] * (1 - weight)
            if mode == "base_banda":
                gain = np.broadcast_to((F < k / 2).astype("complex64"), gain.shape)
            z = fy * gain
            if innovation and mode in (
                "contexto",
                "fase_permutada",
                "sin_contexto",
                "cadena_independiente",
            ):
                donor = rng.integers(8, size=(len(raw), 1))
                residual = self.residuals[n][ll, branch, donor].astype("f")
                rs = residual[..., 0] + 1j * residual[..., 1]
                phase = fy / np.maximum(np.abs(fy), 1e-09)
                level = np.sqrt((np.abs(obs) ** 2).sum(-1, keepdims=True))
                z += innovation * rs * phase * level
            frames = fft.irfft(z * L, n=L, axis=-1) * WINDOW
            synth = np.zeros((len(raw), N + L), dtype="f")
            for t, pos in enumerate(POS):
                synth[:, pos : pos + L] += frames[:, t]
            signal = synth[:, HALF : HALF + N] / norm[HALF : HALF + N] * sd + mu
            signal[:, ::d] = raw
            results.append(signal)
        return np.stack(results, axis=1)
