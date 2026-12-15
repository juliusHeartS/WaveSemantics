"""Rank whole draws by nearest Fourier amplitude descriptors."""

from dataclasses import dataclass

import numpy as np


def amplitud(ondas):
    x = np.asarray(ondas, dtype=np.float64)
    n = x.shape[-1]
    if n < 2 or not np.isfinite(x).all():
        raise ValueError("Each waveform needs at least two finite samples")
    a = np.abs(np.fft.rfft(x, axis=-1)) * (2 / n)
    a[..., 0] *= 0.5
    if n % 2 == 0:
        a[..., -1] *= 0.5
    return a


@dataclass
class Eleccion:
    ondas: np.ndarray
    indices: np.ndarray
    distancias: np.ndarray
    testigos: np.ndarray


class BancoEspectral:
    def __init__(self, ondas_entrenamiento, hz):
        x = np.asarray(ondas_entrenamiento)
        if x.ndim != 2 or not len(x) or hz <= 0:
            raise ValueError("Supply a matrix of references and a positive rate")
        self.n, self.hz = (x.shape[-1], hz)
        a = amplitud(x)
        ac = a[:, 1:]
        positivas = ac[ac > 0]
        if not positivas.size:
            raise ValueError(
                "No positive non-DC amplitudes to estimate the reference scale"
            )
        self.a0 = float(np.quantile(positivas, 0.5, method="inverted_cdf"))
        self.espectros = np.ascontiguousarray(np.log1p(a / self.a0))
        self.normas = np.einsum("ij,ij->i", self.espectros, self.espectros)

    def elegir(self, candidatas, hz):
        g = np.asarray(candidatas)
        if g.ndim != 3 or g.shape[1] < 1 or g.shape[-1] != self.n or (hz != self.hz):
            raise ValueError("Use the bank rate and a (batch, draws, time) array")
        q = np.log1p(amplitud(g) / self.a0).reshape(-1, self.espectros.shape[1])
        norma = np.einsum("ij,ij->i", q, q)
        d2 = norma[:, None] + self.normas - 2 * (q @ self.espectros.T)
        margen = 32 * np.finfo(float).eps * q.shape[1] * (norma + self.normas.max() + 1)
        distancias = np.empty(len(q))
        testigos = np.empty(len(q), dtype=int)
        for i, fila in enumerate(d2):
            vecinos = np.flatnonzero(fila <= fila.min() + margen[i])
            directas = np.linalg.norm(self.espectros[vecinos] - q[i], axis=1)
            minimo = directas.argmin()
            distancias[i], testigos[i] = (directas[minimo], vecinos[minimo])
        distancias = distancias.reshape(g.shape[:2])
        indices = distancias.argmin(axis=1)
        return Eleccion(
            g[np.arange(len(g)), indices],
            indices,
            distancias,
            testigos.reshape(g.shape[:2]),
        )


def ventanas(x):
    return np.lib.stride_tricks.sliding_window_view(x, 500, axis=-1)[..., ::250, :]


class Reference:
    """Rank each complete draw using the fitted spectral set. No access to targets."""

    def __init__(self, training, fs, local=True):
        self.fs = fs
        self.whole = BancoEspectral(training, fs)
        self.local = (
            BancoEspectral(ventanas(training).reshape(-1, 500), fs) if local else None
        )

    def rank(self, draws):
        whole = self.whole.elegir(draws, self.fs).distancias
        result = {"global_distance": whole, "fourier": whole.argmin(1)}
        if self.local is not None:
            parts = ventanas(draws).reshape(-1, 19, 500)
            d = np.concatenate(
                [
                    self.local.elegir(batch, self.fs).distancias
                    for batch in np.array_split(parts, max(1, len(parts) // 4))
                ]
            )
            d = d.reshape(*whole.shape, -1)
            order = np.argsort(
                np.linalg.norm(d, axis=-1), axis=1, kind="stable"
            ).argsort(axis=1)
            result.update(
                local_distance=d,
                local_global=np.where(order < 4, whole, np.inf).argmin(1),
            )
        return result
