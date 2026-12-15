"""Measure frequency, envelope and phase on the native time grid."""

import math
from functools import lru_cache

import numpy as np
import torch


@lru_cache(None)
def banco(frecs, nt):
    salida = []
    for f in frecs:
        idx = torch.arange(
            max(1, math.ceil(f * (1 - 5 / 9))),
            min(2500, math.floor(f * (1 + 5 / 9))) + 1,
        )
        w = 2 * torch.exp(-0.5 * ((idx - f) / (f / 9)) ** 2)
        st = int(idx[0]) // nt * nt
        end = (int(idx[-1]) // nt + 1) * nt
        salida.append((idx, w, int(idx[0]) - st, end - int(idx[-1]) - 1))
    return salida


FTRAIN = tuple(np.geomspace(19, 1860, 16))
FTEST = tuple(np.geomspace(15, 2100, 29))


def morlet(x, freqs, nt=50):
    F = torch.fft.rfft(x - x.mean(-1, keepdim=True), dim=-1, norm="forward")
    coef = []
    for ix, w, left, right in banco(tuple(freqs), nt):
        a = torch.nn.functional.pad(F[..., ix] * w, (left, right))
        coef.append(
            torch.fft.ifft(a.reshape(*a.shape[:-1], -1, nt).sum(-2), norm="forward")
        )
    return torch.stack(coef, -2)


def caracteristicas(x, test=False):
    frecs = FTEST if test else FTRAIN
    W = morlet(x, frecs)
    mask = torch.tensor(
        np.minimum(np.arange(50) / 50, 1 - np.arange(50) / 50)[None, :]
        >= 2 * 9 / (2 * np.pi * np.array(frecs)[:, None])
    )
    A = torch.asinh(40 * W.abs()) * mask
    unidades = W / (W.abs() + 0.02)
    rel = unidades[..., 1:] * unidades[..., :-1].conj() * mask[:, 1:] * mask[:, :-1]
    phase = torch.view_as_real(rel).flatten(-2)
    lags = (1, 4, 14, 41, 95) if test else (2, 5, 15, 40, 100)
    idx = torch.arange(0, 4900, 7 if test else 13)
    forma = torch.stack(
        [
            torch.asinh((x[..., idx + h] - x[..., idx]) * factor)
            for h, factor in zip(lags, (10, 5, 2, 1, 1))
        ],
        -2,
    )
    return {
        "espectro_local": A.flatten(-2),
        "forma": forma.flatten(-2),
        "fase": phase.flatten(-2),
    }


def distancia(x, y):
    return ((x - y).square().mean(-1) + 1e-09).sqrt()


def energia(g, y):
    m = g.shape[1]
    i, j = torch.triu_indices(m, m, 1)
    dispersion = distancia(g[:, i], g[:, j]).mean(1)
    return (distancia(g, y[:, None]).mean(1) - 0.5 * dispersion, dispersion)
