"""Measure ridge tracking, local peaks, phase and waveform shape."""

import numpy as np
from scipy import fft, signal

from . import N
from .lemon import FS
from .ranking import amplitud, ventanas

FREQ = np.geomspace(4.0, 1100.0, 50)
CENTROS = np.arange(25, N, 50)
TIEMPO = CENTROS / FS
VALID = (
    np.minimum(CENTROS, N - 1 - CENTROS)[None, :] / FS
    >= (3 * 9 / (2 * np.pi * FREQ))[:, None]
)


def mapas(waves, *, centres=CENTROS):
    pad = 2800
    reflected = np.pad(
        waves - waves.mean(-1, keepdims=True), ((0, 0), (pad, pad)), mode="reflect"
    )
    spec = fft.fft(reflected)
    freq = fft.fftfreq(reflected.shape[1], 1 / FS)
    amplitude = np.empty((len(waves), len(FREQ), len(centres)), np.float32)
    phase = np.empty_like(amplitude)
    for i, f in enumerate(FREQ):
        coeff = []
        for cycles in (3, 6, 9):
            kernel = (
                2 * (freq > 0) * np.exp(-0.5 * ((freq - f) / (f / cycles)) ** 2)
            ).astype("float32")
            wt = fft.ifft(spec * kernel, axis=-1)[:, pad + centres]
            coeff.append(np.abs(wt).clip(1e-15))
        amplitude[:, i] = np.cbrt(coeff[0] * coeff[1] * coeff[2])
        phase[:, i] = np.angle(wt)
    return (amplitude, phase)


def potencia(x):
    local = ventanas(x).copy()
    local -= local.mean(-1, keepdims=True)
    return abs(fft.rfft(local * signal.windows.hann(500, sym=False))) ** 2


def medir(x, g, k, refmap, genmap, a0):
    mask = np.ones(N, bool)
    mask[:: N // k] = False
    t = x[:, mask].astype(float)
    u = g[:, mask].astype(float)
    t -= t.mean(1, keepdims=True)
    u -= u.mean(1, keepdims=True)
    correlation = np.sum(t * u, 1) / np.sqrt((t * t).sum(1) * (u * u).sum(1)).clip(
        1e-25
    )
    db = lambda q, r: 10 * np.log10((q + 1e-20) / (r + 1e-20))
    delta = np.log1p(amplitud(g) / a0) - np.log1p(amplitud(x) / a0)
    slope = db((np.diff(g) ** 2).mean(1), (np.diff(x) ** 2).mean(1))
    xx, gg = (potencia(x), potencia(g))
    f = np.arange(xx.shape[-1]) * FS / 500
    ti = xx[..., 1:].argmax(-1) + 1
    gi = gg[..., 1:].argmax(-1) + 1
    band = np.abs(np.arange(len(f)) - ti[..., None]) <= 1
    band[..., 0] = False
    e = (gg * band).sum(-1)
    q = (xx * band).sum(-1)
    eligible = q >= 0.5 * xx[..., 1:].sum(-1)
    hit = (abs(gi - ti) <= 1) & (abs(db(e, q)) <= 10 * np.log10(2))
    high = eligible & (f[ti] > k / 4 + 5)
    high_hit = high & hit & (f[gi] > k / 4)

    def alpha_energy(v):
        blocks = v.reshape(len(v), 4, 1250)
        z = fft.rfft(
            (blocks - blocks.mean(-1, keepdims=True))
            * signal.windows.hann(1250, sym=False)
        )
        return (abs(z[..., 4:7]) ** 2).sum(-1)

    alpha_db = abs(db(alpha_energy(g), alpha_energy(x))).mean(-1)
    ref, p = refmap
    sim, s = genmap
    ia = np.where(VALID, ref, -np.inf).argmax(1)
    ib = np.where(VALID, sim, -np.inf).argmax(1)
    gather = lambda z: np.take_along_axis(z, ia[:, None, :], axis=1)[:, 0]
    sig = gather(ref)
    valid = VALID.any(0)[None, :] & (sig >= 0.1 * x.std(1, keepdims=True))
    tracked = (abs(FREQ[ia] - FREQ[ib]) <= np.maximum(2, 0.08 * FREQ[ia])) & (
        abs(db(gather(sim) ** 2, sig**2)) <= 10 * np.log10(2)
    )
    rel = np.abs(np.angle(np.exp(1j * (gather(s) - gather(p)))))
    return dict(
        espectro=np.sqrt(np.mean(delta**2, 1)),
        forma=correlation,
        incrementos_dB=slope,
        error_incrementos_dB=abs(slope),
        alpha_dB=alpha_db,
        elegibles=eligible.sum(1),
        aciertos=(eligible & hit).sum(1),
        altas=high.sum(1),
        altas_recuperadas=high_hit.sum(1),
        crestas=valid.sum(1),
        seguidas=(valid & tracked).sum(1),
        en_fase=(valid & tracked & (rel <= np.pi / 4)).sum(1),
    )


def high(x, k):
    blocks = ventanas(x)
    hann = signal.windows.hann(500, sym=False)
    spectrum = fft.rfft((blocks - blocks.mean(-1, keepdims=True)) * hann, axis=-1)
    spectrum[..., -1] /= np.sqrt(2)
    return spectrum[..., np.arange(251) * 5 > k / 4]
