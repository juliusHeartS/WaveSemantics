"""Extract two superlet peaks and phase at supported centres."""

import numpy as np
from scipy import fft

from . import N
from .frames import OUT, partitions

CENTRES = np.geomspace(4.0, 2350.0, 60)
CLOCK = 100
TIMES = np.arange(CLOCK) / CLOCK
ORDERS = (3.0, 6.0, 9.0)
EDGES = np.array([4, 8, 15, 25, 39, 61, 95, 145, 225, 350, 550, 900, 1400, 2100, 2500])


def coefficient(spectrum, fs, f, cycles, derivative=False):
    sigma = f / cycles
    lo = max(1, int(np.floor(f - 5 * sigma)))
    hi = min(fs // 2, int(np.ceil(f + 5 * sigma)))
    bins = np.arange(lo, hi + 1)
    resp = np.exp(-0.5 * ((bins - f) / sigma) ** 2) - np.exp(-0.5 * cycles**2) * np.exp(
        -0.5 * (bins / sigma) ** 2
    )
    if fs % 2 == 0:
        resp[bins == fs // 2] *= 0.5
    if derivative:
        resp = resp * bins
    buf = np.zeros(
        (len(spectrum), int(np.ceil((lo % CLOCK + len(bins)) / CLOCK)) * CLOCK),
        dtype="complex64",
    )
    buf[:, lo % CLOCK : lo % CLOCK + len(bins)] = spectrum[:, bins] * resp.astype("f")
    return fft.ifft(buf.reshape(len(buf), -1, CLOCK).sum(1), axis=-1) * (2 * CLOCK / fs)


def maps(waves, fs):
    spec = fft.rfft(waves.astype("f"), axis=-1)
    shape = (len(waves), len(CENTRES), CLOCK)
    mor = np.zeros(shape, dtype="complex64")
    sl = np.zeros(shape, dtype="f")
    fi = np.zeros_like(sl)
    for i, f in enumerate(CENTRES):
        if f >= fs * 0.49:
            continue
        logs = np.zeros((len(waves), CLOCK), dtype="f")
        n = np.zeros(CLOCK, dtype=int)
        for cy in ORDERS:
            valid = np.minimum(TIMES, 1 - 1 / fs - TIMES) >= 3 * cy / (2 * np.pi * f)
            if not valid.any():
                continue
            z = coefficient(spec, fs, f, cy)
            amp = np.abs(z)
            logs[:, valid] += np.log(amp[:, valid] + 1e-10)
            n += valid
            if cy == ORDERS[0]:
                mor[:, i, valid] = z[:, valid]
                dz = coefficient(spec, fs, f, cy, True)
                fi[:, i, valid] = (np.real(dz * z.conj()) / (amp**2 + 1e-15))[:, valid]
        supported = n > 0
        sl[:, i, supported] = np.exp(logs[:, supported] / n[supported])
    return (mor, sl, fi)


def ridges(waves, fs):
    mor, sl, fi = maps(waves, fs)
    a = sl.argmax(1)
    ii = np.arange(len(waves))[:, None]
    tt = np.arange(CLOCK)
    peaks = (sl >= np.roll(sl, 1, axis=1)) & (sl >= np.roll(sl, -1, axis=1))
    apart = np.abs(np.log(CENTRES[None, :, None] / CENTRES[a][:, None, :])) > np.log(
        1.38
    )
    second = np.where(peaks & apart, sl, 0)
    b = second.argmax(1)
    fields = []
    for q, amp in [(a, sl[ii, a, tt]), (b, second[ii, b, tt])]:
        freq = fi[ii, q, tt]
        supported = (amp > 1e-08) & (freq > 0) & (freq < fs / 2)
        fields.extend(
            [
                np.where(supported, v, np.nan)
                for v in [freq, amp, np.angle(mor[ii, q, tt]), CENTRES[q]]
            ]
        )
    return np.stack(fields, -1).astype("f")


def build(k):
    waves, _, _, _ = partitions()
    fp = OUT / "results" / f"crestas_{k}.npy"
    if fp.is_file():
        return
    tmp = fp.with_suffix(".tmp.npy")
    a = np.lib.format.open_memmap(
        tmp, mode="w+", dtype="float32", shape=(len(waves), CLOCK, 8)
    )
    for j in range(0, len(waves), 64):
        a[j : j + 64] = ridges(waves[j : j + 64, :: N // k], k)
        if (j + 64) % 2048 == 0:
            print("Progress", k, j + 64, flush=True)
    a.flush()
    del a
    tmp.replace(fp)
