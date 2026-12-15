"""Test aligned local frequency, power and phase at fixed physical times."""

import numpy as np
from scipy import fft


def transform(x, length):
    frames = x[..., : x.shape[-1] // length * length].reshape(*x.shape[:-1], -1, length)
    window = np.hanning(length)
    centered = frames - np.sum(frames * window, axis=-1, keepdims=True) / window.sum()
    return fft.rfft(centered * window, axis=-1) / window.sum()


def peak(z):
    return abs(z[..., 1:]).argmax(-1) + 1


def local_power(power, bins, radius=1):
    result = np.zeros(np.broadcast_shapes(power.shape[:-1], bins.shape))
    for shift in range(-radius, radius + 1):
        ix = bins + shift
        result += np.take_along_axis(
            power, ix.clip(0, power.shape[-1] - 1)[..., None], -1
        )[..., 0] * ((ix >= 1) & (ix < power.shape[-1]))
    return result


def tres(a):
    return a[..., :-2] & a[..., 1:-1] & a[..., 2:]


def metricas(x, g):
    o = transform(x, 200)
    z = transform(g, 200)
    p = abs(o) ** 2
    gp = abs(z) ** 2
    f = peak(o)
    h = peak(z)
    band = local_power(p, f)
    fraction = band / p[..., 1:].sum(-1).clip(1e-20)
    high = (f >= 12) & (fraction >= 0.5)
    cg = local_power(gp, f[:, None])
    ratio = cg / band[:, None].clip(1e-20)
    coherence = (
        local_power((z * o[:, None].conj()).real, f[:, None])
        / (cg * band[:, None]).clip(1e-25) ** 0.5
    )
    sharp = cg / gp[..., 1:].sum(-1).clip(1e-20)
    freq = abs(f[:, None] - h) <= 1
    both = freq & (ratio >= 0.5) & (ratio <= 2.0)
    return dict(
        freq=freq,
        both=both,
        coherence=coherence,
        sharp=sharp,
        ratio=ratio,
        high=high,
        real=25 * f,
        hz=25 * h,
        ref_sharp=fraction,
    )


def shared(x, ys):

    def power(a):
        v = abs(np.fft.rfft(a.astype("d"), axis=-1)[..., 1:]) ** 2
        v[..., -1] *= 0.5
        return v

    p = power(x)[:, None, :]
    q = power(ys)
    den = p.sum(-1) + q.sum(-1)
    assert (den > 0).all()
    return 2 * np.minimum(p, q).sum(-1) / den
