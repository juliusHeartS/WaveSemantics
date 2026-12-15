"""Describe local peaks, concentration, level and relative phase."""

import numpy as np
from scipy import fft


def features(frame, rate):
    n = frame.shape[-1]
    win = np.hanning(n).astype("f")
    centered = frame - (frame * win).sum(-1, keepdims=True) / win.sum()
    z = fft.rfft(centered * win, axis=-1) / win.sum()
    a = abs(z)
    i = 1 + a[..., 1:].argmax(-1)
    v = np.take_along_axis(z, i[..., None], -1)[..., 0]
    p = a * a
    total = p[..., 1:].sum(-1).clip(1e-12)
    rms = (centered**2).mean(-1) ** 0.5
    return np.stack(
        [
            i * rate / n,
            np.log(rms.clip(1e-06)),
            abs(v) ** 2 / total,
            v.real / (abs(v) + 1e-07),
            v.imag / (abs(v) + 1e-07),
            abs(v),
        ],
        -1,
    )


def describe(x, k):
    frames = x.reshape(*x.shape[:-1], 25, k // 25)
    half = frames.shape[-1] // 2
    f = features(frames, k)
    left = features(frames[..., :half], k)
    right = features(frames[..., half:], k)
    return np.concatenate((f[..., :5], left[..., :3], right[..., :3]), -1).astype("f")
