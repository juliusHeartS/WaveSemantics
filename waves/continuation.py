"""Fit local continuation scores and sample within spectral energy limits."""

import json
from functools import lru_cache

import torch

from . import KS, N
from .fit_spectrum import load_model
from .paths import HERE, load
from .spectral import CLOCKS, NF, L, conjugate_sym, normalizar, overlap, sym


@lru_cache(maxsize=1)
def parent():
    return load_model("generador_semantico.pt")


def location(family):
    assert family == "sinteticos"
    net = parent()

    def conditional(y):
        v, mu, sd = normalizar(y)
        Y, p = net.codificar(v)
        k = y.shape[-1]
        d = N // k
        m = L // d
        a, beta, quad, amp, gate = p.unbind(1)
        footprint = torch.log(Y.abs()[:, :, torch.arange(NF) % m].clamp_min(1e-08))
        band = (torch.arange(NF) * N / L / (k / 2)).clamp(max=8)
        inp = torch.stack(
            [
                a / 5,
                beta / 5,
                quad / 5,
                amp / 5,
                gate / 5,
                footprint / 6,
                band.expand_as(a),
            ],
            1,
        )
        base, sensitivity = net.activacion(inp).unbind(1)
        style = (net.estilo(torch.zeros(1, 8)) @ net.base_estilo).tanh()
        level = base + sensitivity.tanh() * style
        logp = (
            net.log_prior
            + 8 * torch.tanh(a / 5)
            + style * torch.sigmoid(gate) * 2
            + 18 * (level / 6).tanh()
        )
        power = sym(logp.exp()).reshape(len(y), CLOCKS, d, m)
        w = power / power.sum(-2, keepdim=True).clamp_min(1e-30)
        gain = (
            conjugate_sym(
                torch.complex(0.35 * beta.tanh(), 0.35 * quad.tanh())
            ).reshape_as(w)
            * w.sqrt()
        )
        u = gain * Y[:, :, None, :]
        return (
            overlap(
                (w * Y[:, :, None, :] + u - w * u.sum(-2, keepdim=True)).flatten(-2)
            )
            * sd
            + mu
        )

    return conditional


def sample(p, delta, k):
    z = np.fft.rfft(p.astype("d"), axis=-1)
    h = np.fft.rfft(delta, axis=-1)[:, None]
    bound = np.ones(p.shape[:2])
    limit = 10 ** (0.24 / 10)
    for band in np.array_split(np.arange(1, k // 2 + 1), 3) + np.array_split(
        np.arange(k // 2 + 1, N // 2 + 1), 3
    ):
        zz = z[..., band]
        hh = h[..., band]
        power = (zz.real**2 + zz.imag**2).sum(-1)
        a = (hh.real**2 + hh.imag**2).sum(-1)
        b = (zz.conj() * hh).real.sum(-1)
        upper = (limit - 1) * power
        root = np.sqrt(np.maximum(0, b * b + a * upper))
        tmax = np.where(
            b >= 0, upper / (b + root).clip(1e-100), (root - b) / a.clip(1e-100)
        )
        deficit = (1 - 1 / limit) * power
        disc = b * b - a * deficit
        tmin = np.where(
            (b < 0) & (disc >= 0),
            deficit / (-b + np.sqrt(disc.clip(0))).clip(1e-100),
            np.inf,
        )
        bound = np.minimum(bound, np.where(a > 1e-60, np.minimum(tmax, tmin), 1.0))
    u = np.maximum(0, bound)
    q = (p + u[:, :, None] * delta[:, None]).astype("f")
    return (q, u)


import joblib
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample
from sklearn.ensemble import HistGradientBoostingRegressor

from .regularity import leg, reliability


def alternatives(y, centre):
    n, k = y.shape
    d = N // k
    mu = centre(torch.from_numpy(y.astype("float32"))).numpy().astype("d")
    mu[:, ::d] = y
    t = np.arange(k)
    u = np.arange(N) / d
    sec = y[:, -1] - y[:, -2]
    line = (y[:, -1:] - y[:, :1]) / (k - 1)
    de = y - y[:, :1] - line * t
    odd = np.concatenate((de, -de[:, -2:0:-1]), axis=-1)
    spec_odd = resample(odd, odd.shape[1] * d, axis=-1)[:, :N] + y[:, :1] + line * u
    spec = resample(y, N, axis=-1)
    q8 = leg(y, k, 8).reshape(n, N)
    q4 = leg(y, k, 4).reshape(n, N)
    pchip = PchipInterpolator(t, y, axis=-1)(u)
    spline = CubicSpline(t, y, axis=-1, bc_type="natural")(u)
    for z in (pchip, spline):
        z[:, -d:] = y[:, -1, None] + sec[:, None] * (u[-d:] - (k - 1))
    cand = np.stack([mu, spec, spec_odd, q4, q8, pchip, spline], -1).reshape(
        n, k, d, -1
    )
    cand[:, :, 0] = y[:, :, None]
    return cand


def info(y, cand):
    n, k, d, h = cand.shape
    diff = np.diff(y, axis=-1, append=y[:, -1:])
    sc = np.maximum(
        y.std(-1, keepdims=True) * 1e-08 + 1e-12,
        np.sqrt(uniform_filter1d(diff**2, 9, axis=-1, mode="nearest").clip(0)),
    )
    miss, rms = reliability(y)
    xs = [
        np.log1p(abs(miss) / sc),
        np.log1p(rms / sc),
        np.log(sc / np.maximum(1e-12, y.std(-1, keepdims=True))),
        np.broadcast_to(np.log1p(np.minimum(np.arange(k), np.arange(k)[::-1])), (n, k)),
    ]
    for off in (-4, -2, -1, 0, 1, 2, 4):
        xs.append(np.take(diff, np.clip(np.arange(k) + off, 0, k - 1), axis=-1) / sc)
    ff = np.fft.rfft(y - y.mean(-1, keepdims=True), axis=-1)
    powr = abs(ff) ** 2
    for ids in np.array_split(np.arange(1, powr.shape[-1]), 5):
        xs.append(
            np.broadcast_to(
                np.log1p(
                    powr[:, ids].sum(-1, keepdims=True)
                    / powr.sum(-1, keepdims=True).clip(1e-18)
                    * 1000
                ),
                (n, k),
            )
        )
    xs.append(
        np.broadcast_to(
            (y[:, 0, None] - y[:, -1, None]) / (sc.mean(-1, keepdims=True) + 1e-12),
            (n, k),
        )
    )
    a = cand - cand[:, :, :, 0, None]
    for j in range(1, h):
        xs.extend(
            [a[:, :, d // 2, j] / sc, np.sqrt((a[:, :, :, j] ** 2).mean(-1)) / sc]
        )
    return np.arcsinh(np.clip(np.stack(xs, -1), -100000000.0, 100000000.0)).astype("f")


def gain(xx, cand):
    n, k, d, h = cand.shape
    delta = cand - cand[:, :, :, 0, None]
    resid = xx.reshape(n, k, d) - cand[:, :, :, 0]
    vel = np.diff(delta.reshape(n, N, h), axis=1, append=delta[:, -1, -1:, :]).reshape(
        delta.shape
    )
    rvel = np.diff(resid.reshape(n, N), axis=1, append=resid[:, -1, -1:]).reshape(
        n, k, d
    )
    slope = np.mean(np.diff(xx, axis=-1) ** 2, axis=-1).clip(1e-20)[:, None, None]
    amp = xx.var(-1).clip(1e-20)[:, None, None]
    a = (2 * vel * rvel[:, :, :, None] - vel**2).mean(2) / slope
    b = (2 * delta * resid[:, :, :, None] - delta**2).mean(2) / amp
    mass = (vel**2).mean(2) / slope + 0.6 * (delta**2).mean(2) / amp
    return (a + 0.6 * b, mass)


@torch.no_grad()
def train(family):
    w, sp, _ = load()
    centre = location(family)
    raw = w[np.random.default_rng(19341).permutation(sp["training"])[:1152]]
    for k in KS:
        f = HERE / "continuation" / f"continuacion_{k}.joblib"
        if f.exists():
            continue
        d = N // k
        rng = np.random.default_rng(k + 29001)
        inputs = []
        labels = []
        weights = []
        for i in range(0, len(raw), 16):
            xx = raw[i : i + 16].astype("d")
            y = xx[:, ::d].copy()
            c = alternatives(y, centre)
            ff = info(y, c)
            gg, mm = gain(xx, c)
            for j in range(len(xx)):
                mass = mm[j, :, 1:].max(-1)
                p = mass / mass.sum() if mass.sum() > 1e-20 else np.ones(k) / k
                ids = rng.choice(k, min(k, 180), replace=True, p=0.45 * p + 0.55 / k)
                inputs.append(ff[j, ids])
                labels.append(gg[j, ids, 1:] / mm[j, ids, 1:].clip(1e-14))
                weights.append(mm[j, ids, 1:])
        F = np.concatenate(inputs)
        lab = np.concatenate(labels)
        w = np.concatenate(weights)
        models = []
        for j in range(lab.shape[-1]):
            ww = np.clip(
                np.sqrt(w[:, j] / (np.median(w[w[:, j] > 1e-15, j]) + 1e-15)), 0.1, 12
            )
            m = HistGradientBoostingRegressor(
                max_iter=65,
                max_leaf_nodes=23,
                min_samples_leaf=90,
                l2_regularization=3,
                early_stopping=False,
                random_state=23,
            )
            m.fit(F, lab[:, j].clip(-3, 3), sample_weight=ww)
            models.append(m)
        tmp = f.with_suffix(".tmp")
        joblib.dump(models, tmp)
        tmp.replace(f)
        print("Progress", k, flush=True)


def decode(y, centre, models, other=None):
    c = alternatives(y.astype("d"), centre)
    ff = info(y.astype("d"), c)
    if other is not None:
        alt = alternatives(other.astype("d"), centre)
        foreign = info(other.astype("d"), alt)
        ff[:, :, :17] = foreign[:, :, :17]
    est = np.stack(
        [m.predict(ff.reshape(-1, ff.shape[-1])).reshape(y.shape) for m in models], -1
    )
    _, mass = gain(c[:, :, :, 0].reshape(len(y), N), c)
    score = est * mass[:, :, 1:]
    idx = 1 + score.argmax(-1)
    best = np.take_along_axis(c, idx[:, :, None, None], axis=-1)[..., 0]
    conf = np.take_along_axis(est, (idx - 1)[:, :, None], axis=-1)[..., 0]
    return (best - c[:, :, :, 0], conf)


class Generador:
    def __init__(self):
        self.centre = location("sinteticos")
        folder = HERE / "continuation"
        self.cfg = json.loads(
            (folder / "continuacion_fina_desarrollo.json").read_text()
        )["decisiones"]
        self.policies = {
            k: joblib.load(folder / f"continuacion_{k}.joblib") for k in KS
        }

    @torch.inference_mode()
    def generar(self, y, draws, seed):
        g = parent().generar(y, draws=draws, seed=seed)
        k = y.shape[-1]
        cfg = self.cfg[str(k)]
        if not cfg["valido"]:
            return g
        delta, prob = decode(y, self.centre, self.policies[k])
        step = (delta * ((prob > cfg["umbral"]) * cfg["tasa"])[:, :, None]).reshape(
            len(y), N
        )
        out, _ = sample(g, step, k)
        return out
