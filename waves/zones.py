"""Infer frequency zones, couple draws and train the conditional selector."""

import json

import joblib
import numpy as np
import torch

from . import KS, WORK, zoom
from .carrier import Generador as Oficial
from .descriptors import describe
from .frames import partitions
from .metrics import metricas, transform, tres
from .relation import M, Relacion, Relacional, crestas
from .ridges import ridges

HOME = WORK / "paths/multik"

from scipy import fft, signal
from scipy.ndimage import convolve1d, uniform_filter1d
from torch import nn

O = HOME / "results"
W = HOME / "modelo"


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def features(y, r):
    k = y.shape[1]
    x = y.astype("f")
    s = x.std(1, keepdims=True).clip(1e-06)
    u = (x - x.mean(1, keepdims=True)) / s
    pos = (zoom.T_GAP * k).astype(int)
    spec = []
    for width in zoom.DURACIONES:
        n = round(k * width)
        ix = np.ceil((zoom.CENTROS - width / 2) * k - 1e-09).astype(int)[
            :, None
        ] + np.arange(n)
        win = (
            (0.5 + 0.5 * np.cos(2 * np.pi * (ix / k - zoom.CENTROS[:, None]) / width))
            * ((ix >= 0) & (ix < k))
        ).astype("f")
        data = u[:, ix.clip(0, k - 1)]
        level = (data * win).sum(-1, keepdims=True) / win.sum(-1, keepdims=True)
        mag = abs(fft.rfft((data - level) * win)) / win.sum(-1, keepdims=True)
        bins = np.linspace(0, mag.shape[-1], int(round(250 * width)) // 2 + 2).astype(
            int
        )[:-1]
        spec.append(np.log1p(15 * np.maximum.reduceat(mag, bins, axis=-1)))
    a = np.nan_to_num(r)[:, np.round(zoom.T_GAP * 100).astype(int).clip(0, 99)]
    signs = [
        2 * a[..., 0] / k,
        2 * a[..., 4] / k,
        np.log1p(a[..., 1] / s),
        np.log1p(a[..., 5] / s),
        np.sin(a[..., 2]),
        np.cos(a[..., 2]),
        np.sin(a[..., 6] - a[..., 2]),
        np.cos(a[..., 6] - a[..., 2]),
    ]
    du = np.diff(u, axis=1, append=u[:, -1:])
    ad = (np.roll(du, 1, axis=1) + np.roll(du, -1, axis=1)) * 0.5
    for n in (5, round(0.032 * k), round(0.1 * k)):

        def block(z):
            return uniform_filter1d(z, n, axis=1, mode="nearest")[:, pos]

        en = block(du * du)
        q = (block(ad * du) / (en + 1e-07)).clip(-1, 1)
        signs.extend(
            [
                np.arccos(q) / np.pi,
                np.log1p(en),
                np.sqrt((block(ad * ad) - q * q * en).clip(0)),
            ]
        )
    return (
        np.stack((u[:, pos], np.log(s).repeat(250, axis=1)), 1),
        np.concatenate(spec, axis=-1),
        np.stack(signs, 1).astype("f"),
    )


def labels(x, k):
    y = x[:, :: 5000 // k]
    v = (x - y.mean(1, keepdims=True)) / y.std(1, keepdims=True).clip(1e-06)
    a = np.lib.stride_tricks.sliding_window_view(
        np.pad(v, ((0, 0), (70, 90)), mode="reflect"), 160, axis=-1
    )[:, ::20, :][:, :250]
    h = np.hanning(160).astype("f")
    p = abs(fft.rfft(h * (a - (h * a).sum(-1, keepdims=True) / h.sum()))) / h.sum()
    ix = p[:, :, 1:].argmax(-1) + 1
    l, c, r = [
        np.log(
            np.take_along_axis(p, (ix + i).clip(1, 80)[..., None], axis=-1)[..., 0]
            + 1e-08
        )
        for i in (-1, 0, 1)
    ]
    hz = (ix + (0.5 * (r - l) / (2 * c - l - r).clip(1e-05)).clip(-0.5, 0.5)) * 31.25
    return ((2 * hz / k).astype("int64").clip(0, 5000 // k - 1), c.clip(-5, 1))


def train(k):
    assert k in KS and k != 250 and (not (W / f"{k}.pt").exists())
    torch.manual_seed(92000 + k)
    rng = np.random.default_rng(91200 + k)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    w, fi, dev, _ = partitions()
    ids = np.r_[fi, dev]
    hi = crestas(5000)
    lo = crestas(k)
    cols = []
    print("Progress", k, flush=True)
    for j in range(0, len(ids), 32):
        a = ids[j : j + 32]
        x = w[a]
        obs = x[:, :: 5000 // k]
        freq = (
            np.nan_to_num(
                hi[a][:, np.round(zoom.T_GAP * 100).astype(int).clip(0, 99), 0]
            )
            / k
        )
        cols.append((*features(obs, lo[a]), *labels(x, k), freq))
    bundle = [torch.from_numpy(np.concatenate(v)).to(device) for v in zip(*cols)]
    del cols
    net = Relacion()
    net.load_state_dict(
        torch.load(M / "relacion_250.pt", map_location="cpu", weights_only=True)[
            "state"
        ]
    )
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00085)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24, eta_min=4e-05)
    hist = []
    best = float("inf")
    be = 0
    for ep in range(1, 25):
        lossvals = []
        for fit, order in [
            (True, rng.permutation(len(fi))),
            (False, np.arange(len(fi), len(ids))),
        ]:
            net.train(fit)
            vals = []
            with torch.set_grad_enabled(fit):
                for rows in np.array_split(order, len(order) // 64):
                    ix = torch.as_tensor(rows, device=device)
                    x, z, r, zone, level, f = [v[ix] for v in bundle]
                    o = net(x, z, r)
                    loss = zoom.loss(
                        o[:2], zone, level
                    ) + 0.65 * nn.functional.smooth_l1_loss(o[2], f, beta=0.2)
                    if fit:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    vals.append(loss.detach())
            lossvals.append(torch.stack(vals).mean().item())
        sched.step()
        hist.append([ep, *lossvals])
        if lossvals[1] < best:
            best = lossvals[1]
            be = ep
            torch.save(
                dict(
                    state={key: v.cpu() for key, v in net.state_dict().items()},
                    epoch=ep,
                    k=k,
                ),
                W / f"{k}.pt",
            )
        write(W / f"historial_{k}.json", hist)
        print(k, ep, be, lossvals, flush=True)
        if ep - be >= 5:
            break
    write(W / f"fin_{k}.json", dict(epoca=be, epocas=ep, perdida=best))


class Copia:
    def __init__(self, k, *, encoder=None):
        if k not in KS:
            raise ValueError(k)
        self.k = k
        if encoder is not None:
            self.model = Relacional(encoder) if k == 250 else encoder
            return
        if k == 250:
            self.model = Relacional()
        else:
            self.model = Relacion().eval()
            self.model.load_state_dict(
                torch.load(W / f"{k}.pt", map_location="cpu", weights_only=True)[
                    "state"
                ]
            )

    @torch.inference_mode()
    def predecir(self, y, r=None):
        k = self.k
        if r is None:
            r = ridges(y, k)
        if k == 250:
            return self.model.logits(y, r)
        o = self.model(*(torch.from_numpy(a) for a in features(y, r)))[0]
        return o[:, : 5000 // k].transpose(1, 2).numpy()

    def emitir(self, y, old, logits, seed):
        k = self.k
        n, J, N = old.shape
        if k == 250:
            return self.model.sintetizar(y, self.model.rutas(logits, J, seed), old)
        d = 5000 // k
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        h = np.hanning(11)
        p = convolve1d(p, h / h.sum(), axis=1, mode="nearest")
        loc = ((np.arange(k) + 0.5) * 250 / k - 0.5).clip(0, 249)
        left = loc.astype(int)
        frac = (loc - left)[None, :, None]
        cum = np.cumsum(
            p[:, left] * (1 - frac) + p[:, (left + 1).clip(0, 249)] * frac, axis=-1
        )
        u = (
            np.random.default_rng(seed + 90017).random((n, 1)) + np.arange(J)[None] / J
        ) % 1
        z = (cum[:, None] < u[:, :, None, None]).sum(-1).clip(0, d - 1)
        mu = y.mean(-1, keepdims=True)
        v = y - mu
        ext = np.concatenate([v, v[:, -2:0:-1]], axis=1)
        env = signal.resample(signal.hilbert(ext, axis=1), ext.shape[1] * d, axis=1)[
            :, :N
        ].reshape(n, k, d)
        a = np.arange(d)
        m = np.where(a % 2 == 0, a // 2, -(a + 1) // 2)
        osc = np.exp(2j * np.pi * m[:, None] * np.arange(1, d) / d).astype("complex64")
        out = np.empty((n, J, k, d), dtype=old.dtype)
        out[:, :, :, 0] = y[:, None]
        out[:, :, :, 1:] = mu[:, None, :, None] + (env[:, None, :, 1:] * osc[z]).real
        out = out.reshape(old.shape)
        low = (z == 0).all(-1)
        out[low] = old[low]
        return out


def calcular(x, g):
    z = metricas(x, g)
    quiet = abs(transform(x, 200)) ** 2
    q = (
        (z["real"] < 100)
        & (z["ref_sharp"] >= 0.5)
        & (quiet[..., 12:].sum(-1) < 0.01 * quiet[..., 1:].sum(-1).clip(1e-20))
    )
    p = abs(transform(g, 200)) ** 2
    false = q[:, None] & (p[..., 12:].sum(-1) > 0.1 * p[..., 1:].sum(-1).clip(1e-20))
    high = tres(z["high"])
    hit = tres(z["both"])
    fast = hit & high[:, None]
    aligned = fast & tres(z["coherence"] >= 0.8)
    reward = np.pad((fast.astype("f") + aligned) / 2, ((0, 0), (0, 0), (1, 1))) - false
    return (z, high, q, hit, fast, aligned, false, reward)


def prueba_rasgos(y, g, logits):
    k = y.shape[-1]
    cx = describe(y, k)
    cg = describe(g, 5000)
    score = logits.reshape(len(g), 25, 10, -1)
    p = np.exp(score - score.max(-1, keepdims=True))
    p = (p / p.sum(-1, keepdims=True)).mean(2)
    freq = cg[..., 0]
    zone = (2 * freq / k).astype(int).clip(0, p.shape[-1] - 1)
    lk = np.take_along_axis(p[:, None], zone[..., None], axis=-1)[..., 0]
    votes = (abs(freq[:, :, None] - freq[:, None, :]) <= 25).mean(axis=2)
    x = np.concatenate(
        [
            np.broadcast_to(cx[:, None], cg.shape),
            cg,
            np.stack(
                (
                    lk,
                    votes,
                    cg[..., 1] - cx[:, None, :, 1],
                    abs(freq - cx[:, None, :, 0]),
                    abs(abs((freq + k / 2) % k - k / 2) - cx[:, None, :, 0]),
                ),
                -1,
            ),
        ],
        axis=-1,
    ).astype("f")
    return x


def vec(x):
    add = [x]
    for h in (-2, -1, 1, 2):
        ix = np.arange(25) + h
        v = x[:, :, ix.clip(0, 24)][:, :, :, [0, 1, 11, 13, 22, 23]]
        v[:, :, (ix < 0) | (ix > 24)] = -999
        add.append(v)
    return np.concatenate(add, -1)


def preparar_selector(k):
    from sklearn.ensemble import HistGradientBoostingRegressor

    w, fi, _, _ = partitions()
    gen = Copia(k)
    original = Oficial()
    rr = crestas(k)
    blocks = []
    ytrain = []
    for j in range(0, 2048, 16):
        ids = fi[j : j + 16]
        x = w[ids]
        y = x[:, :: 5000 // k].copy()
        sd = 198400 + k + j
        l = gen.predecir(y, rr[ids])
        old = original.generar(y, 8, sd)
        new = gen.emitir(y, old, l, sd)
        for g in [new] if k == 250 else [new, old]:
            target = calcular(x, g)[-1]
            active = np.ptp(target, axis=1) > 0
            if not active.any():
                continue
            a = vec(prueba_rasgos(y, g, l)).transpose(0, 2, 1, 3)[active]
            b = (target - target.mean(1, keepdims=True)).transpose(0, 2, 1)[active]
            blocks.append(a.reshape(-1, a.shape[-1]))
            ytrain.append(b.ravel())
    x = np.concatenate(blocks)
    v = np.concatenate(ytrain)
    states = {}
    for name, a in [("local", x[:, :27]), ("vecinos", x)]:
        states[name] = HistGradientBoostingRegressor(
            max_iter=85,
            max_leaf_nodes=16,
            min_samples_leaf=60,
            learning_rate=0.08,
            l2_regularization=3,
            early_stopping=False,
            random_state=71,
        ).fit(a, v)
    joblib.dump(states, W / f"eleccion_{k}.joblib", compress=3)
    print(k, "selector fit", len(v), flush=True)
