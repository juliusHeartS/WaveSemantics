"""Build four window spectra and estimate ordered zone probabilities."""

import json

import numpy as np
import torch
from scipy import fft
from torch import nn
from torch.nn import functional as F

from . import WORK
from .frames import partitions

D = WORK / "paths/zoom"
CENTROS = np.arange(1, 20) * 0.05
T_OBS = np.arange(250) / 250
T_GAP = (np.arange(250) + 0.5) / 250
DURACIONES = (0.1, 0.2, 0.4, 0.8)


def entrada(y):
    u = y.astype("f")
    scale = u.std(1, keepdims=True).clip(1e-06)
    norm = (u - u.mean(1, keepdims=True)) / scale
    groups = []
    for width in DURACIONES:
        n = int(round(250 * width))
        start = np.ceil((CENTROS - width / 2) * 250 - 1e-09).astype(int)
        ix = start[:, None] + np.arange(n)
        valid = (ix >= 0) & (ix < 250)
        weight = (
            0.5 + 0.5 * np.cos(2 * np.pi * (ix / 250 - CENTROS[:, None]) / width)
        ) * valid
        win = weight.astype("f")
        data = norm[:, ix.clip(0, 249)]
        m = (data * win).sum(-1) / win.sum(-1)
        a = abs(fft.rfft((data - m[:, :, None]) * win, axis=-1)) / win.sum(
            -1, keepdims=True
        )
        groups.append(np.log1p(a * 15))
    return (
        np.stack((norm, np.log(scale).repeat(250, axis=1)), 1),
        np.concatenate(groups, axis=-1),
    )


def objetivo(x):
    y = x[:, ::20]
    centered = (x - y.mean(1, keepdims=True)) / y.std(1, keepdims=True).clip(1e-06)
    padded = np.pad(centered, ((0, 0), (70, 90)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 160, axis=-1)[:, ::20, :][
        :, :250
    ]
    win = np.hanning(160).astype("f")
    residual = frames - (frames * win).sum(-1, keepdims=True) / win.sum()
    mag = abs(fft.rfft(residual * win, axis=-1)) / win.sum()
    ix = mag[:, :, 1:].argmax(-1) + 1
    l, c, r = [
        np.log(
            np.take_along_axis(mag, (ix + i).clip(1, 80)[..., None], axis=-1)[..., 0]
            + 1e-08
        )
        for i in (-1, 0, 1)
    ]
    off = (0.5 * (r - l) / (2 * c - l - r).clip(1e-05)).clip(-0.5, 0.5)
    hz = (ix + off) * 31.25
    zone = (hz / 125).astype("int64").clip(0, 19)
    return (zone, c.clip(-5, 1))


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(64, 64, 5, padding=2 * d, dilation=d),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Conv1d(64, 64, 1),
            nn.BatchNorm1d(64),
        )

    def forward(self, x):
        return F.silu(x + self.block(x))


class Camino(nn.Module):
    def __init__(self):
        super().__init__()
        width = sum((int(round(250 * w)) // 2 + 1 for w in DURACIONES))
        self.zoom = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 48))
        weight = np.maximum(1 - abs(T_GAP[:, None] - CENTROS) / 0.05, 0)
        weight /= weight.sum(1, keepdims=True)
        self.register_buffer("weight", torch.from_numpy(weight.astype("f")))
        self.net = nn.Sequential(
            nn.Conv1d(50, 64, 5, padding=2),
            nn.SiLU(),
            *[Residual(d) for d in (1, 2, 4, 8, 16, 1)],
            nn.Conv1d(64, 21, 1),
        )

    def forward(self, x, z):
        features = (self.weight @ self.zoom(z)).transpose(1, 2)
        out = self.net(torch.cat([x, features], dim=1))
        return (out[:, :20].contiguous(), out[:, 20].contiguous())


def loss(out, z, loglevel):
    logits, power = out
    probs = logits.softmax(1)
    target = (torch.arange(20, device=z.device)[None, :, None] == z[:, None]).float()
    ce = F.cross_entropy(logits, z)
    ordinal = (probs.cumsum(1) - target.cumsum(1)).square().sum(1).mean()
    delta = probs - target
    path = (
        sum(
            (
                (delta[:, :, i:] - delta[:, :, :-i]).square().sum(1).mean()
                for i in (5, 10, 20)
            )
        )
        / 3
    )
    return ce + 0.3 * ordinal + 0.4 * path + 0.15 * F.smooth_l1_loss(power, loglevel)


def fit(epochs=26):
    torch.manual_seed(82506)
    rng = np.random.default_rng(1249)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    w, fit_ids, dev, _ = partitions()
    ids = np.r_[fit_ids, dev]
    cols = []
    for j in range(0, len(ids), 32):
        x = w[ids[j : j + 32]]
        cols.append((*entrada(x[:, ::20]), *objetivo(x)))
    data = [torch.from_numpy(np.concatenate(v)).to(device) for v in zip(*cols)]
    model = Camino().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    best = np.inf
    history = []
    for ep in range(1, epochs + 1):
        nums = []
        for train, index in [
            (True, rng.permutation(len(fit_ids))),
            (False, np.arange(len(fit_ids), len(ids))),
        ]:
            model.train(train)
            scores = []
            with torch.set_grad_enabled(train):
                for ib in np.array_split(index, len(index) // 64):
                    ii = torch.as_tensor(ib, device=device)
                    x, z, t, lev = [v[ii] for v in data]
                    obj = loss(model(x, z), t, lev)
                    if train:
                        opt.zero_grad(set_to_none=True)
                        obj.backward()
                        opt.step()
                    scores.append(obj.detach())
            nums.append(torch.stack(scores).mean().item())
        schedule.step()
        improved = nums[1] < best
        if improved:
            best = nums[1]
            torch.save(
                dict(
                    state={k: v.cpu() for k, v in model.state_dict().items()},
                    epoch=ep,
                    dev=best,
                ),
                D / "modelo" / "camino.pt",
            )
        history.append(
            dict(epoca=ep, ajuste=nums[0], desarrollo=nums[1], seleccion=improved)
        )
        (D / "modelo" / "historial.json").write_text(json.dumps(history))
        print(ep, nums, improved, flush=True)
    return history
