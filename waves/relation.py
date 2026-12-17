"""Condition each latent site on its flanking spectral contexts."""

import json

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from torch import nn

from . import WORK, zoom
from .decoder import GeneradorZoom
from .frames import partitions
from .ridges import ridges

D = WORK / "paths/context"
R = D / "results"
M = D / "modelo"


def crestas(k):
    return np.load(D.parent / f"results/crestas_{k}.npy", mmap_mode="r")


def contexto(y, r):
    a = np.nan_to_num(r)[:, np.round(zoom.T_GAP * 100).astype(int).clip(0, 99)]
    scale = y.std(1, keepdims=True).clip(1e-06)
    u = (y - y.mean(1, keepdims=True)) / scale
    signs = [
        a[..., 0] / 125,
        a[..., 4] / 125,
        np.log1p(a[..., 1] / scale),
        np.log1p(a[..., 5] / scale),
        np.sin(a[..., 2]),
        np.cos(a[..., 2]),
        np.sin(a[..., 6] - a[..., 2]),
        np.cos(a[..., 6] - a[..., 2]),
    ]
    du = np.diff(u, axis=1, append=u[:, -1:])
    adjacent = (np.roll(du, 1, axis=1) + np.roll(du, -1, axis=1)) * 0.5
    for length in (5, 13, 25):

        def block(v):
            return uniform_filter1d(v, length, axis=1, mode="nearest")

        energy = block(du * du)
        q = (block(adjacent * du) / (energy + 1e-07)).clip(-1, 1)
        residual = block(adjacent**2) - q * q * energy
        signs.extend(
            [np.arccos(q) / np.pi, np.log1p(energy), np.sqrt(residual.clip(0))]
        )
    return np.stack(signs, 1).astype("f")


class Relacion(nn.Module):
    def __init__(self):
        super().__init__()
        self.anterior = zoom.Camino()
        self.inicio = nn.Sequential(
            nn.Conv1d(81, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            zoom.Residual(2),
        )
        self.pasos = nn.Sequential(*[zoom.Residual(d) for d in (1, 2, 4)])
        self.final = nn.Sequential(
            zoom.Residual(4), zoom.Residual(1), nn.Conv1d(64, 22, 1)
        )
        self.peso = nn.Parameter(torch.tensor(0.35))

    def forward(self, x, z, r):
        b = self.anterior
        coarse = (b.weight @ b.zoom(z)).transpose(1, 2)
        h = b.net[:-1](torch.cat([x, coarse], dim=1))
        local = self.inicio(torch.cat([h, r], dim=1))
        grid = b.weight
        blocks = local @ (grid / grid.sum(0))
        temporal = self.pasos(blocks)
        h2 = self.final(local + temporal @ grid.T)
        zhat = h2[:, :21] + self.peso * b.net[-1](h)
        return (
            zhat[:, :20].contiguous(),
            zhat[:, 20].contiguous(),
            h2[:, 21].contiguous(),
        )


def entrenar(epochs=30):
    torch.manual_seed(85022)
    rng = np.random.default_rng(832912)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    w, fit, hold, _ = partitions()
    ids = np.r_[fit, hold]
    rr = crestas(250)
    hi = crestas(5000)
    cols = []
    for j in range(0, len(ids), 32):
        ix = ids[j : j + 32]
        x = w[ix]
        obs = x[:, ::20]
        native = (
            np.nan_to_num(
                hi[ix][:, np.round(zoom.T_GAP * 100).astype(int).clip(0, 99), 0]
            )
            / 250
        )
        cols.append(
            (*zoom.entrada(obs), contexto(obs, rr[ix]), *zoom.objetivo(x), native)
        )
    data = [torch.from_numpy(np.concatenate(v)).to(dev) for v in zip(*cols)]
    net = Relacion()
    net.anterior.load_state_dict(GeneradorZoom().network.state_dict())
    net = net.to(dev)
    opt = torch.optim.AdamW(
        [
            {"params": net.anterior.parameters(), "lr": 0.0003},
            {
                "params": [
                    p
                    for n, p in net.named_parameters()
                    if not n.startswith("anterior.")
                ],
                "lr": 0.0015,
            },
        ]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=2e-05)
    history = []
    best = np.inf
    for ep in range(epochs):
        scores = []
        for fit_mode, ix in [
            (True, rng.permutation(len(fit))),
            (False, np.arange(len(fit), len(ids))),
        ]:
            net.train(fit_mode)
            losses = []
            with torch.set_grad_enabled(fit_mode):
                for batch in np.array_split(ix, len(ix) // 64):
                    ii = torch.as_tensor(batch, device=dev)
                    x, z, r, zone, level, f = [v[ii] for v in data]
                    o = net(x, z, r)
                    loss = zoom.loss(
                        o[:2], zone, level
                    ) + 0.65 * nn.functional.smooth_l1_loss(o[2], f, beta=0.2)
                    if fit_mode:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    losses.append(loss.detach())
            scores.append(torch.stack(losses).mean().item())
        schedule.step()
        history.append([ep + 1, *scores])
        if scores[1] < best:
            best = scores[1]
            torch.save(
                dict(
                    state={k: v.cpu() for k, v in net.state_dict().items()},
                    epoch=ep + 1,
                ),
                M / "relacion_250.pt",
            )
        (M / "historial.json").write_text(json.dumps(history))
        print("Progress", ep + 1, *scores, flush=True)


class Relacional(GeneradorZoom):
    def __init__(self, encoder=None):
        if encoder is not None:
            self.config = json.loads((M / "sintesis.json").read_text())
            self.network = encoder
            return
        super().__init__()
        if (M / "sintesis.json").is_file():
            self.config = json.loads((M / "sintesis.json").read_text())
        self.network = Relacion().eval()
        self.network.load_state_dict(
            torch.load(M / "relacion_250.pt", weights_only=True, map_location="cpu")[
                "state"
            ]
        )

    @torch.inference_mode()
    def logits(self, obs, rr=None):
        a = ridges(obs, 250) if rr is None else rr
        parts = (*zoom.entrada(obs), contexto(obs, a))
        return (
            self.network(*(torch.from_numpy(v) for v in parts))[0]
            .transpose(1, 2)
            .numpy()
        )
