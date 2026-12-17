"""Temporal encoder, objective and frozen feature interface from the fitted model."""

import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from waves import KS, ROOT, WORK, N, carrier, order, ridges, zoom
from waves.data import digest


def kernel():
    """Fixed lag coefficients stored as a non-trainable buffer."""
    lag = torch.arange(19)[None, :] - torch.arange(19)[:, None]
    decay = torch.exp(
        -lag.abs()[None] / torch.tensor([1.0, 2.0, 4.0, 8.0])[:, None, None]
    )
    taps = torch.stack([decay * (lag < 0), decay * (lag == 0), decay * (lag > 0)])
    return taps / taps.sum(-1, keepdim=True).clamp_min(1e-6)


class Bloque(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.norm = nn.LayerNorm(64)
        self.proj = nn.Linear(64, 192)
        self.out = nn.Linear(64, 64)
        self.register_buffer("taps", kernel())
        self.conv = nn.Sequential(
            nn.Conv1d(64, 64, 5, padding=2, groups=64), nn.SiLU(), nn.Conv1d(64, 64, 1)
        )
        self.ff = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64)
        )

    def forward(self, x):
        b = x.shape[0]
        z = self.proj(self.norm(x)).view(b, 19, 3, 4, 16).permute(2, 0, 3, 1, 4)
        if self.attention:
            q, k, v = z.unbind(0)
            h = ((q @ k.transpose(-1, -2)) * 0.25).softmax(-1) @ v
        else:
            h = (self.taps[:, None] @ z).sum(0) / (3.0**0.5)
        x = x + self.out(h.transpose(1, 2).reshape(b, 19, 64))
        x = x + self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.ff(x)


class Trayectoria(nn.Module):
    """Transformer sequence model and trainable readout."""

    def __init__(self, net, attention):
        super().__init__()
        self.register_buffer("grid", net.anterior.weight.detach().cpu().clone())
        self.pos = nn.Parameter(torch.randn(1, 19, 64) * 0.02)
        self.layers = nn.Sequential(Bloque(attention), Bloque(attention))
        self.final = deepcopy(net.final).cpu().requires_grad_(True)
        self.peso = nn.Parameter(net.peso.detach().cpu().clone())

    def forward(self, loc, blocks, base):
        temporal = self.layers(blocks.transpose(1, 2) + self.pos).transpose(1, 2)
        h = self.final(loc + temporal @ self.grid.T)
        z = h[:, :21] + self.peso * base
        return z[:, :20].contiguous(), z[:, 20].contiguous(), h[:, 21].contiguous()


def objective(out, zone, level, freq):
    return zoom.loss(out[:2], zone, level) + 0.65 * F.smooth_l1_loss(
        out[2], freq, beta=0.2
    )


def unpack(net, obs, r, k):
    x, z, a = [torch.from_numpy(v) for v in order.tuplas(obs, r, k)]
    b = net.anterior
    h = b.net[:-1](torch.cat([x, (b.weight @ b.zoom(z)).transpose(1, 2)], dim=1))
    loc = net.inicio(torch.cat([h, a], dim=1))
    return loc, loc @ (b.weight / b.weight.sum(0)), b.net[-1](h)


WEIGHTS = ROOT / "weights" / "transformer"
CHECKPOINTS = json.loads((ROOT / "config/transformer.json").read_text())


def checkpoint(k, directory=WEIGHTS):
    """Validate the release weights before loading tensors on CPU."""
    if k not in KS:
        raise ValueError(f"Unsupported K={k}")
    path = Path(directory) / f"Transformer_{k}.pt"
    if Path(directory).resolve() == WEIGHTS.resolve():
        meta = CHECKPOINTS[str(k)]
        if digest(path) != meta["sha256"]:
            raise ValueError(f"Incorrect checkpoint checksum for K={k}")
    else:
        meta = json.loads(path.with_suffix(".json").read_text())
        if digest(path) != meta["sha256"]:
            raise ValueError(f"Incorrect fitted checkpoint checksum for K={k}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["K"], ck["arm"], ck["epoch"]) != (k, "Transformer", meta["epoch"]):
        raise ValueError(f"Unexpected model or epoch for K={k}")
    return ck


@lru_cache(maxsize=2)
def spectral_search(local):
    from .inference import synthetic_bank
    from .trajectory_metrics import Minimo

    bank = synthetic_bank(local)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    return Minimo(bank.whole, dev), Minimo(bank.local, dev) if local else None


def rank(draws, local):
    from .ranking import ventanas

    whole, parts = spectral_search(local)
    distance = whole.distances(draws)
    ranks = dict(global_distance=distance, fourier=distance.argmin(axis=1))
    if local:
        a = parts.distances(ventanas(draws))
        order = np.argsort(np.linalg.norm(a, axis=-1), axis=1, kind="stable").argsort(
            axis=1
        )
        ranks.update(
            local_distance=a,
            local_global=np.where(order < 4, distance, np.inf).argmin(axis=1),
        )
    return ranks


class Synthetic:
    """Conditional Transformer. Call with observations only, never the target waveform."""

    def __init__(self, k, *, weights=WEIGHTS):
        from .conformer import ConformerObservado
        from .relation import Relacion
        from .zones import Copia

        ck = checkpoint(k, weights)
        self.k = k
        self.conformer = ConformerObservado().eval()
        control = torch.load(
            WORK / "carrier/models/conformer.pt", map_location="cpu", weights_only=True
        )
        self.conformer.load_state_dict(control["model"])
        if Path(weights).resolve() == WEIGHTS.resolve():
            # Load just the feature extractor. Transformer weights supply the full readout.
            self.encoder = Relacion()
            del self.encoder.pasos
            raw = torch.load(
                WORK / f"paths/features/encoder_{k}.pt",
                weights_only=True,
                map_location="cpu",
            )
            if set(raw) != {
                key
                for key in self.encoder.state_dict()
                if key.startswith(("anterior.", "inicio."))
            }:
                raise ValueError("Unexpected feature extractor contents")
            for name in ("anterior", "inicio"):
                getattr(self.encoder, name).load_state_dict(
                    {
                        key.split(".", 1)[1]: v
                        for key, v in raw.items()
                        if key.startswith(name + ".")
                    },
                    strict=True,
                )
            self.encoder.eval().requires_grad_(False)
            self.net = Copia(k, encoder=self.encoder)
        else:
            self.net = Copia(k)
            self.encoder = order.network(self.net, k).eval().requires_grad_(False)
        self.temporal = Trayectoria(self.encoder, True)
        self.temporal.load_state_dict(ck["state"], strict=True)
        self.temporal.eval()
        # The trained readout above is the only one used in inference.
        self.encoder.final = self.temporal.final
        self.encoder.peso = self.temporal.peso
        p = WORK / "paths/models"
        policy = p / f"politica_{k}.json"
        self.innovation = json.loads(policy.read_text())["innovacion"]
        self.carrier = carrier.local(k)
        if Path(weights).resolve() == WEIGHTS.resolve():
            with np.load(WORK / f"paths/features/transitions_{k}.npz") as a:
                self.carrier.transition = {key: a[key] for key in ("ratio", "marginal")}
        self.beta = json.loads((p / f"secuencia_{k}.json").read_text())["beta"]

    @torch.inference_mode()
    def __call__(self, y, seed, policy="fourier"):
        from .inference import finish, observations

        y = observations(y)
        k = self.k
        if y.shape[1] != k or policy not in ("fourier", "local_global"):
            raise ValueError("Check input width and use 'fourier' or 'local_global'.")
        base = self.carrier.generar(
            y, 8, seed, innovation=self.innovation, beta=self.beta
        )
        features = unpack(self.encoder, y, ridges.ridges(y, k), k)
        logits = self.temporal(*features)[0][:, : N // k].transpose(1, 2).numpy()
        draws = self.net.emitir(y, base, logits, seed)
        control = self.conformer(torch.from_numpy(y)).numpy()
        return finish(y, draws, control, rank(draws, policy == "local_global"), policy)
