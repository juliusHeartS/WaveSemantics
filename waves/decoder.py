"""Decode one quantile per path through a modulated analytic carrier."""

import json

import numpy as np
import torch
from scipy import signal
from scipy.ndimage import convolve1d

from .carrier import Generador as Oficial
from .zoom import Camino, D, entrada


class GeneradorZoom(Oficial):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or json.loads((D / "modelo" / "sintesis.json").read_text())
        state = torch.load(
            D / "modelo" / "camino.pt", map_location="cpu", weights_only=True
        )
        self.network = Camino().eval()
        self.network.load_state_dict(state["state"])

    @torch.inference_mode()
    def logits(self, obs):
        x, z = entrada(obs)
        out, _ = self.network(torch.from_numpy(x), torch.from_numpy(z))
        return out.transpose(1, 2).numpy()

    def rutas(self, pred, draws, seed):
        temp = self.config["temperatura"]
        p = np.exp((pred - pred.max(-1, keepdims=True)) / temp)
        p = p / p.sum(-1, keepdims=True)
        if self.config["duracion"]:
            kernel = np.hanning(2 * self.config["duracion"] + 1)
            p = convolve1d(p, kernel / kernel.sum(), axis=1, mode="nearest")
        cumulative = np.cumsum(p, axis=-1)
        offset = np.random.default_rng(seed + 90017).random((len(pred), 1))
        u = (offset + np.arange(draws)[None] / draws) % 1
        return (cumulative[:, None, :, :] < u[:, :, None, None]).sum(-1).clip(0, 19)

    @staticmethod
    def sintetizar(obs, routes, oficial):
        obs = np.asarray(obs, dtype=oficial.dtype)
        mu = obs.mean(-1, keepdims=True)
        x = obs - mu
        periodic = np.concatenate((x, x[:, -2:0:-1]), axis=1)
        envelope = signal.resample(
            signal.hilbert(periodic, axis=1), periodic.shape[1] * 20, axis=1
        )[:, :5000]
        envelope = envelope.reshape(len(x), 250, 20)
        z = np.arange(20)
        m = np.where(z % 2 == 0, z // 2, -(z + 1) // 2)
        carrier = np.exp(
            2j * np.pi * m[:, None] * np.arange(1, 20)[None, :] / 20
        ).astype("complex64")
        out = np.empty((*routes.shape, 20), dtype=oficial.dtype)
        out[:, :, :, 0] = obs[:, None, :]
        out[:, :, :, 1:] = (
            mu[:, None, :, None] + (carrier[routes] * envelope[:, None, :, 1:]).real
        )
        out = out.reshape(oficial.shape)
        low = (routes == 0).all(axis=2)
        out[low] = oficial[low]
        return out

    def generar(self, observaciones, draws=8, seed=0, T=1.0, N_objetivo=5000):
        obs = np.atleast_2d(observaciones)
        if obs.ndim != 2 or obs.shape[1] != 250:
            raise ValueError("This branch requires K=250")
        reference = super().generar(obs, draws, seed, T, N_objetivo)
        path = self.rutas(self.logits(obs), draws, seed)
        return self.sintetizar(obs, path, reference)
