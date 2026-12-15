"""Generate complete candidates, retain the observations and rank without a target."""

from functools import cached_property

import joblib
import numpy as np
import torch

from . import KS, WORK, N
from .ranking import Reference


def observations(y):
    y = np.ascontiguousarray(np.atleast_2d(y), dtype=np.float32)
    if y.ndim != 2 or y.shape[1] not in KS or not len(y) or not np.isfinite(y).all():
        raise ValueError("Supply finite observations with shape (batch, K).")
    return y


def finish(y, g, c, ranks, policy):
    d = N // y.shape[1]
    if (
        not np.isfinite(g).all()
        or not np.isfinite(c).all()
        or not np.all(g[:, :, ::d] == y[:, None])
        or not np.array_equal(c[:, ::d], y)
    ):
        raise ValueError("Sampling constraint failed")
    ix = ranks[policy]
    return dict(
        draws=g,
        conformer=c,
        selected=g[np.arange(len(y)), ix],
        candidate=ix + 1,
        **ranks,
    )


class Synthetic:
    def __init__(self, k, bank=None):
        from .carrier import Generador
        from .conformer import ConformerObservado
        from .zones import Copia

        self.k = k
        self.net = Copia(k)
        self.carrier = Generador()
        self.bank = bank
        self.conformer = ConformerObservado().eval()
        self.conformer.load_state_dict(
            torch.load(
                WORK / "carrier/models/conformer.pt",
                map_location="cpu",
                weights_only=True,
            )["model"]
        )

    @cached_property
    def trees(self):
        return joblib.load(WORK / f"paths/multik/modelo/eleccion_{self.k}.joblib")

    def select(self, y, g, ll, dist):
        from .zones import prueba_rasgos, vec

        if self.k == 2500:
            return dist.argmin(1)
        a = prueba_rasgos(y, g, ll)
        name = "local"
        if self.k in (625, 1000, 1250):
            name = "vecinos"
            a = vec(a)
        z = (
            self.trees[name]
            .predict(a.reshape(-1, a.shape[-1]))
            .reshape(a.shape[:-1])
            .sum(-1)
        )
        return np.where(z == z.max(-1, keepdims=True), dist, np.inf).argmin(1)

    @torch.inference_mode()
    def __call__(self, y, seed, policy="fourier"):
        y = observations(y)
        if y.shape[1] != self.k:
            raise ValueError("Grid mismatch")
        if self.bank is None:
            self.bank = synthetic_bank(policy == "local_global")
        base = self.carrier.generar(y, 8, seed)
        ll = self.net.predecir(y)
        g = self.net.emitir(y, base, ll, seed)
        ranking = self.bank.rank(g)
        ranking["learned"] = self.select(y, g, ll, ranking["global_distance"])
        return finish(
            y, g, self.conformer(torch.from_numpy(y)).numpy(), ranking, policy
        )


def synthetic_bank(local=False):
    from .data import load

    x, split, _ = load()
    return Reference(x[np.sort(split["training"])], 5000, local)


class EEG:
    def __init__(self):
        from .fit_eeg import model_for
        from .lemon import FS, table, waves

        self.model = model_for("generador").eval()
        self.conformer = model_for("conformer").eval()
        self.bank = Reference(waves(table().query("rol=='A'")), FS)

    @torch.inference_mode()
    def __call__(self, y, seed):
        from .eeg_model import generate

        y = observations(y)
        t = torch.tensor(y)
        g = generate(self.model, t, N // t.shape[1], 8, seed)
        return finish(
            y, g, self.conformer(t).numpy(), self.bank.rank(g), "local_global"
        )
