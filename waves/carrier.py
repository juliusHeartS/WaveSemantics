"""Sample the conditional spectral branch used for low-frequency paths."""

import json
from functools import lru_cache

import joblib
import numpy as np

from . import KS, N
from .continuation import Generador as Referencia
from .frames import OUT


@lru_cache(maxsize=6)
def local(k):
    from .conditional import Traductor

    model = Traductor(k)
    model.__dict__.update(joblib.load(OUT / "models" / f"K{k}.joblib"))
    return model


@lru_cache(maxsize=1)
def referencia():
    return Referencia()


def combinar(nueva, previa, peso, seed):
    if peso == 0:
        return nueva
    n, j, _ = nueva.shape
    rng = np.random.default_rng(seed + 50783)
    offset = rng.random((n, 1))
    pos = (offset + np.arange(j)[None] / j) % 1
    return np.where((pos < peso)[:, :, None], previa, nueva)


class Generador:
    def __init__(self, version="final"):
        if version not in ("final", "emisiones"):
            raise ValueError(version)
        self.version = version

    def generar(self, observaciones, draws=8, seed=0, T=1.0, N_objetivo=5000):
        obs = np.asarray(observaciones)
        if obs.ndim == 1:
            obs = obs[None]
        if (
            obs.ndim != 2
            or obs.shape[1] not in KS
            or N_objetivo != N
            or (T != 1.0)
            or (draws < 1)
            or (not np.isfinite(obs).all())
        ):
            raise ValueError("Check K, duration and finite observations")
        k = obs.shape[1]
        y = obs.astype("f")
        config = json.loads((OUT / "models" / f"politica_{k}.json").read_text())
        beta = (
            json.loads((OUT / "models" / f"secuencia_{k}.json").read_text())["beta"]
            if self.version == "final"
            else 0.0
        )
        new = local(k).generar(
            y, draws, seed, innovation=config["innovacion"], beta=beta
        )
        if config["peso_anterior"]:
            old = referencia().generar(y, draws, seed)
            new = combinar(new, old, config["peso_anterior"], seed)
        new = new.astype(np.result_type(obs.dtype, np.float32), copy=False)
        new[..., :: N // k] = obs[:, None]
        return new
