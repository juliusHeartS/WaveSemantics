"""Generate complete candidates, retain the observations and rank without a target."""

import numpy as np
import torch

from . import KS, N
from .ranking import Reference
from .transformer import Synthetic as Synthetic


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
