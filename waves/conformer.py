"""Reconstruct from observations and project onto the known sampling constraints."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import KS, N
from .blocks import ConformerBlock, physical_position
from .data import digest
from .paths import HERE, load, log, save


class ConformerObservado(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.input = nn.Linear(101, width)
        self.pos = nn.Linear(13, width)
        self.blocks = nn.Sequential(*(ConformerBlock(width) for _ in range(3)))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 50))
        self.register_buffer(
            "position", physical_position((torch.arange(100) + 0.5) / 100)
        )

    def forward(self, obs):
        k = obs.shape[1]
        d = N // k
        scale = obs.std(-1, unbiased=False, keepdim=True).clamp_min(0.05)
        mu = obs.mean(-1, keepdim=True)
        y = (obs - mu) / scale
        coeff = torch.fft.rfft(y, norm="forward")
        if k % 2 == 0:
            coeff = coeff.clone()
            coeff[:, -1] *= 0.5
        initial = torch.fft.irfft(coeff, n=N, norm="forward")
        mask = torch.zeros_like(initial)
        mask[:, ::d] = 1
        patches = torch.cat(
            [
                initial.reshape(-1, 100, 50),
                mask.reshape(-1, 100, 50),
                torch.full_like(initial[:, :100, None], k / N),
            ],
            dim=-1,
        )
        h = self.input(patches) + self.pos(self.position)[None]
        pred = (initial + self.head(self.blocks(h)).reshape_as(initial)) * scale + mu
        pred = pred.clone()
        pred[:, ::d] = obs
        return pred


def train():
    torch.manual_seed(41001)
    torch.set_num_threads(3)
    x, sp, ref = load()
    model = ConformerObservado()
    dest = HERE / "models/conformer.pt"
    checkpoint = dest.with_suffix(".partial")
    if dest.exists():
        raise FileExistsError(dest)
    batch = 32
    epochs = 2
    opt = torch.optim.AdamW(model.parameters(), lr=0.00065, weight_decay=0.001)
    rng = np.random.default_rng(41002)
    tasks = []
    for ep in range(epochs):
        idx = {k: rng.permutation(sp["training"]).reshape(-1, batch) for k in KS}
        for j in range(len(idx[KS[0]])):
            tasks.extend(((int(k), idx[k][j]) for k in rng.permutation(KS)))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(tasks), eta_min=5e-05
    )
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        start = saved["step"]
    for i in range(start, len(tasks)):
        k, ids = tasks[i]
        d = N // k
        full = torch.from_numpy(x[ids])
        obs = full[:, ::d]
        pred = model(obs)
        assert torch.equal(pred[:, ::d], obs)
        scale = obs.std(-1, keepdim=True, unbiased=False).clamp_min(0.05)
        n = (pred - full) / scale
        time_loss = F.smooth_l1_loss(n, torch.zeros_like(n), beta=0.25)
        spect = torch.log1p(20 * torch.fft.rfft(pred / scale, norm="forward").abs())
        truth = torch.log1p(20 * torch.fft.rfft(full / scale, norm="forward").abs())
        loss = time_loss + 0.15 * (spect - truth).square().mean().sqrt()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 0 or (i + 1) % 96 == 0:
            log(
                "conformer",
                paso=i + 1,
                total=len(tasks),
                K=k,
                perdida=float(loss.detach()),
            )
        if (i + 1) % 384 == 0 or i + 1 == len(tasks):
            final = i + 1 == len(tasks)
            data = dict(
                model=model.state_dict(),
                step=i + 1,
                complete=final,
                corpus=ref["native_sha256"],
                particion=ref["partitions_sha256"],
            )
            if not final:
                data.update(optimizer=opt.state_dict(), schedule=schedule.state_dict())
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(data, tmp)
            tmp.replace(dest if final else checkpoint)
    save(
        "results/entrenamiento_conformer.json",
        dict(
            sha=digest(dest),
            pasos=len(tasks),
            por_K=epochs * len(sp["training"]),
            ondas_distintas_por_K=len(sp["training"]),
            epocas_por_K=epochs,
        ),
    )
