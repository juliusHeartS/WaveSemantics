"""Fit the superlet memory and spectral decoder."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import KS, N
from .data import digest
from .features import caracteristicas, energia
from .paths import HERE, load, log, save
from .spectral import (
    NF,
    TraductorEpisodios,
    descriptores_tenues,
    frames,
    normalizar,
    prior_train,
)


def train():
    torch.set_num_threads(4)
    torch.manual_seed(52010)
    rng = np.random.default_rng(52011)
    w, sp, ref = load()
    prior = prior_train(w, sp["training"])
    net = TraductorEpisodios(prior)
    orig = {n: v.detach().clone() for n, v in net.banco.named_parameters()}
    path = HERE / "models/traductor.pt"
    part = path.with_suffix(".partial")
    if path.exists():
        raise FileExistsError(path)
    batch = 16
    steps = 1152
    opt = torch.optim.AdamW(net.parameters(), lr=0.00035, weight_decay=0.001)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-05)
    order = np.concatenate([rng.permutation(KS) for _ in range(steps // 6)])
    ids = np.concatenate([rng.permutation(sp["training"]) for _ in range(3)])
    start = 0
    if part.exists():
        s = torch.load(part, weights_only=True)
        net.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sch.load_state_dict(s["sch"])
        start = s["step"]
    for i in range(start, steps):
        k = int(order[i])
        target = torch.from_numpy(w[ids[i * batch : (i + 1) * batch]])
        y, mu, sd = normalizar(target[:, :: N // k])
        x = (target - mu) / sd
        Y, q = net.codificar(y)
        g, lp = net.sintetizar(Y, q, k, 3, torch.Generator().manual_seed(86411 + i))
        direct = caracteristicas(g)
        truth = caracteristicas(x)
        scores = {n: energia(v, truth[n])[0].mean() for n, v in direct.items()}
        weak = [
            energia(v, t)[0].mean()
            for v, t in zip(descriptores_tenues(g, k), descriptores_tenues(x, k))
        ]
        p = frames(x)[..., :NF].abs().square()
        aux = F.smooth_l1_loss(lp.mean(1), (p + 0.08 * prior.exp() + 1e-10).log())
        loss = (
            scores["espectro_local"]
            + scores["forma"]
            + 0.35 * scores["fase"]
            + 0.14 * weak[0]
            + 0.07 * weak[1]
            + 0.05 * aux
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 0 or (i + 1) % 12 == 0:
            log(
                "semantico",
                paso=i + 1,
                total=steps,
                K=k,
                perdida=float(loss.detach()),
                gradiente=float(norm),
            )
        if (i + 1) % 48 == 0:
            final = i + 1 == steps
            pack = dict(
                model=net.state_dict(),
                complete=final,
                step=i + 1,
                corpus=ref["native_sha256"],
                particion=ref["partitions_sha256"],
            )
            if not final:
                pack.update(opt=opt.state_dict(), sch=sch.state_dict())
            tmp = part.with_suffix(".tmp")
            torch.save(pack, tmp)
            tmp.replace(path if final else part)
    change = {
        n: float((v.detach() - orig[n]).norm()) for n, v in net.banco.named_parameters()
    }
    assert min(change.values()) > 0
    save(
        "results/memoria_superlet.json",
        dict(
            sha=digest(path),
            cambio_L2_parametros=change,
            ondas_distintas=len(set(ids[: steps * batch])),
            exposiciones_por_K={str(k): int((order == k).sum()) * batch for k in KS},
            frecuencias_Hz=net.banco.bank.physical_parameters()[0].detach().tolist(),
            ciclos=net.banco.bank.physical_parameters()[1].detach().tolist(),
            ordenes=[1, 2, 4, 6],
        ),
    )
    torch.save(net.banco.state_dict(), HERE / "models/memoria_superlet.pt")


def load_model(nombre="traductor.pt"):
    p = torch.load(HERE / "models" / nombre, map_location="cpu", weights_only=True)
    assert p["complete"]
    net = TraductorEpisodios(p["model"]["log_prior"])
    net.load_state_dict(p["model"])
    return net.eval()
