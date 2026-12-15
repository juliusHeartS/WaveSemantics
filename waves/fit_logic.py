"""Estimate thresholds from training records and optimise temporal relations."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import KS, N
from .data import digest
from .features import caracteristicas, energia
from .fit_spectrum import load_model
from .logic import WaveLogic, energy_score
from .paths import HERE, load, log, save
from .spectral import NF, frames, normalizar


def rules():
    w, s, r = load()
    dest = HERE / "models"
    for k in KS:
        p = dest / f"STL_K{k}.pt"
        if p.exists():
            continue
        x = torch.from_numpy(w[s["training"]])
        _, mu, sd = normalizar(x[:, :: N // k])
        rule = WaveLogic()
        rule.fit((x - mu) / sd)
        torch.save(
            dict(
                state=rule.state_dict(),
                corpus=r["native_sha256"],
                K=k,
                nombres=rule.names,
            ),
            p,
        )
        log("reglas", K=k, ondas=len(x), componentes=len(rule.names))


def load_rule(k):
    p = torch.load(HERE / "models" / f"STL_K{k}.pt", weights_only=True)
    rule = WaveLogic()
    rule.load_state_dict(p["state"])
    return rule.eval()


def refine():
    net = load_model()
    net.train()
    net.banco.requires_grad_(False)
    net.banco.eval()
    logic = {k: load_rule(k) for k in KS}
    w, s, r = load()
    rng = np.random.default_rng(60920)
    batch = 32
    schedule = {k: rng.permutation(s["training"]).reshape(-1, batch) for k in KS}
    jobs = [(int(k), j) for j in range(len(schedule[250])) for k in rng.permutation(KS)]
    opt = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad), lr=0.00012, weight_decay=0.001
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(jobs), eta_min=2.5e-05)
    dest = HERE / "models/generador_semantico.pt"
    part = dest.with_suffix(".partial")
    if dest.exists():
        raise FileExistsError(dest)
    start = 0
    if part.exists():
        q = torch.load(part, weights_only=True)
        net.load_state_dict(q["model"])
        opt.load_state_dict(q["opt"])
        sch.load_state_dict(q["sch"])
        start = q["step"]
    for i in range(start, len(jobs)):
        k, j = jobs[i]
        full = torch.from_numpy(w[schedule[k][j]])
        obs, mu, sd = normalizar(full[:, :: N // k])
        x = (full - mu) / sd
        Y, code = net.codificar(obs)
        g, lp = net.sintetizar(Y, code, k, 3, torch.Generator().manual_seed(33400 + i))
        f = caracteristicas(g)
        target = caracteristicas(x)
        losses = {n: energia(v, target[n])[0].mean() for n, v in f.items()}
        stl = energy_score(
            logic[k](g.flatten(0, 1)).reshape(len(x), 3, -1), logic[k](x)
        ).mean()
        power = frames(x)[..., :NF].abs().square()
        guide = F.smooth_l1_loss(
            lp.mean(1), (power + 0.08 * net.log_prior.exp() + 1e-10).log()
        )
        loss = (
            losses["espectro_local"]
            + losses["forma"]
            + 0.35 * losses["fase"]
            + 0.12 * stl
            + 0.05 * guide
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 0 or (i + 1) % 24 == 0:
            log(
                "aprendizaje_STL",
                paso=i + 1,
                total=len(jobs),
                K=k,
                STL=float(stl.detach()),
                total_perdida=float(loss.detach()),
            )
        if (i + 1) % 96 == 0:
            final = i + 1 == len(jobs)
            q = dict(
                model=net.state_dict(),
                step=i + 1,
                complete=final,
                corpus=r["native_sha256"],
                particion=r["partitions_sha256"],
                parent=digest(HERE / "models/traductor.pt"),
            )
            if not final:
                q.update(opt=opt.state_dict(), sch=sch.state_dict())
            tmp = part.with_suffix(".tmp")
            torch.save(q, tmp)
            tmp.replace(dest if final else part)
    save(
        "results/entrenamiento_STL.json",
        dict(ondas_distintas_por_K=8192, actualizaciones=len(jobs), sha=digest(dest)),
    )
