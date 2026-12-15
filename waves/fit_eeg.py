"""Adapt the generator and Conformer on separate eyes-closed recordings."""

import numpy as np
import torch

from . import KS, WORK, N
from .conformer import ConformerObservado
from .eeg_model import Translator, inputs, loss, synthesis, target
from .eeg_rules import margins, rule_score
from .lemon import DIR, OPEN, table, waves, write

INITIAL = {
    "generador": OPEN / "traductor_reglas.pt",
    "conformer": WORK / "carrier/models/conformer.pt",
}
from torch.nn import functional as F


def model_for(name, initial=False):
    net = Translator() if name == "generador" else ConformerObservado()
    path = INITIAL[name] if initial else DIR / "pesos" / f"{name}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    key = "model" if initial and name == "conformer" else "state"
    net.load_state_dict(checkpoint[key])
    return net


def batch_loss(name, net, x, k, thresholds, seed):
    d = N // k
    y = x[:, ::d].contiguous()
    if name == "conformer":
        g = net(y)
        assert torch.equal(g[:, ::d], y)
        s = y.std(-1, keepdim=True, unbiased=False).clamp_min(0.05)
        native = (g - x) / s
        a = torch.log1p(20 * torch.fft.rfft(g / s, norm="forward").abs())
        b = torch.log1p(20 * torch.fft.rfft(x / s, norm="forward").abs())
        return (
            F.smooth_l1_loss(native, torch.zeros_like(native), beta=0.25)
            + 0.15 * (a - b).square().mean().clamp_min(1e-12).sqrt()
        )
    prepared = inputs(y, d)
    out = synthesis(net, y, d, prepared, 3, seed)
    spectral = loss(net(prepared[0]), target(x, d), prepared[1], d)
    return rule_score(out, x, thresholds).mean() + 0.4 * spectral


def training(name):
    torch.set_num_threads(3)
    torch.manual_seed(12020)
    rows = table()
    a = torch.from_numpy(waves(rows.query("rol=='A'")))
    b = torch.from_numpy(waves(rows.query("rol=='B'")))
    powers = (margins(a, torch.ones(4)).exp() * (1 + 1e-05) - 1e-05).clamp_min(0)
    thresholds = torch.quantile(powers.flatten(0, 1), 0.75, dim=0)
    net = model_for(name, True)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.00016 if name == "generador" else 0.0004
    )
    rng = np.random.default_rng(12020)
    buckets = np.array_split(rng.permutation(len(a)), 6)
    history = []
    best = np.inf
    best_ep = 0
    for ep in range(15):
        if ep:
            net.train()
            batches = []
            for j, group in enumerate(buckets):
                k = KS[(j + ep - 1) % 6]
                ids = rng.permutation(group)
                batches.extend(((k, ids[i : i + 32]) for i in range(0, len(ids), 32)))
            for step, index in enumerate(rng.permutation(len(batches))):
                k, ids = batches[index]
                value = batch_loss(
                    name, net, a[ids], k, thresholds, 800000 + ep * 1000 + step
                )
                opt.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 2, error_if_nonfinite=True
                )
                opt.step()
        net.eval()
        with torch.inference_mode():
            scores = []
            for k in KS:
                vals = [
                    (len(x), float(batch_loss(name, net, x, k, thresholds, 77111 + i)))
                    for i, x in enumerate(b.split(32))
                ]
                scores.append(sum((n * v for n, v in vals)) / len(b))
        score = float(np.mean(scores))
        history.append({"epoca": ep, "criterio_B": score, "por_K": scores})
        if score < best:
            best = score
            best_ep = ep
            path = DIR / "pesos" / f"{name}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(
                {
                    "state": net.state_dict(),
                    "epoch": ep,
                    "criterio": score,
                    "umbrales": thresholds,
                },
                tmp,
            )
            tmp.replace(path)
        write(DIR / "results" / f"ajuste_{name}.json", history)
        print(name, ep, "best", best_ep, "criterio", score, flush=True)
        if ep - best_ep >= 4:
            break
    write(
        DIR / "results" / f"fin_{name}.json",
        dict(epoca=best_ep, criterio=best, epocas=ep),
    )
