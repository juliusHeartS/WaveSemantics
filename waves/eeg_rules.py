"""Fine-tune against temporal relations in open-eye EEG."""

import numpy as np
import torch

from . import KS, N
from .eeg_model import inputs, load, loss, setup, synthesis, target
from .lemon import FS, manifest, write
from .lemon import OPEN as OUT
from .lemon import open_waves as waves

BAND_PAIRS = [(8, 13), (45, 55), (100, 200), (625, 1000)]
TRANS = [(i, i) for i in range(4)] + [(0, 2), (2, 0), (2, 3), (3, 2)]


def thresholds():
    return torch.tensor(
        [23.241262, 1.7174894, 5.772354, 1.5505668], dtype=torch.float32
    )


def margins(x, th):
    v = x.unflatten(-1, (4, 1250))
    w = torch.hann_window(1250)
    spec = torch.fft.rfft((v - v.mean(-1, keepdim=True)) * w)
    power = 2 * spec.abs().square() / (w.square().sum() * 1250)
    hz = torch.fft.rfftfreq(1250, 1 / FS)
    bands = torch.stack(
        [power[..., (hz >= lo) & (hz < hi)].sum(-1) for lo, hi in BAND_PAIRS], -1
    )
    return torch.log((bands + 1e-05) / (th + 1e-05))


def robustness(m):
    return torch.stack(
        [torch.minimum(m[..., :-1, i], m[..., 1:, j]) for i, j in TRANS], -1
    )


def es(a, x):
    a = a.flatten(2)
    x = x.flatten(1)
    dist = lambda z: z.square().mean(-1).clamp_min(1e-10).sqrt()
    return dist(a - x[:, None]).mean(1) - 0.5 * torch.stack(
        [dist(a[:, i] - a[:, j]) for i in range(a.shape[1]) for j in range(i)], 1
    ).mean(1)


def rule_score(out, x, th):
    return es(robustness(margins(out, th)), robustness(margins(x, th)))


def fit():
    setup()
    rng = np.random.default_rng(3105)
    tab = manifest()
    a = torch.from_numpy(waves(tab[tab.rol == "A"]))
    b = torch.from_numpy(waves(tab[tab.rol == "B"]))
    th = thresholds()
    m = load()
    opt = torch.optim.AdamW(m.parameters(), lr=0.00012)
    best = float("inf")
    history = []

    def validate():
        vals = []
        with torch.no_grad():
            for k in KS:
                d = N // k
                for j, x in enumerate(b.split(32)):
                    y = x[:, ::d]
                    out = synthesis(m, y, d, inputs(y, d), 3, 9000 + j)
                    vals.append(rule_score(out, x, th).mean().item())
        return float(np.mean(vals))

    best = validate()
    torch.save({"state": m.state_dict(), "epoch": 0}, OUT / "traductor_reglas.pt")
    history.append(dict(epoca=0, robustez_B=best))
    for ep in range(1, 7):
        order = rng.permutation(len(a))
        schedule = np.resize(np.array([N // k for k in KS]), len(order) // 32)
        rng.shuffle(schedule)
        for j, d in enumerate(schedule):
            x = a[order[32 * j : 32 * (j + 1)]]
            y = x[:, ::d]
            prep = inputs(y, d)
            generated = synthesis(m, y, d, prep, 3, 101 * ep + j)
            spectrum = loss(m(prep[0]), target(x, d), prep[1], d)
            obj = rule_score(generated, x, th).mean() + 0.4 * spectrum
            opt.zero_grad()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
            opt.step()
        score = validate()
        history.append(dict(epoca=ep, robustez_B=score))
        if score < best:
            best = score
            torch.save(
                {"state": m.state_dict(), "epoch": ep}, OUT / "traductor_reglas.pt"
            )
        write(OUT / "entrenamiento_reglas.json", history)
        print("Progress", ep, score, flush=True)
