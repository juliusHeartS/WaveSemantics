"""Encode EEG observations and sample coupled complex coefficients."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import KS, N
from .lemon import FS, manifest, write
from .lemon import OPEN as OUT
from .lemon import open_waves as waves

L, H = (400, 200)
FRAMES = 1 + (N - L) // H
CENTERS = (6, 10, 18, 32, 50, 80, 150, 300, 600)
torch.set_num_threads(4)


def setup():
    torch.manual_seed(251125)
    torch.use_deterministic_algorithms(True)


def window():
    w = torch.hann_window(L, periodic=True).sqrt().repeat(FRAMES, 1)
    w[0, :H] = 1
    w[-1, H:] = 1
    return w


W = window()


def normalization(y):
    return (
        y.mean(-1, keepdim=True),
        y.std(-1, keepdim=True, unbiased=False).clamp_min(0.1),
    )


def superlets(y, d):
    m = y.shape[-1]
    pad = m // 2
    yp = F.pad(y[:, None], (pad, pad), mode="reflect")[:, 0]
    spec = torch.fft.fft(yp)
    hz = torch.fft.fftfreq(yp.shape[-1], d=d / FS)
    features = []
    for f in CENTERS:
        if f * 1.3 >= FS / (2 * d):
            features.append(torch.zeros(len(y), FRAMES))
            continue
        logsum = 0
        for cycles in (3, 6, 9):
            kernel = 2 * torch.exp(-0.5 * ((hz - f) / (f / cycles)) ** 2) * (hz > 0)
            a = torch.fft.ifft(spec * kernel).abs()[:, pad : pad + m]
            logsum = logsum + torch.log(a.clamp_min(1e-06))
        features.append((logsum / 3).unfold(-1, L // d, H // d).mean(-1))
    return torch.stack(features, -1)


def inputs(y, d):
    mu, sd = normalization(y)
    v = (y - mu) / sd
    frames = v.unfold(-1, L // d, H // d) * W[:, ::d]
    fy = torch.fft.fft(frames, norm="ortho") * np.sqrt(d)
    i = torch.arange(32)
    valid = i <= L // (2 * d)
    c = fy[..., i.clamp_max(fy.shape[-1] - 1)] * valid
    attr = torch.cat(
        [
            torch.asinh(c.real),
            torch.asinh(c.imag),
            valid.expand_as(c.real),
            superlets(v, d),
            sd.log()[:, None].expand(-1, FRAMES, -1),
            torch.full((len(y), FRAMES, 1), np.log(d)),
        ],
        -1,
    )
    return (attr, fy, mu, sd)


class Context(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.n = nn.LayerNorm(width)
        self.att = nn.MultiheadAttention(width, 4, batch_first=True)
        self.conv = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2, groups=width),
            nn.SiLU(),
            nn.Conv1d(width, width, 1),
        )
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, x):
        h = self.n(x)
        x = x + self.att(h, h, h, need_weights=False)[0]
        x = x + self.conv(self.n(x).transpose(1, 2)).transpose(1, 2)
        return x + self.ff(x)


class Translator(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(96 + len(CENTERS) + 2, 48)
        self.pos = nn.Parameter(torch.randn(FRAMES, 48) * 0.02)
        self.layers = nn.Sequential(Context(48), Context(48))
        self.head = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, L // 2 + 1))
        self.register_buffer("initial", torch.zeros(L // 2 + 1))

    def forward(self, attr):
        delta = self.head(self.layers(self.embed(attr) + self.pos))
        one = (self.initial + delta).clamp(-18, 12).exp()
        return torch.cat([one, one[..., 1:-1].flip(-1)], -1)


def target(x, d):
    mu, sd = normalization(x[:, ::d])
    fr = ((x - mu) / sd).unfold(-1, L, H) * W
    return torch.fft.fft(fr, norm="ortho")


def loss(p, X, fy, d):
    prior = (p.log() + X.abs().square() / p).mean()
    fold = p.unflatten(-1, (d, L // d)).sum(-2)
    marginal = (fold.log() + fy.abs().square() / fold).mean()
    return prior - 0.92 * marginal / d


def fit():
    setup()
    rng = np.random.default_rng(251125)
    tab = manifest()
    a = torch.from_numpy(waves(tab[tab.rol == "A"]))
    b = torch.from_numpy(waves(tab[tab.rol == "B"]))
    model = Translator()
    p = target(a[:384], 5).abs().square().mean((0, 1))[: L // 2 + 1]
    model.initial.copy_(p.clamp_min(1e-07).log())

    def prepare(x):
        return {
            d: tuple(
                (
                    torch.cat(z)
                    for z in zip(*(inputs(y[:, ::d], d)[:2] for y in x.split(64)))
                )
            )
            for d in (N // k for k in KS)
        }

    ia, ib = (prepare(a), prepare(b))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    hist = []
    best = float("inf")
    for epoch in range(1, 19):
        order = rng.permutation(len(a))
        schedule = np.resize(np.array([N // k for k in KS]), int(np.ceil(len(a) / 32)))
        rng.shuffle(schedule)
        model.train()
        for step, d in enumerate(schedule):
            ix = order[step * 32 : (step + 1) * 32]
            features, fy = ia[d]
            p = model(features[ix])
            obj = loss(p, target(a[ix], d), fy[ix], d)
            opt.zero_grad()
            obj.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            scores = [
                float(loss(model(attr), target(x, d), f, d))
                for d, (attrs, fy) in ib.items()
                for attr, x, f in zip(attrs.split(32), b.split(32), fy.split(32))
            ]
        score = float(np.mean(scores))
        hist.append(dict(epoca=epoch, criterio_B=score))
        if score < best:
            best = score
            torch.save(
                {"state": model.state_dict(), "epoch": epoch}, OUT / "traductor.pt"
            )
        write(OUT / "entrenamiento.json", hist)
        print("Progress", epoch, "validation", round(score, 4), flush=True)
    return model


def load():
    m = Translator()
    state = torch.load(OUT / "traductor.pt", map_location="cpu")
    m.load_state_dict(state["state"])
    return m.eval()


def synthesis(model, y, d, prepared, draws=8, seed=4, swap=False, determinista=False):
    attr, fy, mu, sd = prepared
    if swap:
        attr = attr.roll(1, 0)
    p = model(attr)
    fold = p.unflatten(-1, (d, L // d))
    gain = fold / fold.sum(-2, keepdim=True)
    den = torch.zeros(N)
    output = []
    for j in range(FRAMES):
        den[j * H : j * H + L] += W[j].square()
    g = torch.Generator().manual_seed(seed)
    for _ in range(draws):
        white = (
            torch.zeros(len(y), N)
            if determinista
            else torch.randn((len(y), N), generator=g)
        )
        z = (
            torch.fft.fft(white.unfold(-1, L, H) * W, norm="ortho")
            / W.square().mean(-1).sqrt()[:, None]
        )
        u = (p.sqrt() * z).unflatten(-1, (d, L // d))
        c = u + gain * (fy - u.sum(-2)).unsqueeze(-2)
        patches = torch.fft.ifft(c.flatten(-2), norm="ortho").real * W
        wave = torch.zeros(len(y), N)
        for j in range(FRAMES):
            wave[:, j * H : j * H + L] += patches[:, j]
        wave = wave / den * sd + mu
        torch.testing.assert_close(wave[:, ::d], y, atol=0.002, rtol=3e-05)
        wave[:, ::d] = y
        output.append(wave)
    return torch.stack(output, 1)


@torch.inference_mode()
def generate(model, y, d, draws=8, seed=4, swap=False, determinista=False):
    return synthesis(model, y, d, inputs(y, d), draws, seed, swap, determinista).numpy()
