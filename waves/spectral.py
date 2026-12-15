"""Predict complex Fourier gains and conditional innovations."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import KS
from .blocks import ConformerBlock, physical_position
from .superlet import SuperletMemory

N = 5000
L = 800
H = 200
NF = L // 2 + 1
CLOCKS = N // H + 1
WIN = torch.hann_window(L, periodic=True).sqrt()
DEN = F.fold(
    WIN.square().expand(CLOCKS, -1).T[None],
    output_size=(1, N + L),
    kernel_size=(1, L),
    stride=(1, H),
).flatten()[L // 2 : L // 2 + N]


def frames(x, stride=1):
    m = L // stride
    win = WIN[::stride]
    return torch.fft.fft(
        F.pad(x, (m // 2, m // 2)).unfold(-1, m, H // stride) * win,
        dim=-1,
        norm="forward",
    )


def overlap(c):
    b = c.shape[:-2]
    x = torch.fft.ifft(c, norm="forward").real * WIN
    padded = F.fold(
        x.reshape(-1, CLOCKS, L).transpose(1, 2),
        output_size=(1, N + L),
        kernel_size=(1, L),
        stride=(1, H),
    )
    return padded.reshape(*b, N + L)[..., L // 2 : L // 2 + N] / DEN


def sym(pos):
    return torch.cat((pos, pos[..., 1:-1].flip(-1)), -1)


def conjugate_sym(pos):
    keep = torch.ones(NF)
    keep[[0, -1]] = 0
    pos = torch.complex(pos.real, pos.imag * keep)
    return torch.cat((pos, pos[..., 1:-1].conj().flip(-1)), -1)


def pool(x, n=40):
    return F.adaptive_avg_pool1d(x.reshape(-1, 1, x.shape[-1]), n).reshape(
        *x.shape[:-1], n
    )


def normalizar(obs):
    mu = obs.mean(-1, keepdim=True)
    sd = obs.std(-1, unbiased=False, keepdim=True).clamp_min(0.05)
    return ((obs - mu) / sd, mu, sd)


def prior_train(w, ids):
    p = torch.zeros(NF, dtype=torch.float64)
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            x = torch.tensor(np.array(w[ids[i : i + 64]]))
            x, _, _ = normalizar(x)
            p += frames(x)[..., :NF].abs().square().sum((0, 1)).double()
    return (p / (len(ids) * CLOCKS)).clamp_min(1e-10).float().log()


class Traductor(nn.Module):
    def __init__(self, lp):
        super().__init__()
        self.banco = SuperletMemory(width=96)
        self.bloques = nn.ModuleList([ConformerBlock(96) for _ in range(4)])
        self.atencion = nn.MultiheadAttention(96, 4, batch_first=True)
        self.norm = nn.LayerNorm(96)
        self.posicion = nn.Linear(13, 96, bias=False)
        self.entrada = nn.Linear(124, 96)
        self.salida = nn.Linear(96, 5 * NF)
        nn.init.normal_(self.salida.weight, std=0.008)
        nn.init.zeros_(self.salida.bias)
        self.estilo = nn.Linear(8, 12)
        self.base_estilo = nn.Parameter(torch.randn(12, NF) * 0.03)
        self.local = nn.Sequential(
            nn.Conv2d(6, 12, 3, padding=1), nn.SiLU(), nn.Conv2d(12, 5, 3, padding=1)
        )
        nn.init.zeros_(self.local[-1].bias)
        nn.init.normal_(self.local[-1].weight, std=0.01)
        self.register_buffer("log_prior", lp)

    def codificar(self, y, intercambio=False):
        k = y.shape[-1]
        s = N // k
        m = L // s
        Y = frames(y, s)
        amplitude = Y.abs()
        low = torch.cat(
            [
                pool(torch.asinh(30 * amplitude)),
                pool(torch.asinh(15 * Y.real)),
                pool(torch.asinh(15 * Y.imag)),
            ],
            -1,
        )
        info = (
            torch.tensor([k / N, np.log(k / N), np.log(k) / np.log(N), 1.0])
            .float()
            .expand(len(y), CLOCKS, 4)
        )
        h = (
            self.entrada(torch.cat([low, info], -1))
            + self.posicion(physical_position(torch.arange(CLOCKS) * H / N))[None]
        )
        mem, ignore = self.banco(y, k)
        if intercambio:
            mem = mem.roll(1, 0)
            ignore = ignore.roll(1, 0)
        h = (
            h
            + self.atencion(
                self.norm(h), mem, mem, key_padding_mask=ignore, need_weights=False
            )[0]
        )
        for block in self.bloques:
            h = block(h)
        params = self.salida(h).reshape(len(y), CLOCKS, 5, NF).transpose(1, 2)
        idx = torch.arange(NF) % m
        r = amplitude[:, :, idx]
        local = torch.stack(
            [
                torch.asinh(50 * r),
                torch.asinh(400 * r),
                torch.asinh(50 * r.mean(1, keepdim=True)).expand_as(r),
                torch.cos(2 * torch.pi * idx / m).expand_as(r),
                torch.arange(NF).div(NF).expand_as(r),
                self.log_prior.expand_as(r) / 10,
            ],
            1,
        )
        return (Y, params + self.local(local))

    def sintetizar(self, Y, params, k, draws, rng):
        b = len(Y)
        s = N // k
        m = L // s
        style = self.estilo(torch.randn(b, draws, 8, generator=rng)) @ self.base_estilo
        style = style.tanh()[:, :, None, :]
        a, beta, quadr, amp, gate = params.unbind(1)
        logp = (
            self.log_prior
            + 8 * torch.tanh(a / 5)[:, None]
            + style * torch.sigmoid(gate[:, None]) * 2
        )
        power = sym(logp.exp()).reshape(len(Y), draws, CLOCKS, s, m)
        weights = power / power.sum(-2, keepdim=True).clamp_min(1e-18)
        gain = conjugate_sym(
            torch.complex(0.35 * beta.tanh(), 0.35 * quadr.tanh())
        ).reshape(len(Y), 1, CLOCKS, s, m)
        gain = gain * weights.sqrt()
        white = torch.randn(len(Y), draws, N, generator=rng)
        Xi = frames(white) / (WIN.square().sum().sqrt() / L)
        scale = sym(torch.exp(2 * torch.tanh(amp / 2)))[:, None].reshape(
            len(Y), 1, CLOCKS, s, m
        )
        u = power.sqrt() * scale * Xi.reshape_as(power) + gain * Y[:, None, :, None, :]
        C = weights * Y[:, None, :, None, :] + u - weights * u.sum(-2, keepdim=True)
        return (overlap(C.flatten(-2)), logp)

    @torch.no_grad()
    def generar(
        self,
        observaciones,
        draws=8,
        seed=0,
        *,
        T=1.0,
        N_objetivo=5000,
        intercambio=False,
    ):
        obs = np.asarray(observaciones)
        if obs.ndim == 1:
            obs = obs[None]
        if (
            obs.ndim != 2
            or obs.shape[1] not in KS
            or T != 1
            or (N_objetivo != N)
            or (draws < 1)
            or (not np.isfinite(obs).all())
        ):
            raise ValueError(
                "Use one second, N=5000 and finite observations on a supported grid."
            )
        self.eval()
        raw = torch.from_numpy(obs.astype(np.float32))
        y, mu, sd = normalizar(raw)
        Y, params = self.codificar(y, intercambio)
        rng = torch.Generator().manual_seed(seed)
        result, _ = self.sintetizar(Y, params, y.shape[-1], draws, rng)
        z = (result * sd[:, None] + mu[:, None]).numpy()
        if not np.allclose(
            z[:, :, :: N // y.shape[-1]],
            obs[:, None],
            rtol=2e-05,
            atol=1e-05 * np.maximum(1, sd.numpy()[:, None]),
        ):
            raise ArithmeticError("Las ventanas rompieron la identidad de plegamiento")
        z = z.astype(np.float64 if obs.dtype == np.float64 else np.float32)
        z[:, :, :: N // y.shape[-1]] = obs[:, None]
        return z


from .features import FTRAIN, morlet


class TraductorEpisodios(Traductor):
    def __init__(self, log_prior):
        super().__init__(log_prior)
        self.activacion = nn.Sequential(
            nn.Conv2d(7, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 2, 3, padding=1)
        )
        nn.init.zeros_(self.activacion[-1].weight)
        nn.init.zeros_(self.activacion[-1].bias)

    def sintetizar(self, Y, params, k, draws, rng):
        b = len(Y)
        s = N // k
        m = L // s
        idx = torch.arange(NF) % m
        a, beta, quadr, amp, gate = params.unbind(1)
        huella = torch.log(Y.abs()[:, :, idx].clamp_min(1e-08))
        banda = (torch.arange(NF) * N / L / (k / 2)).clamp(max=8)
        entradas = torch.stack(
            [
                a / 5,
                beta / 5,
                quadr / 5,
                amp / 5,
                gate / 5,
                huella / 6,
                banda.expand_as(a),
            ],
            1,
        )
        base, escala = self.activacion(entradas).unbind(1)
        code = self.estilo(torch.randn(b, draws, 8, generator=rng)) @ self.base_estilo
        estilo = code.tanh()[:, :, None, :]
        nivel = base[:, None] + escala[:, None].tanh() * estilo
        logp = (
            self.log_prior
            + 8 * torch.tanh(a / 5)[:, None]
            + estilo * torch.sigmoid(gate[:, None]) * 2
            + 18 * (nivel / 6).tanh()
        )
        p = sym(logp.exp()).reshape(b, draws, CLOCKS, s, m)
        w = p / p.sum(-2, keepdim=True).clamp_min(1e-30)
        gain = (
            conjugate_sym(
                torch.complex(0.35 * beta.tanh(), 0.35 * quadr.tanh())
            ).reshape(b, 1, CLOCKS, s, m)
            * w.sqrt()
        )
        ruido = torch.randn(b, draws, N, generator=rng)
        Xi = frames(ruido) / (WIN.square().sum().sqrt() / L)
        scale = sym(torch.exp(2 * torch.tanh(amp / 2)))[:, None].reshape(
            b, 1, CLOCKS, s, m
        )
        u = p.sqrt() * scale * Xi.reshape_as(p) + gain * Y[:, None, :, None, :]
        C = w * Y[:, None, :, None, :] + u - w * u.sum(-2, keepdim=True)
        return (overlap(C.flatten(-2)), logp)


def descriptores_tenues(x, k):
    z = morlet(x, FTRAIN)
    f = np.array(FTRAIN)
    t = np.arange(50) / 50
    mask = np.minimum(t, 1 - t)[None, :] >= 2 * 9 / (2 * np.pi * f[:, None])
    regiones = [mask & (f[:, None] > k / 2), mask & (f[:, None] <= k / 2)]
    return [
        torch.log1p(z.flatten(-2)[..., torch.from_numpy(r.ravel())].abs() / 0.0001)
        for r in regiones
    ]
