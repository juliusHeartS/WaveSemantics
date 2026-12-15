"""Compute multi-order wavelet responses and their feature memory."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def stable_abs(z):
    return torch.sqrt(z.real.square() + z.imag.square() + 1e-20)


class ComplexSuperletBank(nn.Module):
    def __init__(
        self, frequencies=48, min_hz=2.0, max_hz=2250.0, duration=1.0, adaptive=True
    ):
        super().__init__()
        self.F = frequencies
        self.min_hz = min_hz
        self.max_hz = max_hz
        self.duration = duration
        self.grid = nn.Parameter(torch.zeros(frequencies - 1), requires_grad=adaptive)
        self.cycles = nn.Parameter(
            torch.full((frequencies,), math.log(0.25 / 1.0)), requires_grad=adaptive
        )
        self.register_buffer("multipliers", torch.tensor([1.0, 2.0, 4.0, 6.0]))

    def physical_parameters(self):
        delta = F.softplus(self.grid.cpu()) + 1e-06
        fraction = torch.cat([torch.zeros(1), delta.cumsum(0) / delta.sum()])
        freq = torch.exp(
            math.log(self.min_hz)
            + (math.log(self.max_hz) - math.log(self.min_hz)) * fraction
        )
        freq = torch.cat(
            [torch.tensor([self.min_hz]), freq[1:-1], torch.tensor([self.max_hz])]
        )
        base = 1.25 + 1.25 * torch.sigmoid(self.cycles.cpu())
        return (freq, base)

    def forward(self, raw, fs, short_only=False):
        raw = raw.float().cpu()
        B, L = raw.shape
        if abs(L / fs - self.duration) > 1e-09:
            raise ValueError("Incompatible duration and sampling rate")
        freq, base = self.physical_parameters()
        sampling_floor = 2.65 * freq / (fs - 2 * freq).clamp_min(0.1 * fs)
        effective_base = torch.maximum(
            base, torch.maximum(torch.full_like(base, 1.5), sampling_floor)
        )
        cycles = effective_base[None] * self.multipliers.cpu()[:, None]
        nfft = 1 << int(math.ceil(math.log2(2.5 * L)))
        tau = torch.fft.fftfreq(nfft, d=1 / nfft) / fs
        t = torch.arange(L) / fs
        spectrum = torch.fft.fft(raw, n=nfft, dim=-1)
        frames = min(L, 500)
        coefs = []
        supports = []
        for order in range(1 if short_only else 4):
            pieces = []
            masks = []
            for start in range(0, self.F, 8):
                f = freq[start : start + 8]
                c = cycles[order, start : start + 8]
                sigma = c / (5 * f)
                admissible = (f <= 0.45 * fs) & (6 * sigma <= (L - 1) / fs)
                angle = 2 * math.pi * f[:, None] * tau[None]
                envelope = torch.exp(-0.5 * (tau[None] / sigma[:, None]) ** 2) * (
                    tau[None].abs() <= 3 * sigma[:, None]
                )
                carrier_kernel = torch.complex(angle.cos(), angle.sin())
                discrete_mean = (carrier_kernel * envelope).sum(
                    -1, keepdim=True
                ) / envelope.sum(-1, keepdim=True).clamp_min(1e-12)
                wave = (carrier_kernel - discrete_mean) * envelope
                wave = (
                    2
                    * wave
                    / (stable_abs(wave).sum(-1, keepdim=True) + 1e-12)
                    * admissible[:, None]
                )
                kernel = torch.fft.fft(wave, dim=-1)
                z = torch.fft.ifft(spectrum[:, None] * kernel[None], dim=-1)[..., :L]
                valid = (
                    (t[None] >= 3 * sigma[:, None])
                    & (t[None] <= (L - 1) / fs - 3 * sigma[:, None])
                    & admissible[:, None]
                )
                carrier = torch.exp(-2j * math.pi * f[:, None] * t[None])
                z = z * carrier[None] * valid[None]
                mass = F.adaptive_avg_pool1d(valid.float(), frames)
                re = F.adaptive_avg_pool1d(z.real, frames) / mass[None].clamp_min(1e-06)
                im = F.adaptive_avg_pool1d(z.imag, frames) / mass[None].clamp_min(1e-06)
                pieces.append(torch.complex(re, im))
                masks.append(mass)
            coefs.append(torch.cat(pieces, 1))
            supports.append(torch.cat(masks, 0))
        if short_only:
            coefs = coefs * 4
            supports = supports * 4
        z = torch.stack(coefs, 1)
        mask = torch.stack(supports, 0)
        return (z, mask, freq, effective_base)


class SuperletMemory(nn.Module):
    def __init__(self, width=96, short_only=False):
        super().__init__()
        self.bank = ComplexSuperletBank()
        self.short_only = short_only
        self.order_logits = nn.Parameter(torch.zeros(4, 48))
        self.content_gate = nn.Linear(4, 4, bias=False)
        nn.init.zeros_(self.content_gate.weight)
        self.patch = nn.Linear(18 * 8 * 5, width)
        self.position = nn.Sequential(
            nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.local = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, raw, fs, return_diagnostics=False):
        device = self.order_logits.device
        c, m, freq, base = self.bank(raw, fs, short_only=self.short_only)
        amp = stable_abs(c)
        logs = torch.asinh(amp / 0.1)
        content = (logs * m[None]).sum(-1) / m.sum(-1)[None].clamp_min(1)
        bias = (
            self.content_gate(content.transpose(1, 2).to(device)).transpose(1, 2).cpu()
        )
        logits = self.order_logits.cpu()[None, :, :, None] + bias[..., None]
        weight = (
            torch.softmax(logits.masked_fill(m[None] <= 0, -10000.0), dim=1) * m[None]
        )
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-06)
        gm = torch.exp((weight * torch.log(amp + 1e-05)).sum(1)) * (m.sum(0) > 0)[None]
        phase = c / (amp + 0.05)
        congruency = stable_abs((weight * phase).sum(1))
        channels = torch.cat(
            [
                phase.real,
                phase.imag,
                logs * m[None],
                m[None].expand(len(c), -1, -1, -1),
                torch.asinh(gm[:, None] / 0.1),
                congruency[:, None],
            ],
            dim=1,
        ).to(device)
        freq = freq.to(device)
        base = base.to(device)
        m = m.to(device)
        B, C, Fb, T = channels.shape
        pad = -T % 5
        channels = F.pad(channels, (0, pad))
        support = F.pad(m.amax(0), (0, pad))
        T += pad
        patches = (
            channels.reshape(B, C, Fb // 8, 8, T // 5, 5)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(B, -1, C * 8 * 5)
        )
        h = self.patch(patches)
        centers = (torch.arange(T // 5, device=device) * 5 + 2.5) / (
            min(raw.shape[-1], 500) / self.bank.duration
        )
        fcenter = freq.reshape(-1, 8).log().mean(-1).exp()
        tt = centers[None].expand(len(fcenter), -1).reshape(-1)
        ff = fcenter[:, None].expand(-1, len(centers)).reshape(-1)
        terms = [
            tt,
            torch.log(ff) / math.log(self.bank.max_hz),
            torch.full_like(tt, math.log(fs) / math.log(5000)),
            torch.full_like(tt, fs / 5000),
        ]
        for k in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
            terms += [(2 * math.pi * k * tt).sin(), (2 * math.pi * k * tt).cos()]
        position = torch.stack(terms, -1)
        h = h + self.position(position)[None]
        h = self.norm(h + self.local(h))
        token_support = (
            support.reshape(Fb // 8, 8, T // 5, 5).amax(1).amax(-1).reshape(-1) > 0
        )
        if not token_support.any():
            raise ValueError("No hay soporte tiempo-frecuencia en estas observaciones")
        key_padding = (~token_support)[None].expand(B, -1)
        if return_diagnostics:
            return (
                h,
                key_padding,
                dict(
                    freq=freq,
                    base_cycles=base,
                    weights=weight,
                    gm=gm,
                    complex_demodulated=c,
                    support=m,
                ),
            )
        return (h, key_padding)
