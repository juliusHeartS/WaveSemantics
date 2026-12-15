"""Evaluate temporal predicates on multiresolution power traces."""

import math

import torch
from torch import nn
from torch.nn import functional as F

FREQUENCIES = [16.0, 32.0, 64.0, 128.0, 256.0, 384.0, 768.0, 1536.0]
SCALES = [(256, 64), (1024, 256)]


def future_extreme(x, a, b, kind="max"):
    length = x.shape[-1] - b
    stack = torch.stack([x[..., j : j + length] for j in range(a, b + 1)], -1)
    return stack.amax(-1) if kind == "max" else stack.amin(-1)


def until(p, q, a, b):
    length = min(p.shape[-1], q.shape[-1]) - b
    choices = []
    for j in range(a, b + 1):
        prefix = torch.stack([p[..., k : k + length] for k in range(j)], -1).amin(-1)
        choices.append(torch.minimum(q[..., j : j + length], prefix))
    return torch.stack(choices, -1).amax(-1)


class WaveLogic(nn.Module):
    def __init__(self):
        super().__init__()
        self.names = []
        for s, (window, stride) in enumerate(SCALES):
            n = torch.arange(window)
            angle = 2 * math.pi * torch.tensor(FREQUENCIES)[:, None] * n[None] / 5000
            w = torch.hann_window(window)
            basis = (
                torch.cat([angle.cos(), -angle.sin()], 0)
                * w[None]
                / w.square().sum().sqrt()
            )
            self.register_buffer(f"basis{s}", basis[:, None])
            self.register_buffer(f"lower{s}", torch.zeros(8))
            self.register_buffer(f"upper{s}", torch.ones(8))
            self.register_buffer(f"activation{s}", torch.ones(8))
            self.register_buffer(f"stable{s}", torch.ones(8))
            for rule in [
                "G_limite_energia",
                "F_activacion",
                "G_activacion_implica_F_persistencia",
                "F_estabilidad_U_activacion",
            ]:
                for quarter in range(4):
                    for f in FREQUENCIES:
                        self.names.append(
                            f"{rule}|ventana={window}/5000s|f={f}Hz|cuarto={quarter}"
                        )
            for f in FREQUENCIES:
                self.names.extend(
                    [
                        f"fase_real|ventana={window}/5000s|f={f}Hz",
                        f"fase_imag|ventana={window}/5000s|f={f}Hz",
                    ]
                )
        self.register_buffer("location", torch.zeros(len(self.names)))
        self.register_buffer("scale", torch.ones(len(self.names)))

    def traces(self, y):
        all = []
        for s, (window, stride) in enumerate(SCALES):
            v = F.conv1d(
                y[:, None],
                getattr(self, f"basis{s}"),
                stride=stride,
                padding=window // 2,
            )
            re, im = v.chunk(2, 1)
            power = re.square() + im.square()
            all.append((torch.log1p(power), re, im))
        return all

    def raw(self, y):
        out = []
        for s, (energy, re, im) in enumerate(self.traces(y)):
            upper = getattr(self, f"upper{s}")[None, :, None]
            active = energy - getattr(self, f"activation{s}")[None, :, None]
            stable = (
                getattr(self, f"stable{s}")[None, :, None]
                - torch.diff(energy, dim=-1).abs()
            )
            persist = torch.maximum(-active[..., :-3], future_extreme(active, 1, 3))
            u = until(stable, active[..., :-1], 1, 3)
            rule_traces = [upper - energy, active, persist, u]
            for r, trace in enumerate(rule_traces):
                chunks = torch.tensor_split(trace, 4, dim=-1)
                for chunk in chunks:
                    out.append(chunk.amax(-1) if r in (1, 3) else chunk.amin(-1))
            ar = re[..., 1:] * re[..., :-1] + im[..., 1:] * im[..., :-1]
            ai = im[..., 1:] * re[..., :-1] - re[..., 1:] * im[..., :-1]
            denom = (
                torch.sqrt(ar.square() + ai.square() + 1e-12).sum(-1).clamp_min(1e-06)
            )
            phase = torch.stack([ar.sum(-1) / denom, ai.sum(-1) / denom], -1).reshape(
                len(y), -1
            )
            out.append(phase)
        return torch.cat(out, -1)

    def forward(self, y):
        return (self.raw(y) - self.location) / self.scale

    @torch.no_grad()
    def fit(self, y, batch=64):
        energies = [[], []]
        diffs = [[], []]
        for i in range(0, len(y), batch):
            for s, (e, _, _) in enumerate(self.traces(y[i : i + batch])):
                energies[s].append(e.cpu())
                diffs[s].append(torch.diff(e, dim=-1).abs().cpu())
        for s in range(2):
            a = torch.cat(energies[s]).permute(1, 0, 2).reshape(8, -1)
            d = torch.cat(diffs[s]).permute(1, 0, 2).reshape(8, -1)
            for name, q in [("lower", 0.01), ("activation", 0.8), ("upper", 0.99)]:
                getattr(self, f"{name}{s}").copy_(
                    torch.quantile(a, q, dim=-1).to(y.device)
                )
            getattr(self, f"stable{s}").copy_(
                torch.quantile(d, 0.95, dim=-1).to(y.device)
            )
        raw = []
        for i in range(0, len(y), batch):
            raw.append(self.raw(y[i : i + batch]).cpu())
        raw = torch.cat(raw)
        self.location.copy_(raw.median(0).values.to(y.device))
        self.scale.copy_(
            (torch.quantile(raw, 0.75, dim=0) - torch.quantile(raw, 0.25, dim=0))
            .clamp_min(0.1)
            .to(y.device)
        )
        return raw.numpy()


def energy_score(samples, target):
    k = samples.shape[1]
    first = torch.sqrt((samples - target[:, None]).square().mean(-1) + 1e-08).mean(1)
    spread = []
    for i in range(k):
        for j in range(i + 1, k):
            spread.append(
                torch.sqrt((samples[:, i] - samples[:, j]).square().mean(-1) + 1e-08)
            )
    return first - 0.5 * torch.stack(spread, -1).mean(-1)
