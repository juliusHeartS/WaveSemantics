"""Plot aligned waveforms, observation positions and superlet maps."""

import numpy as np
import torch
from scipy import fft
from threadpoolctl import threadpool_limits

from . import KS, WORK, N
from .data import additional, load
from .inference import EEG, Synthetic, synthetic_bank


def superlets(waves, fs, frequencies):
    waves = np.atleast_2d(waves).astype(float)
    n = waves.shape[1]
    pad = round(1.12 * fs)
    samples = np.arange(0, n, max(1, round(fs / 1000)))
    time = samples / fs
    padded = np.pad(
        waves - waves.mean(-1, keepdims=True), ((0, 0), (pad, pad)), mode="reflect"
    )
    spec = fft.fft(padded)
    bins = fft.fftfreq(padded.shape[-1], 1 / fs)
    output = np.full((len(waves), len(frequencies), len(samples)), np.nan)
    for i, hz in enumerate(frequencies):
        if hz >= fs / 2:
            continue
        valid = np.minimum(time, (n - 1) / fs - time) >= 27 / (2 * np.pi * hz)
        if not valid.any():
            continue
        log_amp = np.zeros((len(waves), valid.sum()))
        for cycles in (3, 6, 9):
            kernel = 2 * (bins > 0) * np.exp(-0.5 * ((bins - hz) * cycles / hz) ** 2)
            coeff = fft.ifft(spec * kernel)[:, pad + samples[valid]]
            log_amp += np.log(np.maximum(abs(coeff), 1e-18))
        output[:, i, valid] = 20 / (3 * np.log(10)) * log_amp
    return (time, output)


def hann_peak(wave, fs, interval):
    start, stop = (round(t * fs) for t in interval)
    samples = wave[start:stop].astype(float)
    taper = np.hanning(len(samples))
    centered = samples - np.average(samples, weights=taper)
    peak = np.argmax(abs(fft.rfft(centered * taper))[1:]) + 1
    return float(peak * fs / len(samples))


def example(family="synthetic", k=625):
    """Keep the original batch size and row offsets used for all three examples."""
    if k not in KS:
        raise ValueError(k)
    if family == "eeg":
        from .lemon import table, waves

        records = table().query("rol in ['E','H']").iloc[64:80]
        x = waves(records)
        model = EEG()
        torch.set_num_threads(3)
        with threadpool_limits(1, user_api="blas"):
            out = model(x[:, :: N // k], 2120000 + 40 * k + 64)
        i, fs, ms, name = 14, 2500, 480, "Eyes-closed O2 · record 78"
    else:
        torch.set_num_threads(1)
        with threadpool_limits(1):
            if family == "validation":
                w, s, _ = load()
                ids = np.sort(s["validation"])
                j = int(np.flatnonzero(ids == 3324)[0])
                start = j // 16 * 16
                x = w[ids[start : start + 16]]
                out = Synthetic(k, synthetic_bank(True))(
                    x[:, :: N // k], 910004 + k + 101 * start, "local_global"
                )
                i, fs, ms, name = (
                    j - start,
                    5000,
                    760,
                    "Synthetic validation · wave 3324",
                )
            elif family == "synthetic":
                x = additional()[:16].copy()
                out = Synthetic(k)(x[:, :: N // k], 520400 + k)
                i, fs, ms, name = 12, 5000, 400, "Synthetic sample · wave 50012"
            else:
                raise ValueError(family)
    return dict(
        native=x[i],
        draws=out["draws"][i],
        candidate=int(out["candidate"][i]),
        selected=out["selected"][i],
        control=out["conformer"][i],
        k=k,
        fs=fs,
        start=ms,
        name=name,
    )


def plot(case, start=None):
    import matplotlib.pyplot as plt

    fs, k = case["fs"], case["k"]
    if start is None:
        start = case["start"]
    end = start + 40
    x = np.stack([case["native"], case["selected"], case["control"]])
    t = np.arange(N) * 1000 / fs
    show = (t >= start) & (t < end)
    if not show.any():
        raise ValueError("Empty time interval")
    d = N // k
    fig = plt.figure(figsize=(11, 8.5), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=(1, 1, 1.5))
    labels = ["Original", f"Generator · draw {case['candidate']} of 8", "Conformer"]
    colors = ["#1B2534", "#BD3128", "#1D659F"]
    for row in (0, 1):
        ax = fig.add_subplot(grid[row, :])
        for v, c, label, ls in zip(x, colors, labels, ["-", "-", "--"]):
            ax.plot(t, v, c=c, ls=ls, lw=1.15 if row else 0.7, label=label)
        if row:
            ax.scatter(
                t[::d], x[0, ::d], c="white", edgecolors=colors[0], s=16, zorder=5
            )
            ax.set(xlim=(start, end), xlabel="Time (ms)")
            lo, hi = x[:, show].min(), x[:, show].max()
            pad = max(0.1 * (hi - lo), 0.001)
            ax.set_ylim(lo - pad, hi + pad)
        else:
            ax.axvspan(start, end, color="#C59620", alpha=0.25)
            ax.set_xlim(0, N * 1000 / fs)
            ax.legend(
                ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False
            )
        ax.set_ylabel("Amplitude (µV)" if fs == 2500 else "Amplitude (a.u.)")
        ax.spines[["top", "right"]].set_visible(False)
    freqs = np.geomspace(8, 0.47 * fs, 96)
    seconds, power = superlets(x, fs, freqs)
    peak = np.nanmax(power)
    axes = []
    for i in range(3):
        ax = fig.add_subplot(grid[2, i])
        axes.append(ax)
        im = ax.pcolormesh(
            seconds * 1000,
            freqs,
            power[i] - peak,
            cmap="magma",
            vmin=-55,
            vmax=0,
            shading="auto",
            rasterized=True,
        )
        ax.axhline(k * fs / (2 * N), ls="--", c="#36DBD4", lw=1)
        for pos in (start, end):
            ax.axvline(pos, c="white", lw=0.65)
        ax.set(yscale="log", xlabel="Time (ms)", title=labels[i])
        if i == 0:
            ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(
        im, ax=axes, label="Superlet amplitude (dB re shared maximum)", shrink=0.83
    )
    fig.suptitle(f"{case['name']}  |  {k} → 5000", fontweight="bold", fontsize=14)
    return fig


if __name__ == "__main__":
    import argparse

    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["synthetic", "validation", "eeg"])
    p.add_argument("--k", type=int, nargs="+", choices=KS, default=[625])
    args = p.parse_args()
    folder = WORK / "figures"
    folder.mkdir(exist_ok=True, parents=True)
    for k in args.k:
        case = example(args.family, k)
        fig = plot(case)
        dest = folder / f"{args.family}_{k}.pdf"
        fig.savefig(dest, dpi=180)
        plt.close(fig)
        print(dest, "draw", case["candidate"], flush=True)
