"""Figure 14. Superlet maps and voltage traces of three eyes-closed O2 episodes."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np

from . import N
from .eeg_metrics import FREQ, mapas
from .lemon import FS

SAMPLES = np.arange(0, N, 5)
DENSE = SAMPLES / FS
VALID = (
    np.minimum(DENSE, (N - 1) / FS - DENSE)[None, :]
    >= (27 / (2 * np.pi * FREQ))[:, None]
)


def display_map(series):
    amp = mapas(series, centres=SAMPLES)[0]
    np.testing.assert_allclose(amp[:, :, 5::10], mapas(series)[0], atol=1e-6)
    return np.where(VALID, 20 * np.log10(amp.clip(1e-9)), np.nan)


STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "pdf.fonttype": 42,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#a1b2bf",
    "xtick.color": "#40576c",
    "ytick.color": "#40576c",
    "axes.labelcolor": "#21334a",
    "text.color": "#112c45",
    "xtick.major.size": 2,
    "ytick.major.size": 1,
}
INK = "#142B42"
BLUE = "#1965a5"
RED = "#c73431"
TAGS = ["Original", "Conformer", "Transformer generator"]
COLORS = [INK, BLUE, RED]
CM = mpl.colormaps["magma"].with_extremes(bad="#e2e8ec")


def ranges(arr, z, L, R):
    vals = arr[
        :, ((np.arange(N) * (1000 / FS)) >= L) & ((np.arange(N) * (1000 / FS)) <= R)
    ]
    pad = np.ptp(vals) * 0.10
    high = z[:, FREQ >= 40, :][:, :, (DENSE * 1000 >= L) & (DENSE * 1000 <= R)]
    vmax = np.ceil(np.nanmax(high) / 2) * 2
    return (vals.min() - pad, vals.max() + pad), vmax


def scale(z, a, b, tf):
    tt = DENSE * 1000
    m = (tt >= a) & (tt <= b)
    rr = FREQ >= tf * 0.92
    return tt[m], FREQ[rr], z[rr, :][:, m]


def mapax(ax, z, L, R, lo, lim, ny, ev0, ev1, t, show=False):
    tt, ff, img = scale(z, L, R, lo)
    # Use logarithmic frequency edges and a 2 ms display grid.
    s = np.sqrt(ff[1] / ff[0])
    im = ax.pcolormesh(
        np.r_[tt - 1, tt[-1] + 1],
        np.r_[ff / s, ff[-1] * s],
        img,
        cmap=CM,
        norm=lim,
        shading="flat",
        rasterized=True,
    )
    ax.set(yscale="log", xlim=(L, R), ylim=(lo, 1100))
    ticks = [f for f in [40, 80, 160, 320, 640, 1000] if f >= lo]
    ax.set_yticks(ticks, labels=[str(f) for f in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axhline(ny, color="#68f7dd", lw=0.96, ls=(0, (4, 3)))
    for time in (ev0, ev1):
        ax.axvline(time, color="white", lw=0.75, alpha=0.95, ls="--")
    ax.axvline(t, color="#fff", alpha=0.8, ls=":", lw=0.9)
    if show:
        ax.set_ylabel("Hz")
    return im


def ticks(a, L, R, n=5):
    a.xaxis.set_major_locator(MaxNLocator(nbins=n, steps=[1, 2, 2.5, 4, 5, 10]))
    a.set_xlim(L, R)
    a.tick_params(labelsize=8)


def trace(ax, arr, m, L, R, lt, anchor):
    time = np.arange(N) * (1000 / FS)
    cut = (time >= L) & (time <= R)
    if anchor is not None:
        a, b, t = anchor
        ax.axvspan(a, b, color="#ffefc8")
        ax.axvline(t, color="#906500", lw=0.8, ls=":")
    ax.set_ylim(lt)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.grid(axis="y", color="#c8d4dd", alpha=0.55, lw=0.55)
    if m:
        ax.plot(time[cut], arr[0, cut], color="#9da9b7", lw=0.8, alpha=0.8)
    ax.plot(time[cut], arr[m, cut], color=COLORS[m], lw=0.95)
    ticks(ax, L, R, 4)


@mpl.rc_context(STYLE)
def panel(rows, examples_data, results, target):
    fig = plt.figure(figsize=(9.2, 8.25))
    entries = []
    for s in rows:
        arr, z = examples_data[s.K]
        L = s.start - 40
        R = s.end + 40
        yl, norm = ranges(arr, z, L, R)
        entries.append((arr, z, L, R, yl, norm))
    hi = max(row[-1] for row in entries)
    norm = Normalize(hi - 48, hi)
    for r, (s, row) in enumerate(zip(rows, entries)):
        arr, z, L, R, yl, _ = row
        t = s.peak
        top = 0.924 - r * 0.283
        for m, left in enumerate([0.068, 0.385, 0.702]):
            if r == 0:
                fig.text(
                    left + 0.13,
                    0.975,
                    TAGS[m],
                    ha="center",
                    fontsize=12.1,
                    weight="bold",
                    color=COLORS[m],
                )
            ax = fig.add_axes([left, top - 0.087, 0.26, 0.082])
            trace(ax, arr, m, L, R, yl, (s.start, s.end, t))
            ax.tick_params(labelbottom=False)
            if m == 0:
                ax.set_ylabel("µV", fontsize=8)
            ax = fig.add_axes([left, top - 0.202, 0.26, 0.111])
            im = mapax(ax, z[m], L, R, 80, norm, s.K / 4, s.start, s.end, t, False)
            fp = results[s.K, 1][2]
            ax.scatter(
                [t],
                [fp],
                marker="o",
                s=46,
                facecolors="none",
                edgecolors="#102134",
                lw=1.8,
                zorder=5,
            )
            ax.scatter(
                [t],
                [fp],
                marker="o",
                s=46,
                facecolors="none",
                edgecolors="white",
                lw=0.92,
                zorder=6,
            )
            if m == 0:
                ax.set_ylabel("Hz", fontsize=8)
            ticks(ax, L, R, 4)

            if m == 0:
                title = f"{'ABC'[r]}     K = {s.K}    ·    Record {s.row}"
            else:
                timed, joint, _ = results[s.K, m]
                title = (
                    "Timing and peak match"
                    if joint
                    else "Timing match only"
                    if timed
                    else "No timing match"
                )
            fig.text(
                left,
                top + 0.006,
                title,
                color=COLORS[m],
                ha="left",
                fontsize=9.25,
                weight="bold",
            )
            if r == 2:
                ax.set_xlabel("Time (ms)", fontsize=9, labelpad=1.2)
    cb = fig.colorbar(
        im,
        cax=fig.add_axes([0.07, 0.057, 0.27, 0.012]),
        orientation="horizontal",
        ticks=np.linspace(norm.vmin, norm.vmax, 5),
    )
    cb.ax.tick_params(labelsize=8)
    fig.text(0.07, 0.016, "Superlet amplitude (dB re 1 µV)", fontsize=8.4)
    fig.text(
        0.388,
        0.060,
        "Gold band and white boundaries mark the reference episode.",
        fontsize=8.6,
    )
    fig.text(
        0.388,
        0.038,
        "Circles mark the reference peak. Cyan lines mark input Nyquist.",
        fontsize=8.6,
    )
    fig.text(
        0.388,
        0.016,
        "The grey trace repeats the original behind each reconstruction.",
        fontsize=8.6,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300)
    plt.close(fig)
