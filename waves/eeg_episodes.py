"""Reproduce eyes-closed episode timing (Table 8) and the superlet panels (Figure 14)."""

from functools import lru_cache
from hashlib import sha256
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import KS, N, WORK
from .eeg_metrics import VALID, FREQ, mapas
from .inference import EEG
from .lemon import table, waves


class Example(NamedTuple):
    K: int
    row: int
    start: int
    end: int
    peak: int


# Zero-based evaluation index and three times in milliseconds.
EXAMPLES = (
    Example(625, 80, 140, 200, 150),
    Example(1000, 2, 540, 600, 550),
    Example(2500, 334, 1660, 1740, 1730),
)
COUNTS_SHA256 = "51d058e3639228ac7dde5b783068ab792849e063ae96f1dd3f148df609d5d46c"


def thresholds():
    """Recompute the six fixed reference percentiles on role A only."""
    x = waves(table().query("rol == 'A'"))
    if x.shape != (2368, N):
        raise ValueError("Expected 2368 training windows")
    levels = {k: [] for k in KS}
    for start in range(0, len(x), 24):
        batch = x[start : start + 24]
        amp = mapas(batch)[0]
        for k in KS:
            band = FREQ > k / 4
            valid = VALID[band].all(0)
            scale = batch[:, :: N // k].std(-1, keepdims=True).clip(0.1)
            strength = amp[:, band].max(1) / scale
            levels[k].append(strength[:, valid].ravel())
    return {
        k: float(np.quantile(np.concatenate(parts), 0.8)) for k, parts in levels.items()
    }


def runs(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(boundaries[::2].tolist(), boundaries[1::2].tolist()))


def episodes(mask, support):
    first, last = np.flatnonzero(support)[[0, -1]]
    return [(a, b) for a, b in runs(mask) if b - a >= 3 and a > first and b <= last]


def pairs(native, pred):
    """Maximise ordered matches and then minimise the sum of endpoint errors."""

    @lru_cache(None)
    def match(i, j):
        if i == len(native) or j == len(pred):
            return (0, 0, ())
        choices = [match(i + 1, j), match(i, j + 1)]
        a, b = native[i]
        c, d = pred[j]
        overlap = max(0, min(b, d) - max(a, c))
        if abs(c - a) <= 2 and abs(d - b) <= 2 and 2 * overlap >= max(b, d) - min(a, c):
            n, e, path = match(i + 1, j + 1)
            choices.append((n + 1, e - abs(c - a) - abs(d - b), ((i, j),) + path))
        return max(choices, key=lambda z: z[:2])

    return match(0, 0)[2]


def detect(amp, k, limit):
    band = FREQ > k / 4
    valid = VALID[band].all(0)
    mask = (amp[band].max(0) > limit) & valid
    return episodes(mask, valid)


def score(ref, out, original, detected, k):
    idx = dict(pairs(original, detected))
    band = FREQ > k / 4
    freq = FREQ[band]
    checks = {}
    for j, (a, b) in enumerate(original):
        t = a + int(ref[band, a:b].max(0).argmax())
        p, q = ref[band, t], out[band, t]
        h = p.argmax()
        good_f = abs(freq[h] - freq[q.argmax()]) <= max(2, 0.08 * freq[h])
        good_p = 0.5 <= (q[h] / p[h]) ** 2 <= 2.0
        checks[(20 * a, 20 * b, 20 * t + 10)] = (
            j in idx,
            j in idx and good_f and good_p,
            freq[h],
        )
    return (
        len(original),
        len(detected),
        len(idx),
        sum(int(c[1]) for c in checks.values()),
    ), checks


def write_results(rows):
    out = WORK / "results"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        rows,
        columns=[
            "K",
            "record",
            "method",
            "draw",
            "reference",
            "detected",
            "matched",
            "joint",
        ],
    )
    ordered = df.sort_values(["K", "method", "record"])
    data = ordered.to_csv(index=False, lineterminator="\r\n").encode("ascii")
    path = out / "eeg_episodes.csv"
    path.write_bytes(data)
    if sha256(data).hexdigest() != COUNTS_SHA256:
        raise ValueError(
            f"Episode counts or selected draws differ from S3. Compare {path} with counts.csv."
        )
    totals = ordered.groupby(["K", "method"])[
        ["reference", "detected", "matched", "joint"]
    ].sum()
    totals["F1_percent"] = 200 * totals.matched / (totals.reference + totals.detected)
    totals.to_csv(out / "eeg_episode_totals.csv")
    print(totals.round(2).to_string())


@torch.inference_mode()
def run():
    from .eeg_episode_figure import display_map, panel

    torch.set_num_threads(1)
    levels = thresholds()
    records = table().query("rol in ['E','H']").reset_index(drop=True)
    if len(records) != 400 or records.persona.nunique() != 50:
        raise ValueError("Expected 400 evaluation windows from 50 participants")
    x = waves(records)
    model = EEG()
    images, labels, rows = {}, {}, []
    refs = np.concatenate([mapas(batch)[0] for batch in np.split(x, 25)])
    for k in KS:
        edge = 0
        for start in range(0, len(x), 16):
            batch = x[start : start + 16]
            obs = batch[:, :: N // k]
            pred = model(obs, 2120000 + k * 40 + start)
            limits = obs.std(-1).clip(0.1) * levels[k]
            maps = [mapas(pred[key])[0] for key in ("conformer", "selected")]
            for i, limit in enumerate(limits):
                n = start + i
                ref = refs[n]
                original = detect(ref, k, limit)
                for m, method in enumerate("CG"):
                    out = maps[m][i]
                    vals, detail = score(ref, out, original, detect(out, k, limit), k)
                    draw = int(pred["candidate"][i]) if m else 0
                    rows.append((k, n, method, draw, *vals))
                    if k == 625 and method == "G":
                        edge += sum(
                            int(both and hz == FREQ[FREQ > k / 4][0])
                            for _, both, hz in detail.values()
                        )
                    for r in EXAMPLES:
                        if (r.K, r.row) == (k, n):
                            labels[k, m + 1] = detail[r.start, r.end, r.peak]
                            if m:
                                arr = np.stack(
                                    [
                                        batch[i],
                                        pred["conformer"][i],
                                        pred["selected"][i],
                                    ]
                                )
                                images[k] = arr, display_map(arr)
        if k == 625:
            if edge != 19:
                raise ValueError(
                    f"Expected 19 joint matches at the first centre above Nyquist, got {edge}"
                )
            print("Joint generator matches at the first centre above Nyquist", edge)
    write_results(rows)
    panel(EXAMPLES, images, labels, WORK / "figures" / "eeg_episodes.pdf")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
