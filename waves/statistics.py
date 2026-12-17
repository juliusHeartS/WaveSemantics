"""Paired whole-wave resampling and conditional frequency tables."""

import numpy as np
import pandas as pd
from scipy.fft import rfft

from . import KS, WORK
from .data import additional, load

CHECK = WORK / "results" / "transformer"


def peaks(x, k):
    w = np.hanning(k // 25)
    out = []
    for i in range(0, len(x), 256):
        v = x[i : i + 256, :: 5000 // k].reshape(-1, 25, len(w))
        z = rfft((v - (v * w).sum(-1, keepdims=True) / w.sum()) * w, axis=-1) / w.sum()
        p = abs(z) ** 2
        p[..., 0] = 0
        h = p[..., 1:].argmax(-1) + 1
        power = sum(
            (
                np.take_along_axis(
                    p, np.minimum(h + j, p.shape[-1] - 1)[..., None], -1
                )[..., 0]
                * (h + j < p.shape[-1])
                for j in (-1, 0, 1)
            )
        )
        out.append(np.stack((h, power / p.sum(-1).clip(1e-20) >= 0.5), axis=-1))
    return np.concatenate(out).astype(np.int32)


def extract():
    records, split, _ = load()
    train = records[split["training"]]
    test = additional()
    assert (
        len(train) == 8192
        and len(test) == 1024
        and set(split["training"]).isdisjoint(split["validation"])
    )
    n = len(train)
    x = np.concatenate((train, test))
    native = peaks(x, 5000)
    bank = {}
    for k in KS:
        f, h = peaks(x, k).transpose(2, 0, 1)
        hit = (native[..., 0] * 25 > k / 2 + 25) & (native[..., 1] == 1)
        z = hit[:, 1:-1].astype(np.int32)
        local = (2 * (f - 1) + h)[:, 1:-1]
        bank[f"z_{k}"] = z[n:].astype("uint8")
        for lag in (0, 1, 11):

            def direction(offset):
                return 1 + np.sign(np.roll(f, -offset, axis=1) - f)[:, 1:-1]

            label = (
                local if not lag else 9 * local + 3 * direction(-lag) + direction(lag)
            )
            counts = np.bincount(
                (label[:n] * 2 + z[:n]).ravel(),
                minlength=2 * (k // 25) * (9 if lag else 1),
            ).reshape(-1, 2)
            assert counts.sum() == n * 23
            bank[f"train_{k}_{lag}"] = counts
            bank[f"test_{k}_{lag}"] = label[n:].astype("uint16")
    np.savez_compressed(CHECK / "conditional_cells.npz", **bank)


def rates():
    rows = []
    paired = []
    with np.load(CHECK / "conditional_cells.npz") as a:
        for k in KS:
            z = a[f"z_{k}"]
            assert z.shape == (1024, 23)
            row = {
                "K": k,
                "events": int(z.sum()),
                "eligible": z.size,
                "waves_positive": int(z.any(1).sum()),
            }
            loss = []
            base = None
            for lag, name in [(0, "local"), (1, "adjacent"), (11, "distant")]:
                train = a[f"train_{k}_{lag}"]
                ix = a[f"test_{k}_{lag}"]
                total = train.sum(1)
                if lag:
                    assert np.array_equal(
                        train.reshape(-1, 9, 2).sum(1), a[f"train_{k}_0"]
                    )
                    assert np.array_equal(ix // 9, a[f"test_{k}_0"])
                    fallback = np.repeat(base, 9)
                else:
                    fallback = np.full(len(train), train[:, 1].sum() / train.sum())
                r = np.divide(train[:, 1], total, out=fallback, where=total != 0)
                if not lag:
                    base = r
                row["empty_" + name] = int((total[ix] == 0).sum())
                risk = ((z - r[ix]) ** 2).mean(1)
                row[name] = risk.mean()
                loss.append(risk)
            paired.extend((loss[0] - loss[1], loss[2] - loss[1]))
            rows.append(row)
    rng = np.random.default_rng(615121)
    delta = np.array(paired).T
    draws = np.empty((20000, 12))
    for start in range(0, 20000, 200):
        ix = rng.integers(1024, size=(200, 1024))
        draws[start : start + 200] = delta[ix].mean(1)
    q = 0.025 / 12
    lo, hi = np.quantile(draws, [q, 1 - q], axis=0)
    for i, r in enumerate(rows):
        for t, tag in enumerate(("local_gain", "distant_gain")):
            j = 2 * i + t
            r[tag] = delta[:, j].mean()
            r[tag + "_lo"] = lo[j]
            r[tag + "_hi"] = hi[j]
    return (pd.DataFrame(rows), pd.DataFrame())


if __name__ == "__main__":
    CHECK.mkdir(exist_ok=True, parents=True)
    extract()
    frame, _ = rates()
    frame.to_csv(CHECK / "conditional_results.csv", index=False)
    print(frame.to_string(index=False))
