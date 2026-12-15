"""Paired whole-wave resampling and conditional frequency tables."""

import numpy as np
import pandas as pd
from scipy.fft import rfft

from . import KS, WORK
from .data import additional, load

CHECK = WORK / "results"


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
        if (CHECK / f"order_{k}.csv").exists():
            assert np.array_equal(
                hit[n:].sum(1), pd.read_csv(CHECK / f"order_{k}.csv").hi
            )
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
    spread = []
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
            if not (CHECK / f"order_{k}.csv").exists():
                continue
            t = pd.read_csv(CHECK / f"order_{k}.csv").query("hi3>0")
            d = 5 * t.ordered_3 - sum((t[f"p{i}_3"] for i in range(5)))
            spread.append(
                dict(
                    K=k,
                    n=len(t),
                    more=int((d > 0).sum()),
                    equal=int((d == 0).sum()),
                    fewer=int((d < 0).sum()),
                    macro_pp=(100 * d / (40 * t.hi3)).mean(),
                )
            )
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
    return (pd.DataFrame(rows), pd.DataFrame(spread))


def ci(x, den, unit, correction):
    rng = np.random.default_rng(1250634)
    out = []
    num = np.column_stack([x, den])
    for _ in range(100):
        w = rng.multinomial(1024, np.ones(1024) / 1024, size=200)
        v = w @ num
        out.append(100 * v[:, : x.shape[1]] / (unit * v[:, x.shape[1] :]))
    bounds = np.quantile(
        np.concatenate(out), [0.025 / correction, 1 - 0.025 / correction], axis=0
    )
    return np.column_stack((100 * x.sum(0) / (unit * den.sum(0)), bounds.T))


def stats():
    raw = []
    for k in KS:
        a = pd.read_csv(CHECK / f"order_{k}.csv")
        assert np.array_equal(a.id, np.arange(50000, 51024))
        raw.append(a)
    rows = []
    for suffix in ["", "_3"]:
        den = np.stack([v["hi" if suffix == "" else "hi3"] for v in raw], axis=1)
        hit = np.stack(
            [
                v[
                    ["ordered" + suffix]
                    + [f"p{i}{suffix}" for i in range(5)]
                    + ["rotate" + suffix, "previous" + suffix]
                ].values
                for v in raw
            ],
            axis=1,
        )
        assert (hit <= 8 * den[:, :, None]).all()
        support = den.sum(0) > 0
        idx = np.flatnonzero(support)
        fixed = hit[:, :, 0]
        diff = np.concatenate(
            [
                (fixed - other)[:, idx]
                for other in [hit[:, :, 1:6].mean(-1), hit[:, :, 6], hit[:, :, 7]]
            ],
            axis=1,
        )
        limits = ci(diff, np.tile(den[:, idx], (1, 3)), 8, diff.shape[1]).reshape(
            3, len(idx), 3
        )
        for i, k in enumerate(KS):
            row = dict(
                K=k,
                ms=40 if not suffix else 120,
                n=int(den[:, i].sum()),
                waves=int((den[:, i] > 0).sum()),
                fallback=int(raw[i].fallback.sum()),
            )
            if support[i]:
                qq = 100 * hit[:, i, :].sum(0) / (row["n"] * 8)
                row.update(
                    correct=qq[0],
                    shuffle=qq[1:6].mean(),
                    lo_perm=qq[1:6].min(),
                    hi_perm=qq[1:6].max(),
                    rotate=qq[-2],
                    previous=qq[-1],
                )
                for j, key in enumerate(["permutation", "rotation", "prior"]):
                    d, l, h = limits[j, list(idx).index(i)]
                    row.update({key: d, key + "_lo": l, key + "_hi": h})
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(CHECK / "independent.csv", float_format="%.6f", index=False)
    print(frame.round(2).to_string(index=False))


def comparison():
    a = np.stack(
        [
            pd.read_csv(CHECK / f"test_{k}.csv")[
                ["opportunities", "G", "C", "I", "phase", "false", "best_single"]
            ].to_numpy()
            for k in KS
        ],
        axis=1,
    ).astype(float)
    assert np.all(a[:, :, 0] == a[:, [0], 0])
    r = np.random.default_rng(20261215)
    dist = []
    for _ in range(100):
        w = r.multinomial(len(a), np.ones(len(a)) / len(a), size=200)
        z = (w @ a.reshape(len(a), -1)).reshape(len(w), 6, -1)
        dist.append(100 * (z[:, :, 1:2] - z[:, :, 2:4]) / z[:, :, :1])
    q = 0.025 / 12
    lo, hi = np.quantile(np.concatenate(dist), [q, 1 - q], axis=0)
    result = pd.DataFrame(
        a.sum(axis=0).astype(int),
        columns=["opportunities", "G", "C", "I", "phase", "false", "best_single"],
    )
    result.insert(0, "K", KS)
    for j, key in enumerate(("C", "I")):
        result["diff_" + key] = 100 * (result.G - result[key]) / result.opportunities
        result["lo_" + key] = lo[:, j]
        result["hi_" + key] = hi[:, j]
    result.to_csv(CHECK / "test.csv", index=False, float_format="%.5f")
    print(result.round(2).to_string(index=False))


if __name__ == "__main__":
    CHECK.mkdir(exist_ok=True, parents=True)
    extract()
    for frame, name in zip(rates(), ("conditional_results", "paired_waves")):
        if not frame.empty:
            frame.to_csv(CHECK / (name + ".csv"), index=False)
            print(frame.to_string(index=False))
    if all((CHECK / f"order_{k}.csv").exists() for k in KS):
        stats()
    if all((CHECK / f"test_{k}.csv").exists() for k in KS):
        comparison()
