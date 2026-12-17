"""Recompute paired Transformer and Conformer scores on the two synthetic splits."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import KS, N, ROOT, WORK, data
from .assets import verify as assets_present
from .transformer import Synthetic
from .trajectory_metrics import measure

OUT = WORK / "results/transformer"
REFERENCE = json.loads((ROOT / "config/trajectory_checks.json").read_text())
SCORES = ("superlet", "morlet", "phase", "fourier", "corr")
RATES = {"ok": "n_40", "ok3": "n_120", "fixed": "n_fixed", "false": "n_quiet"}
SYSTEMS = ("Conformer", "Transformer")


def inputs(split):
    if split == "test":
        return data.additional(), np.arange(50000, 51024)
    if split != "val":
        raise ValueError(split)
    a, partition, _ = data.load()
    ids = np.sort(partition["validation"])
    return a[ids], ids


def infer(model, split, start, x):
    """Fix ordering and draw stream independently of the unobserved samples."""
    seed = (
        520400 + model.k + start if split == "test" else 910004 + model.k + start * 101
    )
    policy = "fourier" if split == "test" else "local_global"
    return model(x[:, :: N // model.k].copy(), seed, policy)


def paired(model, split, count):
    x, ids = inputs(split)
    pieces = []
    for i in range(0, count, 16):
        ref = x[i : i + 16]
        result = infer(model, split, i, ref)
        both = np.stack([result["conformer"], result["selected"]], axis=1)
        a = measure(ref, both, model.k)
        for j, name in enumerate(SYSTEMS):
            d = dict(
                K=model.k,
                id=ids[i : i + 16],
                system=name,
                draw=result["candidate"] if j else 0,
                n_40=a["hi"],
                n_120=a["hi3"],
                n_fixed=a["opportunities"],
                n_quiet=a["quiet"],
            )
            d.update({f: a[f][:, j] for f in (*SCORES, *RATES)})
            pieces.append(pd.DataFrame(d))
        if (i + 16) % 128 == 0:
            print(split, model.k, i + 16, "/", count, flush=True)
    return pd.concat(pieces, ignore_index=True).sort_values(
        ["id", "system"], ignore_index=True
    )


def verify_frame(df, split, k, n):
    expected = REFERENCE[split][str(k)][str(n)]
    if (
        len(df) != 2 * n
        or not (df.K == k).all()
        or df.duplicated(["id", "system"]).any()
    ):
        raise ValueError(f"Incorrect records for {split}, K={k}")
    summaries = []
    for arm in SYSTEMS:
        g = df[df.system == arm].sort_values("id")
        if len(g) != n:
            raise ValueError("Incomplete system")
        ref = expected[arm]
        if arm == "Transformer":
            if hashlib.sha256(bytes(g.draw.tolist())).hexdigest() != ref["draw_sha256"]:
                raise ValueError(f"Draw indices differ for {split}, K={k}")
        elif (g.draw != 0).any():
            raise ValueError("The Conformer has no draw index")
        row = {"K": k, "system": arm, "signals": n}
        for f in SCORES:
            if not np.isfinite(g[f]).all():
                raise ValueError(f"Nonfinite value for {f}")
            row[f] = g[f].mean()
            np.testing.assert_allclose(
                row[f], ref[f], atol=2e-6, rtol=0, err_msg=f"{arm} {f}"
            )
        for f, den in RATES.items():
            for key in (f, den):
                row[key] = g[key].sum()
                if row[key] != ref[key]:
                    raise ValueError(f"{arm} {key} differs for K={k}")
            row[f + "_rate"] = row[f] / row[den] if row[den] else np.nan
        summaries.append(row)
    return summaries


def contrasts(frame):
    """Paired signal bootstrap with simultaneous intervals over eligible K."""
    rows = []

    def grid(name, system):
        return (
            frame[frame.system == system]
            .pivot(index="id", columns="K", values=name)
            .sort_index()[list(KS)]
        )

    for score in ("superlet", "ok3"):
        t, c = grid(score, "Transformer"), grid(score, "Conformer")
        denom = grid("n_120", "Transformer")
        if not t.index.equals(c.index) or not denom.equals(grid("n_120", "Conformer")):
            raise ValueError("Unpaired signals")
        total = denom.to_numpy() if score == "ok3" else np.ones(t.shape)
        good = total.sum(0) > 0
        delta = (t - c).to_numpy()[:, good]
        w = total[:, good]
        n = len(t)
        theta = 100 * delta.sum(0) / w.sum(0)
        rng = np.random.default_rng(176251)
        boot = []
        for _ in range(40):
            j = rng.integers(n, size=(250, n))
            b = np.bincount(
                (j + np.arange(250)[:, None] * n).ravel(), minlength=n * 250
            ).reshape(250, n)
            boot.append(100 * (b @ delta) / (b @ w))
        boot = np.vstack(boot)
        sd = boot.std(0, ddof=1)
        critical = np.quantile(np.max(abs((boot - theta) / sd), axis=1), 0.95)
        for k, d, s in zip(np.array(KS)[good], theta, sd, strict=True):
            rows.append(
                dict(
                    metric=score,
                    K=k,
                    delta_pp=d,
                    lower=d - critical * s,
                    upper=d + critical * s,
                )
            )
    return pd.DataFrame(rows)


def run(ks=KS, splits=("test", "val"), smoke=True):
    data.check()
    for group in ["common", *map(str, ks)]:
        if not assets_present(group):
            raise RuntimeError(
                f"Missing or changed assets. Run python -m waves.assets {group}"
            )
    torch.set_num_threads(1)
    folder = OUT / ("smoke" if smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        for split in splits:
            n = 16 if smoke else (1024 if split == "test" else 2048)
            frames = []
            rows = []
            for k in ks:
                df = paired(Synthetic(k), split, n)
                pair = verify_frame(df, split, k, n)
                rows.extend(pair)
                frames.append(df)
                df.to_csv(folder / f"{split}_{k}.csv", index=False)
                print(
                    f"Verified {split} K={k} n={n}, superlet overlap: "
                    f"Conformer {pair[0]['superlet']:.6f}, Transformer {pair[1]['superlet']:.6f}",
                    flush=True,
                )
            if set(ks) == set(KS):
                pd.DataFrame(rows).to_csv(folder / f"{split}_summary.csv", index=False)
                if not smoke:
                    contrasts(pd.concat(frames, ignore_index=True)).to_csv(
                        folder / f"{split}_contrasts.csv", index=False
                    )


def verify_files(split, smoke=False):
    folder = OUT / ("smoke" if smoke else "full")
    n = 16 if smoke else (1024 if split == "test" else 2048)
    for k in KS:
        verify_frame(pd.read_csv(folder / f"{split}_{k}.csv"), split, k, n)
    print(split, n, "signals per grid verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, nargs="+", choices=KS, default=KS)
    parser.add_argument("--split", choices=["test", "val", "both"], default="both")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Evaluate entire partitions instead of the first 16 signals per K.",
    )
    args = parser.parse_args()
    run(
        tuple(dict.fromkeys(args.k)),
        ("test", "val") if args.split == "both" else (args.split,),
        not args.full,
    )
