"""Evaluate eight draws and the observation-preserving Conformer on held-out O2."""

import argparse

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import KS, WORK, N
from .eeg_metrics import high, mapas, medir
from .inference import EEG
from .lemon import table, waves

OUT = WORK / "results"


def summary(rows):
    fields = ["banda_dB", "alineacion_banda", "forma"]
    means = rows.groupby(["method", "persona"])[fields].mean()
    g = means.loc["Generator"].sort_index()
    c = means.loc["Conformer"].sort_index()
    assert g.index.equals(c.index) and len(g) == 50
    ix = np.random.default_rng(251202).integers(0, len(g), (10000, len(g)))
    for col in fields:
        a, b = g[col].to_numpy(), c[col].to_numpy()
        low, high_ci = np.quantile(a[ix].mean(1) - b[ix].mean(1), [0.025, 0.975])
        yield dict(
            metric=col,
            generator=a.mean(),
            conformer=b.mean(),
            difference=a.mean() - b.mean(),
            lower=low,
            upper=high_ci,
            participants=len(g),
        )


def run(ks):
    OUT.mkdir(exist_ok=True, parents=True)
    records = table().query("rol in ['E','H']").reset_index(drop=True)
    assert len(records) == 400 and records.persona.nunique() == 50
    full = waves(records)
    net = EEG()
    torch.set_num_threads(3)
    results = []
    with threadpool_limits(1, user_api="blas"):
        for k in ks:
            rows = []
            for j in range(0, len(records), 16):
                x = full[j : j + 16]
                out = net(x[:, :: N // k], 2120000 + k * 40 + j)
                truth = high(x, k)
                p = (abs(truth) ** 2).sum(-1)
                ref = mapas(x)
                for label, key in [
                    ("Generator", "selected"),
                    ("Conformer", "conformer"),
                ]:
                    v = out[key]
                    z = high(v, k)
                    q = (abs(z) ** 2).sum(-1)
                    vals = medir(x, v, k, ref, mapas(v), net.bank.whole.a0)
                    vals["banda_dB"] = np.abs(
                        10 * np.log10((q + 1e-20) / (p + 1e-20))
                    ).mean(-1)
                    vals["alineacion_banda"] = (
                        (z * truth.conj()).real.sum(-1) / np.sqrt(q * p).clip(1e-20)
                    ).mean(-1)
                    rows.append(
                        pd.DataFrame(
                            dict(
                                **vals,
                                method=label,
                                persona=records.persona.iloc[j : j + len(x)].to_numpy(),
                                row=np.arange(j, j + len(x)),
                                candidate=out["candidate"]
                                if label == "Generator"
                                else 0,
                            )
                        )
                    )
            df = pd.concat(rows, ignore_index=True)
            df.drop(columns="persona").to_csv(OUT / f"closed_{k}.csv", index=False)
            results.extend(dict(K=k, **v) for v in summary(df))
            print(k, results[-1], flush=True)
    pd.DataFrame(results).to_csv(
        OUT / ("eeg.csv" if tuple(ks) == KS else "eeg_subset.csv"), index=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=int, nargs="+", choices=KS, default=KS)
    run(p.parse_args().k)
