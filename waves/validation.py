"""Reproduce the 2048-wave local/global validation and temporal controls."""

import argparse

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import KS, WORK
from . import order as o
from .data import load
from .inference import Synthetic, synthetic_bank
from .metrics import shared, tres
from .ridges import ridges
from .zones import calcular, prueba_rasgos, vec

OUT = WORK / "results"


@torch.inference_mode()
def batch(model, x, ids, start):
    k = model.k
    y = x[:, :: 5000 // k].copy()
    sd = 910004 + k + start * 101
    net = o.network(model.net, k)
    base = model.carrier.generar(y, 8, sd)
    vals = o.local(net, *(torch.from_numpy(a) for a in o.tuplas(y, ridges(y, k), k)))
    arms = {}
    for label, index in [
        ("ordered", None),
        ("permuted", torch.from_numpy(o.orden(ids, 19, k))),
    ]:
        logits = (
            o.salida(net, net.pasos, *vals, index)[0][:, : 5000 // k]
            .transpose(1, 2)
            .numpy()
        )
        g = model.net.emitir(y, base, logits, sd)
        assert np.isfinite(g).all() and (g[:, :, :: 5000 // k] == y[:, None]).all()
        z = calcular(x, g)[0]
        hi = (z["ref_sharp"] >= 0.5) & (z["real"] > k / 2 + 25)
        ok = z["both"] & hi[:, None] & (z["hz"] > k / 2)
        arms[label] = ok.sum(-1).mean(-1)
        if index is None:
            ranks = model.bank.rank(g)
            ix = ranks["local_global"]
            selected = g[np.arange(len(g)), ix]
            arms.update(id=ids, high=hi.sum(1), candidate=ix + 1)
            features = prueba_rasgos(y, g, logits)
            perm = o.orden(ids, 25, k)
            shuffled = np.take_along_axis(features, perm[:, None, :, None], axis=2)
            altered = np.take_along_axis(
                vec(shuffled), perm.argsort(1)[:, None, :, None], axis=2
            )
            for key, v in [("selector", vec(features)), ("shuffled_selector", altered)]:
                scores = (
                    model.trees["vecinos"]
                    .predict(v.reshape(-1, v.shape[-1]))
                    .reshape(v.shape[:-1])
                    .sum(-1)
                )
                pick = np.where(
                    scores == scores.max(-1, keepdims=True),
                    ranks["global_distance"],
                    np.inf,
                ).argmin(1)
                arms[key] = ok[np.arange(len(g)), pick].sum(-1)
    conf = model.conformer(torch.from_numpy(y)).numpy()
    pair = np.stack([selected, conf], 1)
    assert (pair[:, :, :: 5000 // k] == y[:, None]).all()
    z, h, q, _, fast, aligned, extra, _ = calcular(x, pair)
    overlap = shared(x, pair)
    sides = []
    for i, name in enumerate(("Generator", "Conformer")):
        sides.append(
            pd.DataFrame(
                dict(
                    id=ids,
                    method=name,
                    K=k,
                    fast_count=h.sum(-1),
                    quiet=q.sum(-1),
                    peak=z["freq"][:, i].sum(-1),
                    joint=z["both"][:, i].sum(-1),
                    complete=z["both"][:, i].all(-1),
                    fast_peak=(tres(z["freq"][:, i]) & h).sum(-1),
                    fast_joint=fast[:, i].sum(-1),
                    aligned=aligned[:, i].sum(-1),
                    extra=extra[:, i].sum(-1),
                    shared=overlap[:, i],
                )
            )
        )
    return pd.concat(sides), pd.DataFrame(arms)


def contrast():
    df = [pd.read_csv(OUT / f"val_order_{k}.csv") for k in KS]
    active = [(k, t) for k, t in zip(KS, df) if t.high.sum() > 0]
    arms = [
        (k, tag, t, t[a].values, t[b].values)
        for tag, a, b in [
            ("generation", "ordered", "permuted"),
            ("selection", "selector", "shuffled_selector"),
        ]
        for k, t in active
    ]
    diff = np.stack([a - b for _, _, _, a, b in arms], 1)
    den = np.stack([t.high for _, _, t, _, _ in arms], 1).astype("d")
    rng = np.random.default_rng(844401)
    boot = []
    for _ in range(300):
        ix = rng.integers(0, 2048, (100, 2048))
        boot.append(100 * diff[ix].sum(1) / den[ix].sum(1))
    q = 0.025 / len(arms)
    lo, hi = np.quantile(np.vstack(boot), [q, 1 - q], axis=0)
    pd.DataFrame(
        [
            dict(
                K=k,
                control=tag,
                observed=100 * a.sum() / t.high.sum(),
                altered=100 * b.sum() / t.high.sum(),
                pp=100 * (a - b).sum() / t.high.sum(),
                lower=lo[i],
                upper=hi[i],
            )
            for i, (k, tag, t, a, b) in enumerate(arms)
        ]
    ).to_csv(OUT / "validation_order.csv", index=False)


def run(ks, limit=None):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    w, split, _ = load()
    ids = np.sort(split["validation"])
    assert not set(ids) & set(split["training"])
    with threadpool_limits(1):
        bank = synthetic_bank(True)
        tables = []
        for k in ks:
            m = Synthetic(k, bank)
            groups = []
            for j in range(0, len(ids), 16):
                sub = ids[j : j + 16]
                groups.append(batch(m, w[sub], sub, j))
                if not (j + 16) % 128:
                    print(k, j + 16, len(ids), flush=True)
                if limit and len(groups) >= limit:
                    break
            values, tests = [pd.concat(z, ignore_index=True) for z in zip(*groups)]
            if not limit:
                tests.to_csv(OUT / f"val_order_{k}.csv", index=False)
                values.to_csv(OUT / f"validation_{k}.csv", index=False)
            agg = (
                values.groupby(["K", "method"])
                .sum(numeric_only=True)
                .drop(columns="id")
            )
            agg["shared"] /= len(tests)
            tables.append(agg)
            print(agg.to_string(), flush=True)
        if limit:
            return
        if tuple(ks) == KS:
            pd.concat(tables).to_csv(OUT / "validation.csv")
            contrast()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", nargs="+", choices=KS, type=int, default=KS)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Check one batch per K without saving validation tables",
    )
    args = p.parse_args()
    run(args.k, 1 if args.smoke else None)
