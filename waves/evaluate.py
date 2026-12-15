"""Recompute synthetic peak recovery and temporal order controls on new signals."""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample
from threadpoolctl import threadpool_limits

from . import KS, WORK
from . import order as o
from .data import additional
from .inference import Synthetic, synthetic_bank
from .ridges import ridges
from .zones import calcular, labels

OUT = WORK / "results"


@torch.inference_mode()
def batch(m, x, start):
    k = m.k
    y = x[:, :: 5000 // k].copy()
    seed = 520400 + k + start
    base = m.carrier.generar(y, 8, seed)
    net = o.network(m.net, k)
    vals = o.local(net, *(torch.from_numpy(a) for a in o.tuplas(y, ridges(y, k), k)))
    ids = np.arange(start, start + len(y))
    rot = np.tile(np.arange(19), (len(y), 1))
    rot[:, 2:-2] = np.roll(rot[:, 2:-2], 5, axis=1)
    arms = {
        "ordered": None,
        **{f"p{t}": o.orden(ids, 19, k, t) for t in range(5)},
        "rotate": rot,
    }
    counts = {"id": ids + 50000}
    for name, perm in arms.items():
        ix = None if perm is None else torch.from_numpy(perm)
        ll = (
            o.salida(net, net.pasos, *vals, ix)[0][:, : 5000 // k]
            .transpose(1, 2)
            .numpy()
        )
        g = m.net.emitir(y, base, ll, seed)
        assert np.isfinite(g).all() and (g[:, :, :: 5000 // k] == y[:, None]).all()
        hi, hi3, correct, triple = o.score(x, g, k).T
        if name == "ordered":
            counts.update(hi=hi, hi3=hi3, fallback=o.low_count(k, ll, seed).sum(1))
            ranks = m.bank.rank(g)
            a = ranks["fourier"]
            b = m.select(y, g, ll, ranks["global_distance"])
            pair = calcular(x, g)
            fast, phase, extra = pair[4:7]
            rows = np.arange(len(g))

            def count(v, pick):
                return v[rows, pick].sum(1)

            conf = m.conformer(torch.from_numpy(y)).numpy()
            assert np.array_equal(conf[:, :: 5000 // k], y)
            controls = calcular(x, np.stack([conf, resample(y, 5000, axis=1)], 1))[
                4
            ].sum(-1)
            target = labels(x, k)[0]
            pred = ll.argmax(-1)
            test = pd.DataFrame(
                dict(
                    id=ids + 50000,
                    opportunities=pair[1].sum(1),
                    G=count(fast, a),
                    C=controls[:, 0],
                    I=controls[:, 1],
                    phase=count(phase, a),
                    false=count(extra, a),
                    best_single=fast.sum(-1).max(1),
                    available=fast.any(1).sum(-1),
                    global_index=a + 1,
                    policy_index=b + 1,
                    policy_joint=count(fast, b),
                    policy_phase=count(phase, b),
                    policy_false=count(extra, b),
                    high_sites=(target > 0).sum(1),
                    zone=((target > 0) & (pred == target)).sum(1),
                    shifted=((target > 0) & (np.roll(pred, 125, axis=1) == target)).sum(
                        1
                    ),
                )
            )
        counts[name] = correct
        counts[name + "_3"] = triple
    counts["previous"], counts["previous_3"] = o.score(x, base, k)[:, 2:].T
    return pd.DataFrame(counts), test


def run(ks):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    x = additional()
    with threadpool_limits(1):
        bank = synthetic_bank()
        for k in ks:
            m = Synthetic(k, bank)
            blocks = []
            for j in range(0, len(x), 16):
                blocks.append(batch(m, x[j : j + 16].copy(), j))
                if not (j + 16) % 128:
                    print(k, j + 16, len(x), flush=True)
            for filename, items in zip(("order", "test"), zip(*blocks)):
                df = pd.concat(items, ignore_index=True)
                df.to_csv(OUT / f"{filename}_{k}.csv", index=False)
            print(
                k,
                df[["opportunities", "G", "C", "I", "phase", "false"]].sum().to_dict(),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=int, nargs="+", choices=KS, default=KS)
    run(p.parse_args().k)
