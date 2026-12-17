"""Optional fit of a new temporal Transformer on frozen synthetic features."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from . import KS, data, order, zoom, zones, ridges
from .frames import partitions
from .transformer import Trayectoria, unpack, objective, WEIGHTS

EPOCHS = 18
BATCH = 128


def cached(k, ids, w):
    """Extract ridges from training and development records only."""
    return np.concatenate(
        [ridges.ridges(w[v, :: 5000 // k].copy(), k) for v in np.array_split(ids, 64)]
    )


@torch.no_grad()
def prepare(k, dev):
    w, fit, tune, valid = partitions()
    assert len(np.unique(np.r_[fit, tune, valid])) == len(w) == 10240
    ids = np.r_[fit, tune]
    rr = cached(k, ids, w)
    truth = cached(5000, ids, w)
    net = order.network(zones.Copia(k), k).eval().requires_grad_(False)
    cols = []
    for j in range(0, len(ids), 128):
        sl = slice(j, j + 128)
        x = w[ids[sl]]
        y = x[:, :: 5000 // k].copy()
        freq = (
            np.nan_to_num(
                truth[sl][:, np.round(zoom.T_GAP * 100).astype(int).clip(0, 99), 0]
            )
            / k
        )
        targets = (*zones.labels(x, k), freq)
        cols.append(
            (*unpack(net, y, rr[sl], k), *[torch.from_numpy(t) for t in targets])
        )
    return net, [torch.cat(col).to(dev) for col in zip(*cols)], len(fit)


def fit(k, dest, device):
    net, tensors, n = prepare(k, device)
    torch.manual_seed(72300 + k)
    model = Trayectoria(net, True).to(device)
    optimizer = torch.optim.AdamW(
        [
            dict(params=model.layers.parameters(), lr=0.0015),
            dict(params=[model.pos, model.peso, *model.final.parameters()], lr=0.00055),
        ],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.00004
    )
    best = float("inf")
    history = []
    rng = np.random.default_rng(81020 + k)
    path = dest / f"Transformer_{k}.pt"
    for epoch in range(1, EPOCHS + 1):
        row = {"epoch": epoch}
        for training, idx in [
            (True, rng.permutation(n)),
            (False, np.arange(n, len(tensors[0]))),
        ]:
            model.train(training)
            losses = []
            with torch.set_grad_enabled(training):
                for i in range(0, len(idx), BATCH):
                    ix = torch.as_tensor(idx[i : i + BATCH], device=device)
                    batch = [tensor.index_select(0, ix) for tensor in tensors]
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    loss = objective(model(*batch[:3]), *batch[3:])
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        optimizer.step()
                    losses.append(loss.detach())
            value = torch.stack(losses).mean().item()
            if not np.isfinite(value):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            row["training" if training else "development"] = value
        scheduler.step()
        history.append(row)
        print(k, row, flush=True)
        if row["development"] < best:
            best = row["development"]
            chosen = epoch
            tmp = path.with_suffix(".partial")
            torch.save(
                dict(
                    K=k,
                    epoch=epoch,
                    arm="Transformer",
                    dev=best,
                    state={key: v.cpu() for key, v in model.state_dict().items()},
                ),
                tmp,
            )
            tmp.replace(path)
    meta = dict(K=k, epoch=chosen, sha256=data.digest(path), history=history)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", required=True)
    parser.add_argument("--k", type=int, nargs="+", choices=KS, default=KS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.output.resolve()
    if path.is_relative_to(WEIGHTS.resolve()) or path.exists():
        parser.error("Choose a new output directory outside the release weights.")
    data.check()
    path.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(5)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for k in dict.fromkeys(args.k):
        fit(k, path, device)
        if device == "mps":
            torch.mps.empty_cache()
