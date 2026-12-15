"""Construct the synthetic records and partitions on the one-second clock."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import WORK, N
from .signalbuilder.noise_profiles import NoiseProfileConfig
from .signalbuilder.signal_generator import generate_demo_signal

DIR = WORK / "synthetic"
CONFIG = NoiseProfileConfig(p_has_noise=0.5, p_gaussian=0.5, gaussian_std_relative=0.15)
EXPECTED = {
    "family.npy": "2f3316e4cd3a50dead5a521743b59849807e20c07e3db82249dd8df675f9daf9",
    "additional.npy": "edc71f45dcf138bc0076718c699785f53efb7f67d460c0bdaf2b413e22e089c2",
    "split.json": "6c06a7974e4b24190c48e4e5594258a701ef4b7d5a6fbe4a7c026f69c02b1033",
}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def draw(i):
    seed = 202611180000 + int(i)
    t, _, x, meta = generate_demo_signal(
        0.0,
        4 * np.pi,
        N / (4 * np.pi),
        CONFIG,
        np.random.default_rng(seed),
        seed=seed,
        signal_id=f"signal_{i:05d}",
        index=int(i),
    )
    assert np.allclose(t[:N], np.arange(N) * (4 * np.pi / N), atol=1e-11, rtol=0)
    key = meta["noise_profile"]["noise_type"] + "_" + meta["amplitude_spline_type"]
    return x[:N].astype("f"), key


def partition(strata):
    rng = np.random.default_rng(2026111801)
    quotas = {k: int(len(v) * 0.8) for k, v in strata.items()}
    for k in sorted(
        strata, key=lambda k: len(strata[k]) * 0.8 - quotas[k], reverse=True
    )[: 8192 - sum(quotas.values())]:
        quotas[k] += 1
    train, val = [], []
    for k, indices in sorted(strata.items()):
        ix = rng.permutation(indices).tolist()
        train.extend(ix[: quotas[k]])
        val.extend(ix[quotas[k] :])
    rng.shuffle(train)
    rng.shuffle(val)
    assert len(train) == 8192 and len(val) == 2048 and not set(train) & set(val)
    return {"training": train, "validation": val}


def generate():
    DIR.mkdir(parents=True, exist_ok=True)
    for name, start, n in [("additional.npy", 50000, 1024), ("family.npy", 0, 10240)]:
        target = DIR / name
        if target.exists() and (start or (DIR / "split.json").exists()):
            continue
        tmp = target.with_suffix(".partial")
        a = np.lib.format.open_memmap(tmp, mode="w+", dtype="<f4", shape=(n, N))
        strata = {}
        for j in range(n):
            a[j], key = draw(start + j)
            strata.setdefault(key, []).append(j)
            if (j + 1) % 512 == 0:
                print(name, j + 1, "/", n, flush=True)
        assert np.isfinite(a).all()
        a.flush()
        del a
        if not start:
            (DIR / "split.json").write_bytes(
                (json.dumps(partition(strata), indent=2) + "\n").encode()
            )
        tmp.replace(target)
    check()


def check():
    for name, expected in EXPECTED.items():
        actual = digest(DIR / name)
        print(name, actual)
        if actual != expected:
            raise ValueError(
                f"Check the numerical environment and the integrity of {name}. See docs/reproduction.md."
            )


def load():
    return (
        np.load(DIR / "family.npy", mmap_mode="r"),
        json.loads((DIR / "split.json").read_text()),
        EXPECTED,
    )


def additional():
    return np.load(DIR / "additional.npy", mmap_mode="r")


if __name__ == "__main__":
    generate()
