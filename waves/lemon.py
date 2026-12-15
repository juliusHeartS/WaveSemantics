"""Extract O2 in microvolts from the public raw MPI-LEMON recording archives."""

import argparse
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT, WORK, N
from .assets import fetch
from .data import digest

FS = 2500
OPEN = WORK / "eeg/open"
DIR = WORK / "eeg/closed"
CACHE = WORK / "eeg/o2"
INDEX = json.loads((ROOT / "config/lemon.json").read_text())
URL = "https://fcp-indi.s3.amazonaws.com/data/Projects/INDI/MPI-LEMON/Compressed_tar/EEG_MPILMBB_LEMON/EEG_Raw_BIDS_ID"


def write(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2) + "\n")


def table(phase="closed"):
    return pd.DataFrame(
        [
            (r["role"], key, t, i)
            for key, r in INDEX.items()
            for i, t in enumerate(r[phase])
        ],
        columns=["rol", "persona", "inicio", "row"],
    )


def manifest():
    return table("open")


def waves(rows, phase="closed"):
    data = np.empty((len(rows), N), "f")
    rows = rows.reset_index(drop=True)
    for who, ix in rows.groupby("persona", sort=False).groups.items():
        data[ix] = np.load(CACHE / f"{who}-{phase}.npy", allow_pickle=False)[
            rows.loc[ix, "row"].to_numpy()
        ]
    return data


def open_waves(rows):
    return waves(rows, "open")


def extract(who, file):
    r = INDEX[who]
    if file.stat().st_size != r["size"] or digest(file) != r["sha256"]:
        raise ValueError(f"Incorrect EEG file for {who}")
    o2 = np.memmap(file, dtype="<i2", mode="r").reshape(-1, r["channels"])[:, r["o2"]]
    for phase in ("open", "closed"):
        x = np.stack([o2[start : start + N] for start in r[phase]]).astype(
            "f"
        ) * np.float32(r["gain"])
        assert x.shape == (len(r[phase]), N) and np.isfinite(x).all()
        target = CACHE / f"{who}-{phase}.npy"
        tmp = target.with_suffix(".part")
        with tmp.open("wb") as out:
            np.save(out, x)
        tmp.replace(target)


def prepare(who, root=None):
    r = INDEX[who]
    CACHE.mkdir(parents=True, exist_ok=True)
    if all((CACHE / f"{who}-{phase}.npy").exists() for phase in ("open", "closed")):
        return
    name = who + ".eeg"
    if root:
        file = next(Path(root).rglob(name), None)
        if file is None:
            raise FileNotFoundError(name)
        return extract(who, file)
    archive = CACHE / (who + ".tar.gz")
    if not archive.exists():
        part = archive.with_suffix(".part")
        fetch(f"{URL}/{who}.tar.gz", part)
        part.replace(archive)
    with (
        tempfile.TemporaryDirectory(dir=CACHE) as tmp,
        tarfile.open(archive, "r:gz") as tar,
    ):
        matches = [
            m
            for m in tar
            if m.isfile() and Path(m.name).name == name and m.size == r["size"]
        ]
        if len(matches) != 1:
            raise ValueError(f"Check the source file {archive}")
        file = Path(tmp) / name
        with tar.extractfile(matches[0]) as src, file.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        extract(who, file)
    archive.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, help="Directory containing extracted BrainVision files"
    )
    p.add_argument(
        "--roles",
        default="ABEH",
        help="A for the fit bank, B for development, E and H for evaluation",
    )
    p.add_argument(
        "--limit", type=int, help="Restrict to the first records for a download test"
    )
    args = p.parse_args()
    files = [k for k, r in INDEX.items() if r["role"] in args.roles][: args.limit]
    for i, who in enumerate(files, 1):
        prepare(who, args.source)
        print(i, len(files), who, flush=True)
