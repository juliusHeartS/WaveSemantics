"""Install fitted parameters from the release using the pinned file inventory."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from . import ROOT, WORK
from .data import digest

INVENTORY = json.loads((ROOT / "config/assets.json").read_text())
URL = "https://github.com/juliusHeartS/WaveSemantics/releases/download/v1.0.0"


def fetch(url, destination):
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "4",
            "--continue-at",
            "-",
            "--output",
            str(destination),
            url,
        ],
        check=True,
    )


def verify(group):
    return all(
        (WORK / p).is_file() and digest(WORK / p) == sha
        for p, sha in INVENTORY[group]["files"].items()
    )


def install(group):
    group = str(group)
    spec = INVENTORY[group]
    if verify(group):
        return
    for p, sha in spec["files"].items():
        if (WORK / p).exists() and digest(WORK / p) != sha:
            raise FileExistsError(
                f"{p} differs. Choose a fresh WAVE_HOME for the release."
            )
    WORK.mkdir(parents=True, exist_ok=True)
    local = os.getenv("WAVE_ASSET_DIR")
    archive = Path(local or WORK) / spec["archive"]
    if not local and (not archive.exists() or archive.stat().st_size < spec["bytes"]):
        fetch(f"{URL}/{archive.name}", archive)
    if digest(archive) != spec["sha256"]:
        raise ValueError(f"Checksum mismatch: {archive}")
    with tempfile.TemporaryDirectory(dir=WORK) as tmp, zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(spec["files"]):
            raise ValueError("Unexpected archive members")
        for p, sha in spec["files"].items():
            if not (WORK / p).resolve().is_relative_to(WORK):
                raise ValueError(p)
            with z.open(p) as src, (Path(tmp) / "buffer").open("wb") as dst:
                shutil.copyfileobj(src, dst)
            buf = Path(tmp) / "buffer"
            if digest(buf) != sha:
                raise ValueError(p)
            (WORK / p).parent.mkdir(exist_ok=True, parents=True)
            buf.replace(WORK / p)
    if not local:
        archive.unlink()
    if not verify(group):
        raise ValueError(group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=list(INVENTORY) + ["all"])
    args = parser.parse_args()
    for g in INVENTORY if "all" in args.groups else args.groups:
        install(g)
        print(g, "verified", flush=True)
