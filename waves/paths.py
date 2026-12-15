"""Keep generated data, fit records and parameters outside the source tree."""

import json

from . import WORK
from .data import load as read

HERE = WORK / "carrier"


def load():
    x, p, h = read()
    return (
        x,
        p,
        dict(native_sha256=h["family.npy"], partitions_sha256=h["split.json"]),
    )


def save(path, data):
    p = HERE / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2))


def log(stage, **data):
    print(stage, data, flush=True)
