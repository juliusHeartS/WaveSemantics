"""Fit a new set of parameters in a separate working directory."""

import argparse
import json

from . import KS, ROOT, WORK
from .data import check


def configure():
    for path, value in json.loads((ROOT / "config/fit.json").read_text()).items():
        p = WORK / path
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(json.dumps(value, indent=2) + "\n")
    for d in (
        "carrier/models",
        "carrier/results",
        "paths/results",
        "paths/multik/modelo",
        "paths/multik/results",
        "paths/context/results",
    ):
        (WORK / d).mkdir(parents=True, exist_ok=True)


def synthetic():
    import joblib

    from . import (
        conditional,
        conformer,
        continuation,
        fit_logic,
        fit_spectrum,
        innovation,
        relation,
        ridges,
        transition,
        zones,
        zoom,
    )
    from .frames import OUT, partitions

    if any((WORK / d).exists() for d in ("paths", "carrier")):
        raise FileExistsError("Choose an unused WAVE_HOME with synthetic records only.")
    check()
    configure()
    conformer.train()
    fit_spectrum.train()
    fit_logic.rules()
    fit_logic.refine()
    continuation.train("sinteticos")
    w, fit, _, _ = partitions()
    for k in KS:
        model = conditional.Traductor(k).ajustar(w, fit)
        joblib.dump(vars(model), OUT / "models" / f"K{k}.joblib", compress=2)
        innovation.fit_residual(k)
        transition.train(k)
    for k in (*KS, 5000):
        ridges.build(k)
    zoom.fit()
    relation.entrenar()
    for k in KS:
        if k != 250:
            zones.train(k)
        zones.preparar_selector(k)


def eeg():
    from . import eeg_model, eeg_rules, fit_eeg
    from .lemon import CACHE, DIR, INDEX, OPEN

    if list((WORK / "eeg").rglob("*.pt")):
        raise FileExistsError(
            "Choose a separate EEG workspace without fitted EEG parameters."
        )
    if not (WORK / "carrier/models/conformer.pt").exists():
        raise FileNotFoundError("Prepare the synthetic Conformer first.")
    for person, row in INDEX.items():
        if row["role"] in ("A", "B"):
            for phase in ("open", "closed"):
                p = CACHE / f"{person}-{phase}.npy"
                if not p.is_file():
                    raise FileNotFoundError(p)
    OPEN.mkdir(exist_ok=True, parents=True)
    (DIR / "pesos").mkdir(exist_ok=True, parents=True)
    eeg_model.fit()
    eeg_rules.fit()
    fit_eeg.training("generador")
    fit_eeg.training("conformer")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("synthetic", "eeg"))
    p.add_argument(
        "--fit",
        required=True,
        action="store_true",
        help="Start optimisation in a clean WAVE_HOME",
    )
    args = p.parse_args()
    if WORK == ROOT / "work":
        p.error("Set WAVE_HOME to a separate experiment directory first.")
    (synthetic if args.family == "synthetic" else eeg)()
