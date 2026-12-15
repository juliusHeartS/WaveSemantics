"""Check the numerical outputs against the study's aggregate reference values."""

import argparse
import json

import numpy as np
import pandas as pd

from . import ROOT, WORK

EXPECTED = json.loads((ROOT / "config/expected.json").read_text())
RESULTS = WORK / "results"


def compare(actual, fields, reference, tol=1e-9):
    for field, value in zip(fields, reference, strict=True):
        if value is None:
            if not pd.isna(actual[field]):
                raise AssertionError(field)
        else:
            np.testing.assert_allclose(
                actual[field], value, rtol=0, atol=tol, err_msg=field
            )


def verify(track):
    if track == "synthetic":
        scores = pd.read_csv(RESULTS / "test.csv").set_index("K")
        for k, *values in EXPECTED["synthetic"]:
            compare(
                scores.loc[k],
                ["opportunities", "G", "C", "I", "phase", "false", "best_single"],
                values,
                0,
            )
        for k, joint, phase, extra, delta in EXPECTED["policy"]:
            table = pd.read_csv(RESULTS / f"test_{k}.csv")
            np.testing.assert_array_equal(
                table[["policy_joint", "policy_phase", "policy_false"]].sum().values,
                [joint, phase, extra],
            )
            actual = (table.policy_index != table.global_index).sum()
            if actual != delta:
                raise AssertionError(
                    f"K={k}: {actual} changed choices, expected {delta}. Check dependency versions."
                )
        order = pd.read_csv(RESULTS / "independent.csv").set_index(["K", "ms"])
        for k, ms, *values in EXPECTED["order"]:
            compare(order.loc[k, ms], ["n", "correct", "shuffle"], values, 1e-6)
    elif track == "conditional":
        table = pd.read_csv(RESULTS / "conditional_results.csv").set_index("K")
        for k, *values in EXPECTED["conditional"]:
            compare(table.loc[k], ["events", "local", "adjacent", "distant"], values)
    elif track == "discovery":
        df = pd.read_csv(RESULTS / "discovery.csv")
        assert len(df) == 6 and df.supported.sum() == 2
        df = df.set_index(["relation", "band"])
        for band, values in [
            ("15-25", [355, 219, 1693, 125]),
            ("39-61", [800, 585, 1248, 235]),
        ]:
            row = df.loc["Persistence", band]
            assert row.supported
            compare(row, ["active", "both", "inactive", "later_only"], values)
    elif track == "eeg":
        scores = pd.read_csv(RESULTS / "eeg.csv").set_index(["K", "metric"])
        for k, key, *values in EXPECTED["eeg"]:
            compare(
                scores.loc[k, key],
                ["generator", "conformer", "participants"],
                values,
                tol=1e-5,
            )
    elif track == "validation":
        scores = pd.read_csv(RESULTS / "validation.csv").set_index(["K", "method"])
        for k, key, *values in EXPECTED["validation"]:
            compare(
                scores.loc[k, key],
                ["fast_count", "fast_joint", "aligned", "extra"],
                values,
                0,
            )
    else:
        raise ValueError(track)
    print(track, "verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "tracks",
        nargs="+",
        choices=["discovery", "synthetic", "conditional", "validation", "eeg"],
    )
    for item in p.parse_args().tracks:
        verify(item)
