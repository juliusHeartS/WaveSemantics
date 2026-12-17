import importlib
import pkgutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import waves
from waves import KS, N
from waves.assets import INVENTORY, install
from waves.data import partition
from waves.inference import observations
from waves.lemon import table
from waves.metrics import metricas
from waves.ranking import Reference


class Contract(unittest.TestCase):
    def test_imports(self):
        for part in pkgutil.iter_modules(waves.__path__):
            importlib.import_module("waves." + part.name)

    def test_family(self):
        split = partition({"a": list(range(10240))})
        self.assertEqual(len(split["training"]), 8192)
        self.assertEqual(len(set(split["training"]) | set(split["validation"])), 10240)

    def test_positions(self):
        x = np.linspace(-1, 1, N, dtype=np.float32)
        for k in KS:
            self.assertEqual(observations(x[:: N // k]).shape, (1, k))
        with self.assertRaises(ValueError):
            observations(x[:251])

    def test_heldout(self):
        groups = []
        for phase in ("closed", "open"):
            a = table(phase)
            self.assertTrue(a.groupby("persona").rol.nunique().eq(1).all())
            groups.append(
                (
                    set(a.query("rol in ['A','B']").persona),
                    set(a.query("rol in ['E','H']").persona),
                )
            )
        self.assertEqual(len(groups[0][1]), 50)
        self.assertFalse(groups[0][1] & (groups[0][0] | groups[1][0]))

    def test_selection(self):
        ref = np.random.default_rng(3).normal(size=(3, N))
        g = np.random.default_rng(5).normal(size=(1, 8, N))
        g[0, 5] = ref[1]
        scores = Reference(ref, 5000).rank(g)
        self.assertEqual(scores["fourier"][0], 5)
        self.assertEqual(scores["local_global"][0], 5)
        self.assertEqual(scores["local_distance"].shape, (1, 8, 19))
        self.assertTrue(metricas(ref, ref[:, None])["both"].all())

    def test_release(self):
        self.assertEqual(set(INVENTORY), {"common", "eeg", *map(str, KS)})
        for spec in INVENTORY.values():
            self.assertEqual(len(spec["sha256"]), 64)
            for path in spec["files"]:
                self.assertFalse(Path(path).is_absolute() or ".." in Path(path).parts)
        with (
            TemporaryDirectory() as d,
            patch("waves.assets.WORK", Path(d)),
            patch.dict("os.environ", {"WAVE_ASSET_DIR": d}),
        ):
            (Path(d) / INVENTORY["eeg"]["archive"]).write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                install("eeg")


if __name__ == "__main__":
    unittest.main()
