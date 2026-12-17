"""Offline checks for the active six-grid inference path."""

import unittest
import torch
import numpy as np
from waves import KS
from waves.inference import Synthetic
from waves.relation import Relacion
from waves.transformer import CHECKPOINTS, Trayectoria, checkpoint
from waves.trajectory import REFERENCE
from waves.assets import INVENTORY
from waves.trajectory_metrics import Minimo
from waves.ranking import Reference


class TransformerRelease(unittest.TestCase):
    def test_grid_checkpoints(self):
        self.assertEqual(Synthetic.__module__, "waves.transformer")
        self.assertEqual(set(CHECKPOINTS), set(map(str, KS)))
        for k in KS:
            with self.subTest(k=k):
                model = Trayectoria(Relacion(), True).eval()
                model.load_state_dict(checkpoint(k)["state"], strict=True)
                self.assertTrue(all(block.attention for block in model.layers))
                self.assertEqual(tuple(model.pos.shape), (1, 19, 64))
                self.assertEqual(
                    sum(p.numel() for p in model.parameters()),
                    CHECKPOINTS[str(k)]["parameters"],
                )
                with torch.no_grad():
                    signals = model(
                        torch.zeros(1, 64, 250),
                        torch.zeros(1, 64, 19),
                        torch.zeros(1, 21, 250),
                    )
                self.assertEqual(tuple(signals[0].shape), (1, 20, 250))
                self.assertTrue(all(torch.isfinite(v).all() for v in signals))
                for split, n in (("test", 1024), ("val", 2048)):
                    self.assertEqual(set(REFERENCE[split][str(k)]), {"16", str(n)})

    def test_search(self):
        rng = np.random.default_rng(128)
        training = rng.normal(size=(8, 5000))
        draws = rng.normal(size=(2, 8, 5000))
        draws[:, 2] = training[3]
        bank = Reference(training, 5000, False)
        distances = Minimo(bank.whole, "cpu").distances(draws)
        np.testing.assert_allclose(
            distances, bank.rank(draws)["global_distance"], atol=1e-10
        )
        np.testing.assert_array_equal(distances.argmin(1), [2, 2])

    def test_inventory(self):
        self.assertEqual(
            set(INVENTORY["common"]["files"]), {"carrier/models/conformer.pt"}
        )
        self.assertEqual(
            set(INVENTORY["eeg"]["files"]),
            {"eeg/closed/pesos/generador.pt", "eeg/closed/pesos/conformer.pt"},
        )
        for k in KS:
            expected = {
                f"paths/features/encoder_{k}.pt",
                f"paths/features/transitions_{k}.npz",
                f"paths/models/K{k}.joblib",
                f"paths/models/innovacion_{k}.joblib",
                f"paths/models/politica_{k}.json",
                f"paths/models/secuencia_{k}.json",
            }
            if k == 250:
                expected.add("paths/context/modelo/sintesis.json")
            self.assertEqual(set(INVENTORY[str(k)]["files"]), expected)


if __name__ == "__main__":
    unittest.main()
