"""Check the timing and spectral criteria without downloading EEG recordings."""

import unittest

import numpy as np

from waves.eeg_episodes import episodes, pairs, score
from waves.eeg_metrics import FREQ, VALID


class EpisodeTiming(unittest.TestCase):
    def test_support_and_minimum_duration(self):
        valid = np.ones(16, dtype=bool)
        mask = np.zeros_like(valid)
        mask[:3] = mask[4:6] = mask[7:10] = mask[-3:] = True
        self.assertEqual(episodes(mask, valid), [(7, 10)])

    def test_matching_is_ordered_and_one_to_one(self):
        self.assertEqual(pairs([(4, 10)], [(2, 8)]), ((0, 0),))
        self.assertEqual(pairs([(4, 7)], [(2, 5)]), ())
        self.assertEqual(pairs([(4, 10)], [(2, 8), (4, 10)]), ((0, 1),))
        self.assertEqual(pairs([(4, 10), (11, 14)], [(4, 10)]), ((0, 0),))

    def test_timing_alone_is_not_a_joint_match(self):
        ref = np.zeros_like(VALID, dtype=float)
        i = np.flatnonzero(FREQ > 625 / 4)[0]
        ref[i, 40] = 1
        event = [(39, 42)]
        for pred, expected in [(ref, 1), (ref * 0.5, 0), (np.roll(ref, 2, axis=0), 0)]:
            counts, _ = score(ref, pred, event, event, 625)
            self.assertEqual(counts, (1, 1, 1, expected))
