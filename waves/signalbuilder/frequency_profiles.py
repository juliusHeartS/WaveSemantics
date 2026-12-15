"""Frequency profile generators for non-uniform temporal signals.

This module generates low and high frequency bands across non-uniform
temporal segments.
"""

from typing import List, Literal, Tuple

import numpy as np

VariationType = Literal["low", "high", "no_change"]


def generate_non_uniform_high_low_frequency_points(
    x0: float,
    x1: float,
    high_freq_min: float = 20.0,
    high_freq_max: float = 100.0,
    low_freq_min: float = 1.0,
    low_freq_max: float = 5.0,
    p_start_high: float = 0.04,
    p_transition_to_high: float = 0.07,
    rng: np.random.Generator | None = None,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], List[VariationType]]:
    """Generate non-uniform low/high frequency reference points.

    The profile contains long low-frequency segments with occasional
    high-frequency bursts.
    """
    if rng is None:
        rng = np.random.default_rng()

    high_frequency = np.sort(rng.uniform(high_freq_min, high_freq_max, 10))
    low_frequency = np.sort(rng.uniform(low_freq_min, low_freq_max, 10))

    num_points = int(rng.integers(2, 12))
    tdom = np.zeros(num_points + 2)
    tdom[-1] = 1.0
    tdom[1:-1] = np.sort(rng.random(num_points))
    partition = x0 + (x1 - x0) * tdom

    points: List[Tuple[float, float]] = []
    variation_type: List[VariationType] = []

    current_variation: VariationType = rng.choice(
        ["low", "high"], p=[1.0 - p_start_high, p_start_high]
    )  # type: ignore
    # The sampled points define the frequency trajectory used by the phase
    # calculation. A no-change state retains the current regime value.
    y = float(rng.choice(low_frequency))

    for i in range(num_points + 2):
        x = partition[i]

        if i == 0:
            if current_variation == "low":
                y = float(rng.choice(low_frequency))
                variation_type.append("low")
            else:
                y = float(rng.choice(high_frequency))
                variation_type.append("high")
        else:
            if variation_type[-1] == "high":
                current_variation = rng.choice(["low", "no_change"], p=[0.95, 0.05])  # type: ignore
            else:
                current_variation = rng.choice(
                    ["low", "high", "no_change"],
                    p=[0.20, p_transition_to_high, 0.80 - p_transition_to_high],
                )  # type: ignore

            if current_variation == "low":
                y = float(rng.choice(low_frequency))
                variation_type.append("low")
            elif current_variation == "high":
                y = float(rng.choice(high_frequency))
                variation_type.append("high")
            else:
                # Preserve the current frequency and expose the explicit
                # ``no_change`` category described by the metadata schema.
                variation_type.append("no_change")

        points.append((x, y))

    # Store high-band targets at the same time anchors as the frequency
    # trajectory and use zero outside high-frequency anchors.
    high_freq_points = [
        (x, y if label == "high" else 0.0)
        for (x, y), label in zip(points, variation_type)
    ]
    return points, high_freq_points, variation_type
