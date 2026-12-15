"""Random amplitude envelope generation."""
import numpy as np
from .splines import bounded_tension_spline_interpolator, zero_order_spline_interpolator


def generate_random_amplitude_envelope(
    t: np.ndarray,
    rng=None,
    p_tension_spline: float = 0.30,
    tau_values=(1, 3, 5, 8, 10, 12, 15, 20),
    amp_min: int = 3,
    amp_max: int = 16,
):
    """Generate a random amplitude envelope over `t` using a tension spline.

    This defines the SignalBuilder amplitude envelope model:
    - random amplitude scale in [3, 16] and a sinusoidal control pattern,
    - random phase in [0, pi],
    - 1 to 4 interior control points,
    - amplitude floor around 0.5,
    - tau sampled from the configured discrete set for smooth transitions,
    - 30% tension spline (smooth) vs. 70% step function (abrupt).
    """
    
    if rng is None:
        rng = np.random.default_rng()

    t = np.asarray(t, dtype=float)
    x0 = float(t[0])
    x1 = float(t[-1])

    amplitude = rng.uniform(amp_min, amp_max)
    frequency = (2 * rng.random() - 1.0) * rng.integers(1, 10)
    phase = rng.random() * np.pi

    num_points = int(rng.integers(1, 5))
    partition = np.linspace(x0, x1, num_points + 2)

    amp_knots = []
    amp_values = []
    for x in partition:
        y = amplitude * np.sin(frequency * (x - phase))
        y = abs(y)
        if y < 0.5:
            y = abs(amplitude * rng.uniform(0.5, 1.0))
        amp_knots.append(float(x))
        amp_values.append(float(y))

    amp_knots = np.asarray(amp_knots, dtype=float)
    amp_values = np.asarray(amp_values, dtype=float)

    use_tension = rng.random() < p_tension_spline
    if use_tension:
        tau = float(rng.choice(np.asarray(tau_values, dtype=float)))
        amp_spline = bounded_tension_spline_interpolator(amp_knots, amp_values, tau=tau)
        amp_envelope = amp_spline(t)
        spline_type = 'tension'
    else:
        points = list(zip(amp_knots, amp_values))
        amp_spline = zero_order_spline_interpolator(points)
        amp_envelope = amp_spline(t)
        tau = None
        spline_type = 'zero_order'

    return amp_envelope, amp_knots, amp_values, tau, spline_type
