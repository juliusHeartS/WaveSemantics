# From a signal family to a conditional generator

## Observations and hypotheses

Let $E$ denote the observed family, $T>0$ the record duration and $x_i=f(iT/N)$ its native samples. For uniform sampling, $y=D_K x$ with $(D_K x)_j=x_{jN/K}$. The experiments use $N=5000$ and six integer strides. The time index and amplitude at each observation are known.

A generator draws $g_j=G_E(y,K,u_j)$ subject to $D_Kg_j=y$. The conditional law can admit several continuations. An empirical relation has predictive value here when it helps anticipate an observable feature of the high-resolution waveform on separate records. We use the term *wave semantics* in that operational sense. A match of global power alone leaves timing and phase undetermined.

The observation Nyquist frequency is $K/(2T)$. A frequency above it can fold onto a lower observed frequency. Family statistics can help choose among possible continuations. They cannot establish uniqueness from the observation grid alone.

## Generate from observations

The synthetic input is a float32 array with shape (batch, K). This example uses the first test batch. The model receives only the K samples at known positions. Install the common and 625 packages and prepare the synthetic family first.

    import numpy as np
    from waves.data import additional
    from waves.inference import Synthetic

    k = 625
    y = additional()[:16, ::5000 // k].copy()
    result = Synthetic(k)(y, seed=520400 + k, policy="fourier")
    assert result["draws"].shape == (16, 8, 5000)
    assert np.array_equal(result["selected"][:, ::5000 // k], y)
    assert np.array_equal(result["conformer"][:, ::5000 // k], y)
    print(result["candidate"])  # one-based index for each signal

Use `policy="local_global"` for the synthetic validation protocol. The cohort of training references remains fixed when a new input is passed to the model. Inputs from a different signal family require their own fitted parameters and spectral references.

## Implementation map

| Operation | What is estimated or constrained | Source |
| --- | --- | --- |
| Family associations | Supported Morlet maxima, simultaneous activity, persistence and order | [episodes](../waves/episodes.py) |
| Observation geometry | Native and sampled frames, complex alias classes and physical scale | [frames](../waves/frames.py) |
| Feature preparation during fitting | Local spectra and complex synthesis with attention and a trainable superlet memory | [spectral](../waves/spectral.py), [superlet](../waves/superlet.py), [blocks](../waves/blocks.py) |
| Temporal constraints during fitting | Robustness of predicates on multiscale power traces and the energy score | [logic](../waves/logic.py), [fit logic](../waves/fit_logic.py) |
| Conditional carrier | Tree partitions, complex transfer coefficients, conditional residuals and transition probabilities | [conditional](../waves/conditional.py), [innovation](../waves/innovation.py), [transition](../waves/transition.py), [carrier](../waves/carrier.py) |
| Frequency trajectory | Multiscale context, sampled ridge features, local zone probabilities and coupled quantiles | [zoom](../waves/zoom.py), [ridges](../waves/ridges.py), [relation](../waves/relation.py), [zones](../waves/zones.py) |
| Temporal Transformer | Two self-attention blocks with four heads each, local convolution and a frequency-zone readout | [Transformer](../waves/transformer.py), [optional fitting](../waves/fit_transformer.py) |
| Complete draws | Eight candidates, observation checks and training-set spectral ranking | [inference](../waves/inference.py), [ranking](../waves/ranking.py), [distance calculation](../waves/trajectory_metrics.py) |
| EEG adaptation | Superlet features, self-attention, local convolution, temporal rules and conditional complex synthesis | [EEG model](../waves/eeg_model.py), [EEG rules](../waves/eeg_rules.py), [adaptation](../waves/fit_eeg.py) |
| Comparison | Observation-preserving Conformer and paired event measurements | [Conformer](../waves/conformer.py), [synthetic metrics](../waves/metrics.py), [EEG metrics](../waves/eeg_metrics.py) |

The frozen encoder maps the observed signal and its ridge features to 250 local states. Overlapping windows pool these into 19 vectors of width 64. Learned positions and two Transformer blocks model interactions between intervals. Each block uses four 16-dimensional attention heads, a depthwise temporal convolution and a feed-forward network. The readout combines contextual states projected back to the sites with local features. Only the frequency zones admissible for the current sampling stride enter synthesis.

A shared quantile couples the zone probabilities within a draw. The decoder preserves every measurement. A trajectory entirely in the lowest zone uses the corresponding draw from the conditional carrier. The synthetic generator and the Conformer receive identical observed samples. Reference features of the target enter evaluation only after choosing the waveform.

## Choosing a complete draw

Let $A(x)$ be the single-sided Fourier amplitude and $a_0$ the median of the positive non-DC amplitudes in the appropriate training bank. The representation is $s(x)=\log(1+A(x)/a_0)$, component by component. For a finite bank $B$ the distance is

$$d(g,B)=\min_{b\in B}\|s(g)-s(b)\|_2.$$

- **Global Fourier** ranks the eight complete draws by distance to the training records. This is the main comparison on the 1,024 additional synthetic waves.
- **Local then global** builds a separate training bank of 500-point windows with stride 250. For each draw, calculate the minimum for each of its 19 windows. Retain the four draws with the smallest sums of squared minima. Use the global distance to choose one complete draw from these four. This is the synthetic validation and EEG protocol.
