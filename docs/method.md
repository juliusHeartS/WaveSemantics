# From a signal family to a conditional generator

## Observations and hypotheses

Let $E$ denote the observed family, $T>0$ the record duration and $x_i=f(iT/N)$ its native samples. For uniform sampling, $y=D_K x$ with $(D_K x)_j=x_{jN/K}$. The experiments use $N=5000$ and six integer strides. The time index and amplitude at each observation are known.

A generator draws $g_j=G_E(y,K,u_j)$ subject to $D_Kg_j=y$. The conditional law can admit several continuations. An empirical relation has predictive value here when it helps anticipate an observable feature of the high-resolution waveform on separate records. We use the term *wave semantics* in that operational sense. A match of global power alone leaves timing and phase undetermined.

The observation Nyquist frequency is $K/(2T)$. A frequency above it can fold onto a lower observed frequency. Family statistics can help choose among possible continuations. They cannot establish uniqueness from the observation grid alone.

## Implementation map

| Operation | What is estimated or constrained | Source |
| --- | --- | --- |
| Family associations | Supported Morlet maxima, simultaneous activity, persistence and order | [episodes](../waves/episodes.py) |
| Observation geometry | Native and sampled frames, complex alias classes and physical scale | [frames](../waves/frames.py) |
| Spectral branch | Local spectra and complex synthesis with attention and a trainable superlet memory | [spectral](../waves/spectral.py), [superlet](../waves/superlet.py), [blocks](../waves/blocks.py) |
| Temporal constraints | Robustness of predicates on multiscale power traces and the energy score | [logic](../waves/logic.py), [fit logic](../waves/fit_logic.py) |
| Conditional carrier | Tree partitions, complex transfer coefficients, conditional residuals and transition probabilities | [conditional](../waves/conditional.py), [innovation](../waves/innovation.py), [transition](../waves/transition.py), [carrier](../waves/carrier.py) |
| Frequency trajectory | Multiscale context, sampled ridge features, local zone probabilities and coupled quantiles | [zoom](../waves/zoom.py), [ridges](../waves/ridges.py), [relation](../waves/relation.py), [zones](../waves/zones.py) |
| Complete draws | Eight candidates, observation checks, spectral and learned ranking | [inference](../waves/inference.py), [ranking](../waves/ranking.py) |
| EEG adaptation | Superlet features, self-attention, local convolution, temporal rules and conditional complex synthesis | [EEG model](../waves/eeg_model.py), [EEG rules](../waves/eeg_rules.py), [adaptation](../waves/fit_eeg.py) |
| Comparison | Observation-preserving Conformer, interpolation and paired event measurements | [Conformer](../waves/conformer.py), [synthetic metrics](../waves/metrics.py), [EEG metrics](../waves/eeg_metrics.py) |

The synthetic carrier combines the branches according to K. The learned trajectory model operates on 250 sites and 19 overlapping context blocks. One stratified quantile is shared over the sites within each draw. A trajectory assigned entirely to the lowest zone uses its corresponding carrier draw. This coupling is a modelling choice. The order intervention permutes internal blocks and restores their time positions before decoding to measure the contribution of temporal order.

## Choosing a complete draw

Let $A(x)$ be the single-sided Fourier amplitude and $a_0$ the median of the positive non-DC amplitudes in the appropriate training bank. The representation is $s(x)=\log(1+A(x)/a_0)$, component by component. For a finite bank $B$ the distance is

$$d(g,B)=\min_{b\in B}\|s(g)-s(b)\|_2.$$

- **Global Fourier** ranks the eight complete draws by distance to the training records. This is the main comparison on the 1,024 additional synthetic waves.
- **Local then global** builds a separate training bank of 500-point windows with stride 250. For each draw, calculate the minimum for each of its 19 windows. Retain the four draws with the smallest sums of squared minima. Use the global distance to choose one complete draw from these four. This is the synthetic validation and EEG protocol.
- **Learned ranking** scores local features at K=250 and 500, adds neighbours at K=625, 1000 and 1250, and uses global Fourier ranking at K=2500. A tie in score is broken by global distance. See [the additional-sample evaluation](../waves/evaluate.py).

The references for ranking come from training. The high-resolution target of the input under evaluation enters only after the choice. Panel selection and time intervals are fixed by the example functions. No candidate splicing or waveform averaging occurs.

## What the tests measure

The synthetic time grid provides 25 disjoint 40 ms intervals. A local joint match requires a dominant peak within one 25 Hz bin and a power ratio in [0.5, 2] over the original peak neighbourhood. A fast sequence requires three consecutive concentrated reference peaks at or above 300 Hz. The stricter order test instead uses a grid-specific threshold above the observation Nyquist frequency. Keep the denominators separate. [Statistics](../waves/statistics.py) resamples complete waves to account for dependence among windows.

For EEG, 500 samples span 200 ms. [The high-band comparison](../waves/evaluate_eeg.py) uses frequencies above K/4 Hz, normalised real cross-spectral alignment and log-power ratios. The shape correlation excludes the observed samples. The application uses separately fitted parameters. Same-family spectral agreement and agreement with a particular recording are measured separately.
