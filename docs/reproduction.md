# Reproduction guide

Run commands from the checkout root using Python 3.13 and the environment in [requirements.txt](../requirements.txt). The reference environment used Python 3.13.3 on Apple silicon. Evaluation uses the CPU and, when available, MPS for distance screening. The final distances are recomputed in float64. Use a writable location for `WAVE_HOME`. The default is `work/` under the repository root.

For the complete result map, including the supplementary controls and transition analysis, see [Reproducing the study](replication.md). The commands below use fixed weights through Section 6. Fitting in Section 7 is optional.

## 1. Obtain the fitted coefficients

    python -m waves.assets all

The [release](https://github.com/juliusHeartS/WaveSemantics/releases/tag/v1.0.0) contains eight archives. The [installer](../waves/assets.py) verifies both the archive and every extracted file against the [SHA-256 inventory](../config/assets.json). It stops on an unexpected file digest. Only load trusted parameter files. The six temporal Transformer checkpoints are included in the Git checkout.

| Package | Used for |
| --- | --- |
| synthetic-conformer.zip | Observation-preserving synthetic comparator for all six grids |
| synthetic-K.zip, one per K | Frozen local encoder, conditional complex gains and innovations, transition distributions and grid settings |
| eeg-closed.zip | Generator and Conformer fitted to eyes-closed O2 |

For a single grid run `python -m waves.assets common 625`. For offline installation set `WAVE_ASSET_DIR` to the directory containing the downloaded archives. For the EEG application only, use `python -m waves.assets eeg`.

## 2. Family discovery

    python -m waves.episodes
    python -m waves.verify discovery

[episodes.py](../waves/episodes.py) builds the discovery family separately, estimates Morlet ridges, searches training data for associations and evaluates the six retained hypotheses using held-out waves. Inspect results/discovery.csv and results/persistence.csv under WAVE_HOME. The active and inactive columns count complete waves. For an order test the two directions share the same opportunities.

## 3. Synthetic evaluation

    python -m waves.data
    python -m waves.statistics
    python -m waves.verify conditional
    python -m waves.trajectory

The first command creates the synthetic arrays on the half-open interval [0,1) s and verifies the partition and the waveforms. The 8,192 training records form the reference bank. The temporal fit uses 7,424 for optimisation and 768 for development. The conditional frequency calculation estimates probabilities from training and compares local, adjacent and distant observations on the test set. The last command checks 16 records from each evaluation split and grid, 192 inputs in total. It writes under `work/results/transformer/smoke/`.

For the complete numerical comparison use the following commands. The test and validation splits are reported separately.

    python -m waves.trajectory --full
    python -m waves.verify synthetic validation

| Split | Records | Choice among the eight direct outputs |
| --- | ---: | --- |
| test | 1,024 | Minimum whole-wave Fourier distance to the training bank |
| val | 2,048 | Retain four by local spectral distances, then select one by whole-wave distance |

For one grid use `python -m waves.trajectory --full --k 625`. To run a single partition add `--split test` or `--split val`. The equivalent full-partition commands are `python -m waves.evaluate` and `python -m waves.validation`. The batch size of 16, order of the inputs and draw stream are fixed in [trajectory.py](../waves/trajectory.py). The [numerical checks](../config/trajectory_checks.json) contain aggregate values and a checksum of the selected indices. A different numerical library can change near-ties.

## 4. Reading the output

Full runs write one CSV per split and K to `work/results/transformer/full/`. Each signal has one Conformer row (index 0) and one selected Transformer row (indices 1 through 8). The six-grid run also writes summaries and paired contrasts with simultaneous 95% intervals using 10,000 resamples of whole signals.

- `superlet`, `morlet` and `fourier` measure power overlap. `phase` measures weighted agreement and `corr` the centred waveform correlation.
- `ok` counts joint frequency and power matches in eligible 40 ms intervals. `ok3` requires the match in three consecutive intervals. Their denominators are `n_40` and `n_120`. An empty ratio indicates no eligible intervals.
- A reference peak must exceed the input Nyquist frequency by more than one 25 Hz bin and contain at least half the non-DC power within one bin on either side. A match requires a peak above input Nyquist within one bin of the reference and power in that reference band between half and twice the original.
- `fixed` uses the 300 Hz criterion. `false` counts excess high-frequency power in quiet intervals. See [metric definitions](../waves/trajectory_metrics.py).

## 5. MPI-LEMON

Read the [source and usage information](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON/downloads/download_EEG.html) before downloading. The program reads the public raw BrainVision archives from the FCP-INDI bucket. [lemon.json](../config/lemon.json) fixes public accession keys, file sizes, binary SHA-256 digests, O2 channel positions, physical scale and window starts. No EEG samples are included in Git.

    python -m waves.assets eeg
    python -m waves.lemon --limit 1
    python -m waves.lemon
    python -m waves.evaluate_eeg
    python -m waves.verify eeg
    python -m waves.figures eeg --k 625

The one-record check is optional. The 123 source binaries total approximately 40 GB before compression. Downloads are sequential. The extractor retains the required O2 windows locally and removes its own temporary archive after verifying and extracting each record. An existing raw archive tree can be used via `python -m waves.lemon --source /path/to/extracted/records`. The source directory must contain the sub-XXXXXX.eeg filenames from the raw collection. Files are read in place.

| Role | Participants | Windows per condition | Use |
| --- | ---: | ---: | --- |
| A | 37 | 2,368 | Fit and reference spectra |
| B | 36 | 288 | Development |
| E | 29 | 232 | Evaluation |
| H | 21 | 168 | Evaluation |

Each record spans [0,2) s sampled at 2500 Hz, with voltage in µV. For inference and evaluation alone, `--roles AEH` suffices. The 400 evaluation windows come from 50 participants outside A and B. [evaluate_eeg.py](../waves/evaluate_eeg.py) writes per-wave measurements and participant-level paired contrasts. In eeg.csv, banda_dB measures absolute high-band log-power error, alineacion_banda measures normalised real cross-spectral alignment, and forma measures correlation over unobserved positions. A lower error and higher alignment or correlation indicate better agreement.

### Episode timing in eyes-closed O2

After installing the EEG parameters and extracting roles A, E and H, run from the checkout root.

    python -m waves.eeg_episodes

The [episode analysis](../waves/eeg_episodes.py) computes the 80th percentile of normalised superlet amplitude above the input Nyquist frequency using the 2,368 training windows. Each grid has its own threshold. Scoring uses 20 ms steps. The detector evaluates the Conformer and the output selected from eight draws on the same 400 held-out windows. It does not influence selection.

Under `WAVE_HOME`, inspect the following files.

- `results/eeg_episodes.csv` contains the counts and selected indices for all six grids. The script checks its SHA-256 digest against S3/counts.csv.
- `results/eeg_episode_totals.csv` gives the pooled timing F1 in percent for Table 8. C denotes the Conformer and G the selected generator output. A joint match also recovers frequency and power at the reference peak.
- `figures/eeg_episodes.pdf` reproduces Figure 14. The displayed 2 ms grid is checked at the scoring times. Matplotlib 3.10.9 was used for the manuscript. Label spacing can differ under the pinned environment.

## 6. Figures

    python -m waves.figures synthetic --k 250 500 625 1000 1250 2500
    python -m waves.figures validation --k 625
    python -m waves.figures eeg --k 625

The PDFs in figures/transformer/ under WAVE_HOME show the complete wave, a 40 ms interval and matched superlet maps for the reference, Conformer and selected draw. The three example indices are 50012, 3324 and 78, respectively. The colour scale is shared within each figure. White vertical lines mark the interval and the cyan line marks the observation Nyquist frequency.

## 7. Optional fitting

Use a new working directory, distinct from the release files. Fitting is explicit. The synthetic stages run in dependency order. Development settings for the continuation, innovation, transition and quantile branches are in [fit.json](../config/fit.json).

    export WAVE_HOME="$PWD/work/new-fit"
    python -m waves.data
    python -m waves.train synthetic --fit
    python -m waves.fit_transformer --fit --output "$WAVE_HOME/temporal"
    python -m waves.lemon --roles AB
    python -m waves.train eeg --fit

The synthetic fitting commands first build the local feature extractors and initial readouts, then fit the two-block Transformer for 18 epochs. Only the locally fitted initialisation provides all the parameters for that step. To use a refit, keep the same `WAVE_HOME` and pass `weights=WORK / "temporal"` to `Synthetic`, importing `WORK` from `waves`. The released inference checkpoints stay unchanged. New fits can differ from the released estimates.

EEG fitting uses its own data and starts from the synthetic Conformer. Inference with the fitted eyes-closed models only requires the recordings for A, E and H. Use the [EEG notebook](../notebooks/03_EEG.ipynb) to inspect group assignments before requesting data.
