# Reproduction guide

Run commands from the checkout root using Python 3.13 and the environment in [requirements.txt](../requirements.txt). The reference machine used Python 3.13.3 on Apple silicon. The commands use the CPU for evaluation. Training can use MPS for the trajectory models. Keep each experiment in a separate WAVE_HOME. The default is the ignored directory work.

## 1. Obtain the fitted coefficients

    python -m waves.assets all

The [release](https://github.com/juliusHeartS/WaveSemantics/releases/tag/v1.0.0) contains eight ZIP files, about 428 MB in total. The [inventory](../config/assets.json) lists file names, lengths and SHA-256 checksums. The installer checks each archive and each extracted file. It stops if a parameter file at the destination differs from the release.

| Package | Contents | When to load |
| --- | --- | --- |
| common.zip | Synthetic Conformer, spectral generator, local continuation regressors, zoom and temporal models | Every synthetic grid |
| 250.zip, 500.zip, 625.zip, 1000.zip, 1250.zip, 2500.zip | Conditional complex gains, innovations, transitions, selection trees, grid settings and grid-specific weights | Corresponding K |
| eeg.zip | Generator initialisation and temporal-rule weights from eyes-open O2, generator and Conformer fitted to eyes-closed O2 | EEG |

For a single experiment use, for example, `python -m waves.assets common 625`. To install from previously downloaded archives, set WAVE_ASSET_DIR to the directory containing the eight unmodified files. Only load trusted model files. The joblib format supports executable Python objects.

## 2. Family discovery

    python -m waves.episodes
    python -m waves.verify discovery

[episodes.py](../waves/episodes.py) builds the discovery family separately, estimates Morlet ridges, searches training data for associations and evaluates the six retained hypotheses using held-out waves. Inspect results/discovery.csv and results/persistence.csv under WAVE_HOME. The active and inactive columns count complete waves. For an order test the two directions share the same opportunities.

## 3. Trajectory experiment

    python -m waves.data
    python -m waves.evaluate
    python -m waves.statistics
    python -m waves.verify synthetic conditional

The arrays contain 10,240 family members and 1,024 additional waves. Sampling uses the half-open interval [0,1) s. The generator parameter interval [0,4π) maps linearly to that clock. The stored split assigns 8,192 waves to training and 2,048 to validation. The trajectory fit uses a further 7,424/768 split inside training. The global spectral reference contains the 8,192 training waves.

Run `python -m waves.evaluate --k 625` to process a single grid. All six grids are required for the paired bootstrap. The sample of 1,024 waves uses indices 50000 through 51023 in batches of 16. Preserve batch size, order and seed schedule to reproduce particular draws. [evaluate.py](../waves/evaluate.py) computes the following.

- **test_K.csv** stores whole-wave counts, global and learned one-based indices, candidate coverage and frequency-zone controls. G, C and I denote the Fourier-ranked draw, Conformer and Fourier interpolation. The field best_single is the retrospective maximum over complete draws. It is diagnostic only.
- **order_K.csv** compares ordered context, five interior shuffles, a rotation and the carrier pool. All eight outputs contribute. The grouping unit for resampling is a complete wave.
- [statistics.py](../waves/statistics.py) writes test.csv, independent.csv, paired_waves.csv, conditional_results.csv and the conditional cell counts. For the conditional test, probabilities are estimated from training only. Adjacent and distant peak directions are compared to the local observation alone. The intervention endpoint requires a concentrated native peak above K/2 + 25 Hz. A blank rate indicates zero eligible events.

## 4. Local and global validation

    python -m waves.validation --smoke
    python -m waves.validation
    python -m waves.verify validation

The first command processes one 16-wave batch per K without writing the full validation tables. The complete calculation searches 155,648 training windows at every grid and can be substantially more expensive. Validation and additional-sample results use different selection protocols.

Each of 19 overlapping 500-point intervals is compared with the training windows. For each complete draw the 19 minimum distances form a vector. The four smallest Euclidean norms advance to whole-record ranking. One full draw is returned. Both the observation times and the generated samples stay fixed. The controls in validation_order.csv perturb context during generation or ranking, with the same test waves and a paired bootstrap. The validation.csv column shared is a fraction.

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

## 6. Figures

    python -m waves.figures synthetic --k 250 500 625 1000 1250 2500
    python -m waves.figures validation --k 625
    python -m waves.figures eeg --k 625

The PDFs in figures/ under WAVE_HOME show the complete wave, a 40 ms interval and matched superlet maps for the reference, selected draw and Conformer. The three example indices are 50012, 3324 and 78, respectively. The colour scale is shared within each figure. White vertical lines mark the interval and the cyan line marks the observation Nyquist frequency.

## 7. Optional fitting

Use a new working directory, distinct from the release files. Fitting is explicit. The synthetic stages run in dependency order. Development settings for the continuation, innovation, transition and quantile branches are in [fit.json](../config/fit.json).

    export WAVE_HOME="$PWD/work/new-fit"
    python -m waves.data
    python -m waves.train synthetic --fit
    python -m waves.lemon --roles AB
    python -m waves.train eeg --fit

For EEG-only fitting, install the common package in the empty working directory instead of fitting the synthetic model. Add the E and H records to evaluate. Keep the dependency versions fixed when comparing individual draws. Different numerical libraries or hardware can change a near-tied selection. Re-fitting can produce different coefficients. The [verification program](../waves/verify.py) compares the computed results with the aggregate checks in [expected.json](../config/expected.json).
