# WaveSemantics

**Temporal super-resolution from the spectral context of a signal family**

Learn from a family of high-resolution signals and generate multiple complete waveforms from a single set of observations. The experiments use 250, 500, 625, 1000, 1250 or 2500 uniformly spaced observations on a 5000-point grid. Each output preserves the input values at their original positions.

The synthetic experiment spans one second. The EEG application uses two seconds of eyes-closed O2 from MPI-LEMON. The two experiments use separate fitted parameters and spectral references.

[Reproduce the study by research question](docs/replication.md) · [Data preparation and numerical checks](docs/reproduction.md)

## Run the Transformer generator

The [six Transformer checkpoints](weights/transformer/) ship with the code. Each checkpoint processes 19 overlapping intervals for one input resolution. The [model archives](https://github.com/juliusHeartS/WaveSemantics/releases/tag/v1.0.0) supply the frozen feature extractors, conditional synthesis parameters, Conformer and eyes-closed EEG weights. The installer checks the [download inventory](config/assets.json). Inference checks the [Transformer hashes](config/transformer.json).

Use Python 3.13, Git and curl. Run these commands from a fresh checkout. The example uses 625 observations of a one-second waveform and reconstructs 5000 samples.

    git clone --depth 1 https://github.com/juliusHeartS/WaveSemantics.git
    cd WaveSemantics
    python3.13 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m waves.data
    python -m waves.assets common 625
    python -m waves.trajectory --k 625
    python -m waves.figures validation --k 625

Open **work/figures/transformer/validation_625.pdf** to compare the original, the Conformer and one selected Transformer draw in the same interval. The local time-frequency maps use a common amplitude scale. The [synthetic notebook](notebooks/02_Synthetic.ipynb) displays all eight draws.

## Check all six grids

    python -m waves.assets common 250 500 625 1000 1250 2500
    python -m waves.trajectory

This checks 16 test and 16 validation inputs on each grid against the saved aggregate metrics, event counts and selected-draw checksums. For the complete evaluation, run `python -m waves.trajectory --full`. [Reproduction instructions](docs/reproduction.md) describe dataset generation, the two selection protocols, EEG access and the output CSV files. To supply an observation array directly, see the [Python example](docs/method.md). All generated files use the local `work/` directory or the path set in `WAVE_HOME`.

For eyes-closed EEG, follow the [MPI-LEMON instructions](docs/reproduction.md#5-mpi-lemon). The command `python -m waves.eeg_episodes` reproduces episode timing in Table 8 and the superlet maps in Figure 14.

## Notebooks

Open these notebooks in a Jupyter frontend using the Python environment above. Run the cells from top to bottom. The fitting and full evaluation commands are opt-in.

1. [Family discovery and conditional frequency statistics](notebooks/01_Family.ipynb)
2. [Eight synthetic draws, selection and superlet maps](notebooks/02_Synthetic.ipynb)
3. [Eyes-closed O2 with participant-disjoint evaluation](notebooks/03_EEG.ipynb)
4. [Paired Transformer and Conformer evaluation](notebooks/04_Evaluation.ipynb)
5. [Fitting from a clean workspace](notebooks/05_Fitting.ipynb)

Run the offline contract checks with `python -m unittest discover -s tests`. The commands in the reproduction guide verify numerical results after each experiment.

## Sources

- [SignalBuilder](https://github.com/DhamarAM/SignalBuilder), D'hamar Agudelo. The generator in [waves/signalbuilder](waves/signalbuilder) carries its [MIT license](waves/signalbuilder/LICENSE). See the [CoSiBD data record](https://doi.org/10.5281/zenodo.18295713) and [data descriptor](https://doi.org/10.1038/s41597-026-07344-7).
- [MPI-LEMON EEG downloads](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON/downloads/download_EEG.html) and [Babayan et al., Scientific Data](https://doi.org/10.1038/sdata.2018.308). Follow the source terms of use and cite the dataset when working with these recordings.
