# WaveSemantics

**Temporal super-resolution from the spectral context of a signal family**

Learn from a family of high-resolution signals and generate multiple complete waveforms from a single set of observations. The experiments use 250, 500, 625, 1000, 1250 or 2500 uniformly spaced observations on a 5000-point grid. Each output preserves the input values at their original positions.

The synthetic experiment spans one second. The EEG application uses two seconds of eyes-closed O2 from MPI-LEMON. The two experiments use separate fitted parameters and spectral references.

## Quick start

The [model coefficients](https://github.com/juliusHeartS/WaveSemantics/releases/tag/v1.0.0) are part of this repository's release. A clone contains the source and the [checksum manifest](config/assets.json). The installer retrieves the selected packages. Synthetic signals are generated locally. EEG recordings come from the original data provider.

Use Python 3.13, Git and curl. The following example reproduces a 625 → 5000 reconstruction with the released parameters.

    git clone https://github.com/juliusHeartS/WaveSemantics.git
    cd WaveSemantics
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m waves.data
    python -m waves.assets common 625
    python -m waves.figures synthetic --k 625

This creates 8,192 training signals, 2,048 validation signals and an additional sample of 1,024 signals. The program checks the SHA-256 digests of the arrays and split. Set WAVE_HOME to change the default work directory.

Open **work/figures/synthetic_625.pdf** to inspect the waveforms, the observations and the time-frequency maps. For the full evaluation, see the [reproduction guide](docs/reproduction.md) and the [method and implementation map](docs/method.md).

## Notebooks

Open these notebooks in a Jupyter frontend using the Python environment above. Run the cells from top to bottom. The fitting and full evaluation commands are opt-in.

1. [Family discovery and conditional frequency statistics](notebooks/01_Family.ipynb)
2. [Eight synthetic draws, selection and superlet maps](notebooks/02_Synthetic.ipynb)
3. [Eyes-closed O2 with participant-disjoint evaluation](notebooks/03_EEG.ipynb)
4. [Paired recovery and temporal context controls](notebooks/04_Evaluation.ipynb)
5. [Fitting from a clean workspace](notebooks/05_Fitting.ipynb)

Run the offline contract checks with `python -m unittest discover -s tests`. The commands in the reproduction guide verify numerical results after each experiment.

## Sources

- [SignalBuilder](https://github.com/DhamarAM/SignalBuilder), D'hamar Agudelo. The generator in [waves/signalbuilder](waves/signalbuilder) carries its [MIT license](waves/signalbuilder/LICENSE). See the [CoSiBD data record](https://doi.org/10.5281/zenodo.18295713) and [data descriptor](https://doi.org/10.1038/s41597-026-07344-7).
- [MPI-LEMON EEG downloads](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON/downloads/download_EEG.html) and [Babayan et al., Scientific Data](https://doi.org/10.1038/sdata.2018.308). Follow the source terms of use and cite the dataset when working with these recordings.
