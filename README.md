# WaveSemantics

**Temporal super-resolution from the spectral context of a signal family**

Learn from a family of high-resolution signals and generate multiple complete waveforms from a single set of observations. The experiments use 250, 500, 625, 1000, 1250 or 2500 uniformly spaced observations on a 5000-point grid. Each output preserves the input values at their original positions.

The synthetic experiment spans one second. The EEG application uses two seconds of eyes-closed O2 from MPI-LEMON. The two experiments use separate fitted parameters and spectral references.

## Synthetic records

Use Python 3.13 and run the following commands from the repository root.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m waves.data

This creates 8,192 training signals, 2,048 validation signals and an additional sample of 1,024 signals. The program checks the SHA-256 digests of the arrays and split. Set WAVE_HOME to change the default work directory.

## Sources

- [SignalBuilder](https://github.com/DhamarAM/SignalBuilder), D'hamar Agudelo. The generator in [waves/signalbuilder](waves/signalbuilder) carries its [MIT license](waves/signalbuilder/LICENSE). See the [CoSiBD data record](https://doi.org/10.5281/zenodo.18295713) and [data descriptor](https://doi.org/10.1038/s41597-026-07344-7).
- [MPI-LEMON EEG downloads](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON/downloads/download_EEG.html) and [Babayan et al., Scientific Data](https://doi.org/10.1038/sdata.2018.308). Follow the source terms of use and cite the dataset when working with these recordings.
