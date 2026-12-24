# Reproducing temporal super-resolution with fixed parameters

This guide maps each evaluation to its inputs, commands and checks. The [inference code](https://github.com/juliusHeartS/WaveSemantics/tree/v1.0.0) and the [eight parameter archives](https://github.com/juliusHeartS/WaveSemantics/releases/tag/v1.0.0) define the reference implementation. The [public workflow](reproduction.md) covers the main evaluations without the supplements. S1 contains the conditional analysis, S2 covers the paired evaluations and controls, and S3 provides the EEG episode counts and the timing analysis script.

## Run from the public repository

Use Python 3.13, Git and curl. The commands below start in an empty directory and use a POSIX shell. The example needs the common Conformer and one synthetic parameter package.

    git clone --depth 1 https://github.com/juliusHeartS/WaveSemantics.git
    cd WaveSemantics
    git rev-parse HEAD
    python3.13 -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest discover -s tests
    python -m waves.data
    python -m waves.assets common 625
    python -m waves.trajectory --k 625
    python -m waves.figures validation --k 625

Check work/figures/transformer/validation_625.pdf. For complete evaluation follow [the six-grid commands](reproduction.md#3-synthetic-evaluation). The default trajectory command uses only the first batch. Add --full for all records.

## Reproduce the accompanying analyses

Extract S1, S2 and S3 alongside WaveSemantics. From the checkout root, keep the environment active and run the following commands.

    cd ..
    python -m pip install -r S2/requirements.txt
    python S2/reproduce.py archive
    python S3/totals.py
    python S2/reproduce.py example

The archive check uses the supplied statistics. S3/totals.py computes the pooled timing scores directly from the archived counts. The example regenerates synthetic records and repeats inference at 625 observations. Choose one of the following independent routes for the full evaluations.

| Route | Command | Coverage |
|---|---|---|
| Synthetic | python S2/reproduce.py synthetic | Discovery, conditional statistics, all six sampling ratios, Fourier interpolation, changes in frequency and amplitude |
| EEG | python S2/reproduce.py eeg | Open-eye input control, closed-eye reconstruction and exploratory period selection |
| Both | python S2/reproduce.py full | Synthetic and EEG routes in S2 |
| Recheck | python S2/reproduce.py check | Validate existing complete results and recompute the nine neighbourhood comparisons |

Use the same work directory for both stages and the final check. The supplement runner defaults to a directory named work next to S2. To share the checkout's work directory from the public example, append --work WaveSemantics/work. For EEG, review the [MPI-LEMON download information](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON/downloads/download_EEG.html) first. To read locally extracted records, append --source followed by the directory containing the original BrainVision files. The full EEG route requires development participants as well as the training and evaluation groups. Its separate open-eye checkpoint accompanies the input control in S2.

### Episode timing and superlet maps

After the EEG or full route, run the following commands from the directory containing the four folders. Set `WAVE_HOME` to the same work directory used by S2.

    export WAVE_HOME="$PWD/work"
    PYTHONPATH="$PWD/WaveSemantics" MPLBACKEND=Agg python -m waves.eeg_episodes
    cmp S3/counts.csv "$WAVE_HOME/results/eeg_episodes.csv"

The table and figure are generated from the recordings and fixed models. The comparison checks all 4,800 per-record rows, including the selected draw. The [standalone EEG commands](reproduction.md#5-mpi-lemon) also work without the supplements.

If using the tagged checkout from S2, run `PYTHONPATH="$PWD/WaveSemantics" MPLBACKEND=Agg python S3/episodes.py` with the same `WAVE_HOME`. This script verifies the counts and writes the figure to S3.

## What each comparison checks

| Analysis | Reference observations | Output or check |
|---|---|---|
| Discovery | Separate SignalBuilder family split by complete signal | Six hypotheses and two supported persistence contrasts |
| RQ1 | Local, adjacent and distant peaks | Conditional scores and intervals, plus S1 sensitivity analysis |
| RQ2 | A concentrated 50 Hz peak at 625 observations per second | Event counts for nine ordered spectral neighbourhoods in the references and outputs |
| RQ3 | 1,024 synthetic test and 2,048 validation signals per sampling ratio | 36,864 paired system rows, 24 transition counts and 27 individual timing checks |
| RQ4 | 168 open-eye and 400 closed-eye evaluation windows per ratio | Energy scores, power errors, correlations and ridge matches |
| RQ4, Table 8 and Figure 14 | 400 eyes-closed windows per ratio, eight draws per input | Episode timing, joint matches and three superlet comparisons |
| RQ4 exploratory | 100 draws per input, 288 development and 400 evaluation windows per ratio | Development weight, period matches and fast-episode matches for each rule |

Synthetic records cover one second. EEG windows span two seconds at 2,500 Hz. The generator and Conformer preserve the observations. The test protocol uses global spectral selection and the validation protocol uses local screening followed by global selection. The [data instructions](reproduction.md) identify the data sources, software requirements and file checks. The S2 README lists output paths by analysis. No fitting is required to check the published estimates.
