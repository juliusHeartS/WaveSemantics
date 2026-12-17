# Reproducing temporal super-resolution with fixed parameters

This guide maps each evaluation to its inputs, commands and checks. The [tagged code](https://github.com/juliusHeartS/WaveSemantics/tree/v1.0.0) and the [eight parameter archives](https://github.com/juliusHeartS/WaveSemantics/releases/tag/v1.0.0) define the reference implementation. The [public workflow](reproduction.md) covers the main evaluations without the supplements. The companion analyses use supplementary materials S1 and S2, distributed with the study.

## Run from the public repository

Use Python 3.13, Git and curl. The commands below start in an empty directory and use a POSIX shell. The example needs the common Conformer and one synthetic parameter package.

    git clone --branch v1.0.0 --depth 1 https://github.com/juliusHeartS/WaveSemantics.git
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

The reference commit is f5cb3404927893caa47b046b342b2d1c2604ff33. Check work/figures/transformer/validation_625.pdf. For complete evaluation follow [the six-grid commands](reproduction.md#3-synthetic-evaluation). The default trajectory command uses only the first batch. Add --full for all records.

## Reproduce the accompanying analyses

Extract the two supplementary files alongside the checkout. Keep the S1 and S2 directories intact. With the environment above active, move up one directory and install the additional plotting dependencies. Run commands from the directory containing WaveSemantics, S1 and S2.

    cd ..
    python -m pip install -r S2/requirements.txt
    python S2/reproduce.py archive
    python S2/reproduce.py example

The archive check uses the supplied statistics. The example regenerates synthetic records and repeats inference at 625 observations. Choose one of the following independent routes for the full evaluations.

| Route | Command | Coverage |
|---|---|---|
| Synthetic | python S2/reproduce.py synthetic | Discovery, conditional statistics, all six sampling ratios, Fourier interpolation, changes in frequency and amplitude |
| EEG | python S2/reproduce.py eeg | Open-eye input control, closed-eye reconstruction and exploratory period selection |
| Both | python S2/reproduce.py full | All preceding scientific analyses in one run |
| Recheck | python S2/reproduce.py check | Validate existing complete results and recompute the nine neighbourhood comparisons |

Use the same work directory for both stages and the final check. The supplement runner defaults to a directory named work next to S2. To share the checkout's work directory from the public example, append --work WaveSemantics/work. For EEG, review the [MPI-LEMON download information](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON/downloads/download_EEG.html) first. To read locally extracted records, append --source followed by the directory containing the original BrainVision files. The full EEG route requires development participants as well as the training and evaluation groups. Its separate open-eye checkpoint accompanies the input control in S2.

## What each comparison checks

| Analysis | Reference observations | Output or check |
|---|---|---|
| Discovery | Separate SignalBuilder family split by complete signal | Six hypotheses and two supported persistence contrasts |
| RQ1 | Local, adjacent and distant peaks | Conditional scores and intervals, plus S1 sensitivity analysis |
| RQ2 | A concentrated 50 Hz peak at 625 observations per second | Event counts for nine ordered spectral neighbourhoods in the references and outputs |
| RQ3 | 1,024 synthetic test and 2,048 validation signals per sampling ratio | 36,864 paired system rows, 24 transition counts and 27 individual timing checks |
| RQ4 | 168 open-eye and 400 closed-eye evaluation windows per ratio | Energy scores, power errors, correlations and ridge matches |
| RQ4 exploratory | 100 draws per input, 288 development and 400 evaluation windows per ratio | Development weight, period matches and fast-episode matches for each rule |

Synthetic records cover one second. EEG windows span two seconds at 2,500 Hz. The generator and Conformer preserve the observations. The test protocol uses global spectral selection and the validation protocol uses local screening followed by global selection. The [data instructions](reproduction.md) identify the data sources, software requirements and file checks. The S2 README lists output paths by analysis. No fitting is required to check the published estimates.
