"""Contextual temporal super-resolution."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("WAVE_HOME", ROOT / "work")).expanduser().resolve()
KS = (250, 500, 625, 1000, 1250, 2500)
N = 5000
