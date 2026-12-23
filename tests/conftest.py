import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the analytic models in synthetic.py

DATA = HERE / "data"


def local_data_dir() -> Path | None:
    """Folder with real (clinical) scans for the optional real-data tests: $GAMMA_ANALYZER_DATA or tests/data/local.

    Real scans are never committed (tests/data/local is git-ignored); without them these tests are skipped.
    """
    env = os.environ.get("GAMMA_ANALYZER_DATA")
    path = Path(env) if env else DATA / "local"
    return path if path.is_dir() else None


@pytest.fixture
def data():
    return DATA


@pytest.fixture
def rng():
    import numpy as np

    return np.random.default_rng(20261220)
