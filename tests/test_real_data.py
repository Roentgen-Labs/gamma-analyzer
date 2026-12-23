"""Optional checks on real scans (never committed): $GAMMA_ANALYZER_DATA or tests/data/local.

Every file there must be read and analysed without errors. When the folder holds ``expected.json`` (written by
``python tests/make_expected.py``), the readings and key results must match it: a regression test that protects
results already checked by a physicist against the scanner software.
"""

import json

import numpy as np
import pytest
from conftest import local_data_dir

from gamma_analyzer import analyze, read_file

DATA = local_data_dir()
pytestmark = pytest.mark.skipif(DATA is None, reason="no local real-data folder")
SUFFIXES = {".mcc", ".asc", ".txt", ".csv", ".dat"}


def real_files():
    return sorted(p for p in DATA.iterdir() if p.suffix.lower() in SUFFIXES) if DATA else []


@pytest.mark.parametrize("path", real_files(), ids=lambda p: p.name)
def test_every_real_scan_is_analysed(path):
    fr = read_file(path)
    assert fr.scans
    for s in fr.scans:
        a = analyze(s)
        assert np.all(np.isfinite(a.p)) if hasattr(a, "p") else True
        assert any(v.value is not None for v in a.values.values())


def test_matches_expected():
    path = DATA / "expected.json"
    if not path.exists():
        pytest.skip("no expected.json in the local data folder")
    expected = json.loads(path.read_text(encoding="utf-8"))
    for name, scans in expected.items():
        fr = read_file(DATA / name)
        assert len(fr.scans) == len(scans), name
        for s, e in zip(fr.scans, scans, strict=True):
            assert s.positions.size == e["points"]
            assert [s.positions[0], s.positions[-1]] == pytest.approx(e["first_last_position"])
            assert [s.values[0], s.values[-1]] == pytest.approx(e["first_last_value"], rel=1e-12)
            a = analyze(s)
            for key, value in e["values"].items():
                got = a.get(key)
                assert (got is None) == (value is None), (name, s.index, key)
                if value is not None:
                    assert got == pytest.approx(value, abs=e["tolerance"]), (name, s.index, key)


def test_real_fff_edges_agree_with_pylinac():
    pytest.importorskip("pylinac")
    from test_crosscheck import pylinac_hill_edges

    from gamma_analyzer import analyze_profile

    checked = 0
    for path in real_files():
        for s in read_file(path).scans:
            if not s.curve.is_profile or not s.meta.fff:
                continue
            a = analyze_profile(s)
            if a.beam != "fff":
                continue
            left, right = pylinac_hill_edges(s, 8.0)
            assert left == pytest.approx(a.get("ip_left"), abs=0.05)
            assert right == pytest.approx(a.get("ip_right"), abs=0.05)
            checked += 1
    if not checked:
        pytest.skip("no FFF profiles in the local data")
