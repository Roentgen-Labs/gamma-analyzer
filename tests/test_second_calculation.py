"""tools/second_calculation.py, written separately from the program, must give the same values for the example files."""

import importlib.util
import re
import sys
from pathlib import Path

from gamma_analyzer import read_file

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "src" / "gamma_analyzer" / "examples"


def load():
    spec = importlib.util.spec_from_file_location("second_calculation", ROOT / "tools" / "second_calculation.py")
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)  # dataclasses look the module up
    spec.loader.exec_module(module)
    return module


def test_both_calculations_agree(capsys):
    assert load().main([str(EXAMPLES)]) == 0
    out = capsys.readouterr().out
    scans = sum(len(read_file(p).scans) for p in EXAMPLES.glob("*.mcc"))
    assert out.startswith(f"{scans} scans, ") and "Outside the limits: 0 values in 0 scans" in out
    assert re.search(r"fff profile +ip_separation +[1-9]", out)


def test_a_difference_is_noticed(capsys, monkeypatch):
    module = load()
    monkeypatch.setattr(module, "LIMIT", -1.0)  # every value is now too far away
    assert module.main([str(EXAMPLES)]) == 0
    assert "[CHECK]" in capsys.readouterr().out
