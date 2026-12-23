"""Write the synthetic example files shipped with the app: ``python tools/make_examples.py``.

The beams are the analytic models of the test suite (tests/synthetic.py), not measurements of any machine. The
"measurement" differs from the "baseline" in a way a physicist would want flagged:

* in-plane FFF profile: the field is 3 mm wider (IP separation and X60 width outside the AERB +/-2 mm);
* cross-plane FFF profile and electron depth dose: unchanged apart from noise (they pass);
* FFF depth dose: a slightly harder beam (PDD10 up by 0.9 % and the TPR20,10 estimate by 1.1 %, within the AERB
  +/-2 %);
* one 10x10 profile that has no baseline (listed as not compared).

The files are written to src/gamma_analyzer/examples/ and the output is reproducible (fixed random seed).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from synthetic import ElectronPDD, PhotonPDD, depth_scan, fff_model, mcc_text, profile_scan  # noqa: E402

from gamma_analyzer.model import Curve, Modality  # noqa: E402

OUT = ROOT / "src" / "gamma_analyzer" / "examples"
MACHINE = "Example linac (synthetic data)"
NOISE = 0.05  # % (1 SD)
SEED = 20261220


def _named(scan, **meta):
    return scan.with_meta(machine=MACHINE, detector="Example ion chamber", **meta)


def scans(measurement: bool, rng: np.random.Generator) -> list:
    inplane = fff_model(e=101.5) if measurement else fff_model()
    out = [
        profile_scan(inplane, 1.0, None, NOISE, rng, fff=True, curve=Curve.INPLANE),
        profile_scan(fff_model(), 1.0, None, NOISE, rng, fff=True, curve=Curve.CROSSPLANE),
        depth_scan(PhotonPDD(mu=0.00270 if measurement else 0.00280), 1.0, 300.0, NOISE, rng, fff=True),
        depth_scan(ElectronPDD(), 0.5, 80.0, NOISE, rng, modality=Modality.ELECTRON, energy=12.0),
    ]
    if measurement:
        small = profile_scan(fff_model(e=50.0), 1.0, None, NOISE, rng, fff=True, field=100.0)
        out.append(small)
    return [_named(s) for s in out]


def texts() -> dict[str, str]:
    """The example files by name (the same text on every run and platform)."""
    rng = np.random.default_rng(SEED)
    base = scans(False, rng)
    meas = scans(True, rng)
    return {"example_baseline.mcc": mcc_text(base, "15-Jan-2025 09:10:00"),
            "example_measurement.mcc": mcc_text(meas, "01-Dec-2026 08:40:00")}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in texts().items():
        (OUT / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"{(OUT / name).relative_to(ROOT)}: {(OUT / name).stat().st_size} bytes")


if __name__ == "__main__":
    main()
