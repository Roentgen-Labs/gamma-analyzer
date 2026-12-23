"""Write tests/data/local/expected.json from the current results, after checking them against the scanner software.

    python tests/make_expected.py [folder]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import local_data_dir  # noqa: E402

from gamma_analyzer import analyze, read_file  # noqa: E402

KEYS = ("ip_left", "ip_right", "ip_separation", "rdv_left", "rdv_right", "penumbra_left", "penumbra_right",
        "x90_width", "x75_width", "x60_width", "oar_minus", "oar_plus", "symmetry", "flatness", "width50", "dmax",
        "pdd100", "pdd200", "pdd20_10", "surface_dose", "r50", "rp")


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else local_data_dir()
    if folder is None:
        raise SystemExit("no local data folder")
    out = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".mcc", ".asc", ".txt", ".csv", ".dat"}:
            continue
        scans = []
        for s in read_file(path).scans:
            a = analyze(s)
            scans.append({
                "points": int(s.positions.size),
                "first_last_position": [float(s.positions[0]), float(s.positions[-1])],
                "first_last_value": [float(s.values[0]), float(s.values[-1])],
                "tolerance": 0.01,
                "values": {k: a.get(k) for k in KEYS if k in a.values},
            })
        out[path.name] = scans
    (folder / "expected.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {folder / 'expected.json'} for {len(out)} files")


if __name__ == "__main__":
    main()
