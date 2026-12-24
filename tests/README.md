# Tests

`pytest` from the repository root runs everything. What each file checks (spec section 9):

| File | Checks |
|---|---|
| `test_gamma.py` | V1 closed-form gamma, V2 brute force, V3 PyMedPhys (skipped if not installed) |
| `test_profiles.py` | V4 FFF, flattened and electron profiles against analytic truth; V5 invariances; noise Monte Carlo |
| `test_depthdose.py` | V6 photon and electron depth doses against analytic truth |
| `test_readers.py` | V7 readers, on the small synthetic files in `data/` |
| `test_readers_exports.py` | the readers of vendor exports: OmniPro text, IBA scan table, w2CAD, Sun Nuclear |
| `test_public_data.py` | published beam scans (optional, below): reading, published values, PyMedPhys gamma, known changes |
| `test_crosscheck.py` | V8 pylinac Hill-fit and 50 % edges (skipped if pylinac is not installed) |
| `test_second_calculation.py` | the example files against `tools/second_calculation.py`, which shares no code with the program |
| `test_preprocess.py` | clean-up, CAX value, noise estimate, glitch detector, crossings, Hill and cubic helpers |
| `test_compare.py` | pairing, tolerances, acceptance limits, verdicts, export |
| `test_cli.py` | the command line |
| `test_report.py` | the PDF report (structure, content, reproducibility, tolerance changes, logo), figures, `--pdf`, CSV texts |
| `test_appdata.py` | the web app's tables: set-up and tolerance editors, the user's pairing, result tables |
| `test_app.py` | the web app run headless (Streamlit AppTest): the example gives the library's results; settings; PDF |
| `test_uploads.py` | no file gets lost when a calculation starts at the same moment |
| `test_desktop.py` | the start of the Windows program and `gamma-analyzer app`: this computer only, ports, options |
| `test_site.py` | the GitHub Pages build, the wheel the browser app installs, and the reproducibility of the examples |
| `test_real_data.py` | your own scans (optional, below) |

`synthetic.py` holds the analytic beam models; every "truth" is computed from the continuous model by root
finding, independently of the code under test. The files in `data/` are synthetic: they contain no clinical data.

`pip install -e ".[dev]"` installs matplotlib and Streamlit for the report and app tests (they are skipped
without them). Install the cross-check packages with `pip install -e ".[dev,validation]"`.

## Published scans (downloaded, never committed)

```
python tools/fetch_public_data.py --varian   # 43 files, 7 MB, into tests/data/public/ (ignored by git)
pytest tests/test_public_data.py
python tools/validation_study.py             # the tables of docs/VALIDATION.md, about two minutes
python tools/second_calculation.py           # every parameter calculated a second time, a few seconds
```

The files belong to other people. The script takes them from their repositories, pinned to one version and checked by SHA-256.
Varian's own beam data are downloaded only with `--varian`; Varian does not allow them to be passed on. Tests whose file is
missing are skipped.

## Real scans (never committed)

Put real exports in `tests/data/local/` (ignored by git) or point `GAMMA_ANALYZER_DATA` at a folder. Every file
there is then read and analysed, and FFF profiles are cross-checked with pylinac. After checking the results against
your scanner software, record them:

```
python tests/make_expected.py
```

This writes `expected.json` next to the scans; from then on `test_real_data.py` fails if a reading or a key result
changes by more than 0.01 (mm or %).
