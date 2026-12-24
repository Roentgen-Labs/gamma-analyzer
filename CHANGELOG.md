# Changelog

## 0.1.0 — 24 December 2026

First release.

* The app as a program for Windows: `gamma-analyzer.exe`, one file, no installation (`tools/build_exe.py`, `tools/check_exe.py`;
  built and tested on GitHub).
* `gamma-analyzer app`: other computers cannot open the app, and Streamlit's usage statistics are off. Streamlit's options are
  passed on (`gamma-analyzer app --server.port 8600` was refused).

Final test (docs/VALIDATION.md): 295 published files that had played no part in the development, none of them refused, and a second
calculation of 5,706 values that uses no code of the program (`tools/second_calculation.py`). Changes that followed:

* The window of the Hill fit follows the fitted edge. One odd sample beside the edge could move an inflection point by 0.1 mm in a
  published scan and by up to 0.5 mm in a simulation. Elsewhere the inflection points move by less than 0.02 mm.
* PTW mcc: `FILTER=WFF` (with flattening filter) is a flattened beam. The electron applicator in the `WEDGE` entry is no longer
  reported as a wedge without an angle; a different applicator than in the baseline is.
* No "check the field size" for wedged fields unless the width is grossly wrong. The warning names the isocentre distance when
  that is unusual.
* w2CAD: Eclipse's open-beam depth doses, with the depth in the first column, are read as depth doses.
* AERB Figure 2 leaves out the axis numbers that a label would cut. In the browser, a note says how long the PDF report takes.
* The app no longer loses a file that is added within a few milliseconds of the start of a calculation. Streamlit then drops its
  answer to the upload request, and the file was missing from the list without a message (`uploads.py`).

Test with published beam data (docs/VALIDATION.md): 1,289 scans from eight sources, compared with PyMedPhys, pylinac and
published values. Changes that followed:

* Verdict INCOMPLETE when a parameter with a tolerance or an AERB limit could not be measured. A field edge must be in the scan:
  a scan that ends inside the field no longer gives a field size, and no longer passes.
* New readers: OmniPro-Accept text exports (v6, v7, v8), IBA scan tables (CSV), Sun Nuclear text. PTW array files and
  `MODALITY=EL`; RFA-300 variants (decimal commas, FFF); w2CAD axes confirmed with real files. Factor tables and detector maps
  are refused instead of being read as scans.
* Unlabelled beams: the shape test depends on the field size. New warnings when the beam label, the field width, the depth unit
  or the energy does not fit the data.
* FFF profiles are shown as in AERB's 2012 guideline: Figure 1, Figure 2 and Table 1, in the app and in the PDF report.
* A chosen beam type (`--beam`, the app) fills in what a file does not state and no longer replaces what it states.
* The verdict names the scans that were not compared, and the message names the nearest baseline.
* Pairing by wedge, off-axis position, field centre and direction of a diagonal. Opposite axis directions are mirrored, a
  mirrored fit is noticed, and left and right can be exchanged (`--mirror`, "Swap left/right" in the app).
* Rp from a slope fitted over the width of the fall-off; noise and step tests for uneven sampling and small fields; IEC flattened
  area on diagonals; no flatness for displaced fields; AERB electron limits near dmax only.
* `tools/fetch_public_data.py`, `tools/validation_study.py`, `tests/test_public_data.py`.

Phase 2: web app and PDF report.

* Streamlit web app (`gamma-analyzer app`, or in the browser on GitHub Pages via stlite, where files never leave
  the computer): uploads, automatic and editable pairing, set-up editor for files that do not state it, gamma and
  parameter settings, editable tolerances, linked interactive charts with table views, result tables, downloads.
* PDF report (`--pdf` on `analyze` and `compare`, and in the app): verdict, figures, gamma by region, parameters
  with baseline, deviation, tolerance and source, AERB acceptance limits, warnings, local tolerance changes,
  signature lines; reproducible for a given creation time.
* Synthetic example files shipped with the package (`tools/make_examples.py`).
* GitHub Pages site (`tools/build_site.py`, `site/`) and workflows for tests and Pages.
* `ToleranceSet.changes()`; `comparison_csv`, `analysis_csv`, `gamma_curve_csv` return the CSV text.

Phase 1: library, readers, gamma, verification tests and command line.

* Readers: PTW mcc, IBA OmniPro / RFA-300 ASCII, w2CAD (provisional), text/CSV; format detected from the content.
* Profiles: AERB un-flat (FFF) method with Hill, local-cubic or derivative inflection points; IEC 60976 / AERB
  flattened beams; AERB electrons; AERB 2(c) rule for FFF fields below 10×10.
* Depth doses: quartic dmax fit, PDDs, TRS-398 TPR20,10 estimates, surface dose; electron R-levels, Rp, Dx, z_ref,
  flat-peak flag.
* Exact 1D gamma (global/local, threshold, regional pass rates).
* Pairing of measurements with baselines, AERB tolerances and acceptance limits, verdicts; JSON and CSV output.
* Data checks: glitches, reference-chamber spread, noise, scanner processing, set-up warnings.
* Verification suite V1–V8 (see docs/METHODS.md).
