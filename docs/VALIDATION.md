# Validation with published beam data

Synthetic beams show that the formulas are right ([METHODS.md](METHODS.md)). They do not show that the program copes with
real files. For that, it was run on beam scans that hospitals, manufacturers and other software projects have published,
and its results were compared with independent programs, with a second calculation and with published values. 24 December 2026,
version 0.1.0.

**What this does not replace:** a comparison with your own scanner software on your own scans, before you rely on the
results. See [What is still open](#6-what-is-still-open).

**Repeat it yourself**

```
pip install -e ".[dev,validation]"           # PyMedPhys 0.41, pylinac 3.51
python tools/fetch_public_data.py --varian   # 43 files, 7 MB
pytest tests/test_public_data.py             # the tests on these files
python tools/validation_study.py             # prints the comparisons below, about two minutes
python tools/second_calculation.py           # every value calculated a second time, a few seconds
```

---

## 1. Data

| Source | Contents | Format | Licence |
|---|---|---|---|
| [tbezo/pymcc](https://github.com/tbezo/pymcc) | 6 and 10 MV FFF profiles and depth doses, 6 and 20 MeV electrons, detector arrays; with published results | PTW mcc | MIT |
| [kegge13/BistroMath](https://github.com/kegge13/BistroMath) | test files of UMC Utrecht's program: water tanks of all vendors, FFF beams, half profiles, a wrongly labelled beam | mcc, RFA-300, OmniPro v6/v7, Sun Nuclear, w2CAD | AGPL-3.0 |
| [alanphys/BeamScheme](https://github.com/alanphys/BeamScheme) | PTW arrays, a MapCHECK map | mcc, text | not stated |
| [djjacqmin/MPPG](https://github.com/djjacqmin/MPPG) | University of Wisconsin 6 MV commissioning data | w2CAD | not stated |
| [oustling/dta1d](https://github.com/oustling/dta1d) | 15 MV profiles | IBA scan table (CSV) | not stated |
| [michaelca365/BeamEclipseData](https://github.com/michaelca365/BeamEclipseData) | 30 electron depth doses, 6–18 MeV | OmniPro v7/v8 | not stated |
| [joecastelo/ProfileAnalysisW2CAD](https://github.com/joecastelo/ProfileAnalysisW2CAD) | Halcyon 6 MV FFF golden beam data | w2CAD | the data are Varian's |
| [fanzy-code/TB_representative_data_W2CAD_to_RFA](https://github.com/fanzy-code/TB_representative_data_W2CAD_to_RFA) | Varian's representative TrueBeam data: 6 and 10 MV FFF, 6 and 15 MV, electrons | w2CAD, RFA-300 | Varian's terms |

**The files are not in this repository.** They belong to their owners, and Varian does not allow its beam data to be passed
on. `tools/fetch_public_data.py` downloads them from the sources above, pinned to one version and checked by SHA-256;
Varian's own data only with `--varian`. This page therefore gives differences and a few calculated values, no data.

During development every readable file of these sources was used, not only the 43 above, and two test files of PyMedPhys:
1,289 scans in 149 files, 944 of them different (several sources publish the same scans in two formats). None stopped the program.
61 scans were not analysed, with a reason: 40 array rows with fewer than 5 samples, 18 without signal on the beam axis (array
rows outside the field), 3 that do not cover the axis. 23 files were refused as a whole: tables of output and wedge factors,
detector maps, and formats that are not supported.

### Files the program had never seen

A program can be fitted to its test files. Before the release it was therefore given the scans of ten more public projects that
had played no part in its development:

| Source (version) | Contents | Format | Licence |
|---|---|---|---|
| [roymlapera/RoyQA](https://github.com/roymlapera/RoyQA) (1fb7057) | Varian UNIQUE 6 MV: commissioning 2019 and yearly checks; Elekta Synergy photons and electrons | w2CAD | MIT |
| [nkosie18/work_app](https://github.com/nkosie18/work_app) (714cfbc) | repeated depth doses of Elekta Versa HD and Synergy linacs: 6–18 MV, 6 and 10 MV FFF, 4–20 MeV | PTW mcc | MIT |
| [pedropiedade1/Data-Analysis-Gamma-1D](https://github.com/pedropiedade1/Data-Analysis-Gamma-1D) (2332955) | 6 and 10 MV, FFF and flattened, 60° wedge | w2CAD, PTW mcc, Sun Nuclear | not stated |
| [francescouni0/electronflash-simulator](https://github.com/francescouni0/electronflash-simulator) (e8329f0) | ElectronFlash, fields from 1×1 cm | PTW mcc | not stated |
| [hwsalmon/veritas-beam-analyzer](https://github.com/hwsalmon/veritas-beam-analyzer) (3b60ae7) | Versa HD 6 MV: acceptance and yearly check | PTW mcc | not stated |
| [SimonBiggs/planningbook](https://github.com/SimonBiggs/planningbook) (c677a9c), [pymephisto](https://github.com/SimonBiggs/pymephisto) (9165b59) | 6 and 10 MV depth doses, 60° wedge, 6 MeV electrons | PTW mcc | AGPL-3.0 |
| [taborzbislaw/DeepBeam](https://github.com/taborzbislaw/DeepBeam) (7ce4258) | 6 MV, two quarters of 2020 | PTW mcc | MIT |
| [optmed/eFLASHBeamModeltoTPS](https://github.com/optmed/eFLASHBeamModeltoTPS) (ff9c074) | 9 MeV depth doses exported from Eclipse | w2CAD | MIT |
| [Apelova/DOSELIB](https://github.com/Apelova/DOSELIB) (cdebd3a) | Elekta Synergy 6 MV | PTW mcc | not stated |

295 different files with 668 scans, 650 of them different. (Two of these, depth doses, turned out to be among the test files of
PyMedPhys as well.) **None was refused, none stopped the program, and 667 were analysed;** the last one holds a single usable
sample. Four labels were misunderstood and one weakness of the edge fit appeared (section 7). After the corrections all 8,100
calculated values of these scans were the same as before, and 232 needless warnings were gone.

Both groups together: **1,592 different scans.**

The program also pointed out mistakes in the files themselves: a profile with the wrong depth, two field sizes exchanged,
electron profiles labelled as photons, the isocentre at 100 mm instead of 1000 mm, and a reference signal that changed by a
third during a scan.

---

## 2. Comparison with independent software

### Every parameter: a second calculation

[tools/second_calculation.py](../tools/second_calculation.py) calculates the same parameters again. It uses nothing of this
program: its own file readers, another way of interpolating, its own fits. It has the same author and follows the same reading of
the protocols, so it finds mistakes in the calculation, not a misunderstood definition; for that, the other programs and the
published values below count. All mcc and w2CAD scans along the main axes, from both groups of files in section 1: **944 scans
(920 different), 5,706 values.**

| Type of scan | Quantity | Scans | Median difference | 95 % within | Largest | Largest, coarse steps ¹ |
|---|---|---|---|---|---|---|
| FFF profiles | inflection points and their separation | 88 | 0.000 mm | 0.000 mm | **0.012 mm** | 0.000 mm |
| | X90, X75, X60 | 88 | 0.004 mm | 0.036 mm | 0.084 mm | 0.49 mm |
| | penumbra | 88 | 0.003 mm | 0.040 mm | 0.062 mm | 0.60 mm |
| | symmetry | 88 | 0.010 % | 0.043 % | 0.060 % | 0.081 % |
| FFF fields below 10×10 | 50 % width | 38 | 0.001 mm | 0.016 mm | 0.018 mm | – |
| Flattened profiles | 50 % width | 350 | 0.002 mm | 0.023 mm | 0.049 mm | 0.24 mm |
| | 80–20 % penumbra | 348 | 0.004 mm | 0.065 mm | 0.066 mm | 0.51 mm |
| | flatness | 300 | 0.003 % | 0.042 % | 0.049 % | 0.097 % |
| | symmetry | 300 | 0.006 % | 0.046 % | 0.124 % | 0.097 % |
| Photon depth doses | dmax | 154 | 0.000 mm | 0.001 mm | 0.15 mm | 0.11 mm |
| | PDD at 5, 10 and 20 cm | 154 | 0.000 % | 0.016 % | 0.077 % | 0.074 % |
| Electron depth doses | R100 | 81 | 0.000 mm | 0.073 mm | 0.13 mm | – |
| | R90, R80, R50 | 81 | 0.003 mm | 0.013 mm | 0.032 mm | – |
| Electron profiles | 50 % width | 155 | 0.006 mm | 0.046 mm | 0.018 mm | 0.093 mm |
| | 80–20 % penumbra | 155 | 0.014 mm | 0.158 mm | 0.114 mm | 0.34 mm |
| Wedged profiles | 50 % width | 78 | 0.002 mm | 0.008 mm | 0.037 mm | 0.004 mm |

¹ Steps above 2 mm, or above 1 mm in the penumbra: mostly detector arrays. The shape of the curve between two samples is then
not known, and any two ways of interpolating differ. The program warns when the penumbra is sampled so coarsely.

The largest difference accepted without an explanation was fixed beforehand: 0.05 mm for inflection points and R50, 0.1 mm or 0.1 %
in general, 0.2 mm for penumbrae, 0.5 mm for dmax. 29 values in 20 scans were outside. Eighteen of these scans are sampled
coarsely, and the program had warned about each of them. The other two are the left half of X75 in a 40×40 FFF field at 30 cm
depth (0.108 mm; the dose changes by 0.02 % over that distance) and the symmetry of a scan with 0.8 % noise (0.124 %), which
the program takes from the samples and the second calculation from a curve through them.

### The app in the browser

The web app runs the same program inside the browser, on other versions of Python, NumPy and SciPy (Pyodide). The same public
files were given to the app and to the command line: 6 MV profiles of two sessions (w2CAD), 40 FFF profiles with one file format
as the baseline and another as the measurement (w2CAD, RFA-300), and PTW files with FFF profiles, electrons and depth doses.
58 comparisons, 10,964 numbers: **none differs by more than a millionth**, and verdicts and warnings are the same. The PDF reports
(160 pages) hold the same words and numbers, except for one last digit of a value that lies on the boundary of rounding.

This test also showed that a file could get lost: it was added a few milliseconds after a calculation had started, and it was
missing from the list without a message. Streamlit empties its queue of outgoing messages at that moment, and with it the answer
to the upload request. In this window (1 to 14 ms) 10 of 23 files were lost before the correction and none of 38 after it.

### The Windows program

`gamma-analyzer.exe` contains its own Python and libraries. It was given the same public files as the app in the browser
(`tools/check_exe.py`): **all 28,819 numbers and texts of the 58 comparisons are the same** as those of the program in this
repository. The check also starts its app, reads the example as a browser does, and makes sure that other computers cannot reach it
and that no temporary files are left when it ends. GitHub repeats it for every build.

### Gamma: PyMedPhys

6 MV depth doses of two clinics (a TrueBeam and the linac of the University of Wisconsin), 2 %/2 mm, threshold 10 %. Both
programs got the same normalised curves; PyMedPhys searched in steps of 0.02 mm.

| Field (cm) | Global: here | PyMedPhys | Largest γ, both | Local: here | PyMedPhys |
|---|---|---|---|---|---|
| 3×3 | 100.00 % | 100.00 % | 0.986 | 37.87 % | 37.87 % |
| 4×4 | 100.00 % | 100.00 % | 0.579 | 46.20 % | 46.20 % |
| 6×6 | 100.00 % | 100.00 % | 0.704 | 38.50 % | 38.50 % |
| 8×8 | 100.00 % | 100.00 % | 0.718 | 47.49 % | 47.49 % |
| 10×10 | 100.00 % | 100.00 % | 0.459 | 70.68 % | 70.68 % |
| 20×20 | 100.00 % | 100.00 % | 0.330 | 94.11 % | 94.11 % |
| 30×30 | 100.00 % | 100.00 % | 0.850 | 99.14 % | 99.14 % |
| 40×40 | 99.71 % | 99.71 % | 1.408 | 99.71 % | 99.71 % |

The largest difference of any single γ value is 0.03 (global) and 0.05 (local). It shrinks with PyMedPhys' search step; the
calculation here is exact.

**These pairs also show why gamma alone is not enough.** The two linacs differ in PDD at 10 cm by up to 1.9 % (relative),
which is outside AERB's constancy tolerance for five of the eight fields, and gamma still passes nearly every point.

### Field edges and penumbra: pylinac

| Beam | Quantity | n | Mean difference | SD | Range |
|---|---|---|---|---|---|
| TrueBeam 6 MV FFF | inflection points (Hill fit, same samples and window) | 40 | 0.000 mm | 0.005 | −0.014 … +0.012 |
| TrueBeam 10 MV FFF | inflection points | 42 | 0.000 mm | 0.006 | −0.013 … +0.014 |
| Halcyon 6 MV FFF | inflection points | 30 | 0.000 mm | 0.007 | −0.014 … +0.014 |
| TrueBeam 6 MV | 50 % width | 30 | +0.001 mm | 0.007 | −0.009 … +0.017 |
| | 80–20 % penumbra | 60 | −0.013 mm | 0.021 | −0.087 … +0.008 |
| TrueBeam 15 MV | 50 % width | 30 | −0.003 mm | 0.017 | −0.064 … +0.027 |
| | 80–20 % penumbra | 60 | −0.010 mm | 0.012 | −0.048 … +0.017 |

Two differences in definition, so that nobody is surprised:

* pylinac's default Hill window is ±10 % of the field width; here it is ±8 mm. With the default, pylinac's inflection
  points of a 20×20 field lie 0.1–0.5 mm further inside.
* Flatness over the IEC area differed from pylinac's by up to 4.6 % for 4×4 fields. A calculation by hand from the samples
  agrees with the value here: pylinac rounds the evaluated region to its own samples.

### Reading PTW files: PyMedPhys

13 mcc files, 114 scans: the same number of scans and samples, and every position and value equal. PyMedPhys' reader could
not open two further files, which this program reads (27 and 4 scans).

---

## 3. Comparison with published results

**pymcc** prints results for its own files in its README:

| File | Quantity | Published | Here | Difference |
|---|---|---|---|---|
| 6 MV, 10×10 | PDD at 10 cm | 67.119 % | 67.117 % | −0.002 |
| | PDD at 20 cm | 38.524 % | 38.523 % | −0.001 |
| | TPR20,10 (estimate) | 0.6672 | 0.6672 | 0.0000 |
| | Surface dose | 47.713 % | 47.711 % | −0.002 |
| 6 MeV, 20×20 | R80 | 19.986 mm | 19.998 mm | +0.012 |
| | R50 | 23.788 mm | 23.792 mm | +0.004 |
| | Rp | 29.795 mm | 29.639 mm | −0.155 |
| | 50 % width, in-plane and cross-plane | 204.024, 203.394 mm | 203.990, 203.296 mm | −0.035, −0.098 |
| | Field centre, in-plane and cross-plane | 0.317, 0.499 mm | 0.313, 0.529 mm | −0.004, +0.031 |
| 6 MV array, 20×20 | 50 % width, the two diagonals | 276.497, 275.696 mm | 276.474, 275.713 mm | −0.022, +0.017 |

The practical range depends on how the steepest tangent is found. Against a third way, a sigmoid fitted to the whole
fall-off, Rp here differs by +0.05 mm on average (35 public electron curves, SD 0.11, range −0.35 to +0.21 mm).

**Varian's tables.** The TrueBeam data come with Excel tables. PDD at 5, 10 and 20 cm calculated here from the scans agree
with the tables within 0.14 % for 24 fields, and dmax lies in the range that the table gives for it. (One-off check; the
tables may not be passed on.)

---

## 4. Does it find a change of the beam?

This is what the program is for. Known changes were applied to real scans, with new random noise of 0.1 %, and the result was
compared with the original scan. AERB tolerances, gamma 2 %/2 mm:

| Real scan | Change applied | Reported | Gamma | Verdict | Out of tolerance |
|---|---|---|---|---|---|
| 6 MV FFF, 20×20 | Field 1 mm wider | +1.01 mm | 100 % | PASS | |
| | Field 2.5 mm wider | +2.51 mm | 100 % | **FAIL** | Separation of the inflection points, X60 |
| | Beam 1.5 mm to one side | centre +1.50 mm | 100 % | PASS | (warning: centre more than 1 mm off) |
| | Dose tilted by 0.5 % per 10 cm | symmetry +0.4 % | 100 % | PASS | |
| | Dose tilted by 2 % per 10 cm | symmetry +2.9 % | 100 % | **FAIL** | Symmetry, X90, X75 |
| 6 MV, 20×20 | Field 1 mm wider | +1.01 mm | 100 % | PASS | |
| | Dose tilted by 1 % per 10 cm | symmetry +1.3 % | 100 % | **FAIL** | Symmetry |
| 6 MV, 10×10, depth dose | PDD at 10 cm 0.5 % lower | −0.58 % | 100 % | PASS | |
| | PDD at 10 cm 1.5 % lower | −1.58 % | 100 % | **FAIL** | PDD at 10 cm, TPR20,10 |
| 6 MeV, depth dose | Range 3 % longer | R50 +2.97 % | 100 % | PASS | |
| | Range 5 % longer | R50 +4.97 % | 100 % | **FAIL** | R50 |

* **Gamma 2 %/2 mm passed 100 % of the points in every case.** The parameters find the change; gamma shows that the whole
  curve has kept its shape. Read both.
* **A result close to a tolerance can change with the noise.** With the FFF dose tilted by 1 % per 10 cm, X90 moves by 1.94 mm
  without noise and by 2.29 mm with it; the tolerance is 2 mm. Repeat a measurement that is just outside.

### Real scans, repeated after months and years

| Linac | Baseline | Repeated | Compared | Change | Gamma | Verdict |
|---|---|---|---|---|---|---|
| Varian UNIQUE, 6 MV profiles, 5×5 to 25×25 | commissioning 2019 | October 2020 | 10 | fields 0.4–0.7 mm narrower | 100 % | 10 PASS |
| | commissioning 2019 | June 2021 | 10 | fields 0.9–1.6 mm wider | 94.8–99.6 % | 9 PASS, 1 FAIL (gamma below 95 %) |
| Elekta Versa HD, 6 MV depth dose | acceptance 2017 | September 2025 | 1 | PDD at 10 cm −0.07 % | 100 % | PASS |
| 6 MV (DeepBeam), profiles and depth doses | May 2020 | December 2020 | 8 | fields −0.4 to +0.6 mm, PDD at 10 cm up to 0.24 % | 100 % | 8 PASS |

One clinic published depth doses of several Elekta linacs, repeated between 2015 and 2023. Every pair with the same set-up was
compared:

| | Pairs | R50, median and largest change | PDD at 10 cm, median and largest change | Verdict |
|---|---|---|---|---|
| The same linac again | 40 | 0.45 %, 1.5 % | 0.22 %, 0.7 % | 38 PASS, 2 FAIL (depth of the maximum) |
| Two different linacs | 120 | 1.9 %, 6.4 % | 0.35 %, 1.4 % | 90 PASS, 30 FAIL |

A linac agrees with itself much better than with its neighbour, and the program shows small changes that all scans of a session
have in common. What caused them is not published.

---

## 5. Do the results make physical sense?

**FFF field size.** AERB defines the field size of an FFF beam as the distance of the inflection points. It should be the
collimator setting projected to the depth:

| Beam, 10×10 to 40×40, all depths | n | Mean difference | SD | Range |
|---|---|---|---|---|
| TrueBeam 6 MV FFF | 20 | −0.08 mm | 0.35 | −0.80 … +0.46 |
| TrueBeam 10 MV FFF | 21 | −0.34 mm | 0.28 | −0.84 … +0.34 |
| Halcyon 6 MV FFF | 15 | −0.26 mm | 0.40 | −0.99 … +0.28 |

**Flattened beams.** The 50 % width is 1.2–1.6 mm larger than the projected setting (SD 0.4–0.6 mm) in three beams of two
linacs. The program warns from a difference of 3 mm or 4 % on.

**Beam type.** When a file does not say whether the beam is FFF, the shape of the profile decides from 10×10 on. On 116
profiles of known type: 114 right, none wrong, 2 left open with the request to enter the type.

**One scan in two formats.** Varian's 40 profiles of 6 MV FFF in w2CAD, and the RFA-300 copies made by somebody else's
converter, give the same results. This also confirms the order of the axes in both formats.

**Coarser sampling.** 56 public FFF profiles were thinned to steps of about 2 and 3 mm. Largest change of the field size:

| Method for the inflection point | 2 mm steps | 3 mm steps |
|---|---|---|
| Hill fit (default) | 0.20 mm | 0.37 mm |
| Local cubic | 0.40 mm | 0.82 mm |
| Maximum gradient | 1.88 mm | 1.95 mm |

---

## 6. What is still open

* **Comparison with PTW BeamScan's own analysis** of depth doses and electron beams. For FFF profiles a medical physicist found
  the values of AERB Table 1 to match for their own scans; the numbers were not recorded.
* **Left and right in IBA, w2CAD and Sun Nuclear files.** They do not say in which direction the axes run. Within one
  export path this does not matter.
* **Sun Nuclear text and the IBA scan table** were tested with one public file each.
* **A known fault of a real beam.** Repeated scans of real linacs were found, but none with a record of a fault or an adjustment;
  the known changes in section 4 were applied by calculation.
* **The depth at which AERB's electron limits hold** is our reading of the AERB format ([METHODS.md §2.4](METHODS.md)).
* **IEC 60976** was not available itself; its definitions were taken from the AERB documents and from NCS Report 33.

## 7. Problems that public data revealed

All were corrected, and each has a test. They are listed because the same questions are worth asking of any other
program.

| Found with | Problem | Now |
|---|---|---|
| Scans that end inside the field | An "edge" was found at the last sample, a wrong field size was reported, and the comparison passed with 100 % gamma | No field size, a warning that names the end of the scan, and the verdict INCOMPLETE. The same holds for an AERB limit that could not be checked |
| Profiles without a beam type | The old shape rule was wrong for 57 of 187 profiles (large fields, great depths) | Limits that depend on the field size: none wrong |
| Files with a wrong label | An FFF beam labelled "flattened" was analysed as such without comment | The shape is compared with the label, and the field width with the set-up (catches cm/mm, SSD, field size) |
| Beam type chosen for a mixed set of files | "FFF" also replaced what the files state: an electron depth dose was analysed as photons and R50 was not checked | Used only where a file states nothing; a type forced against the file gives a warning |
| Measured scans without a baseline | The overall verdict could read PASS without mentioning them | The verdict gives their number |
| RFA-300, w2CAD | In-plane and cross-plane exchanged; depth in different units; decimal commas | Read from the coordinates; order confirmed by independent programs |
| PTW arrays, electron files | Rows not read (chamber numbers), `MODALITY=EL` unknown; rows of an array paired with each other | Read; off-axis position, field centre and diagonal direction are part of the pairing rule |
| PTW axis directions | Not used: a left–right asymmetry could be compared mirrored | Opposite directions are mirrored, and a mirrored fit is noticed |
| Tables of output and wedge factors, detector maps | Read as depth doses | Refused |
| Electron depth doses | Rp up to 0.28 mm too deep | Within 0.05 mm on analytic curves |
| Electron profiles in air or deep | AERB's limits were applied at every depth | Only near dmax |
| Diagonal profiles | Flattened area too large | IEC 60976: twice the distance on diagonals |
| Unevenly spaced samples, fields below 5×5 | False alarms for noise and steps | Tests adapted to the spacing and the field size |
| Numeric dates such as 06/12/2012 | Day and month guessed | Not used, with a warning |
| Second calculation, a Halcyon scan joined from two halves | The window of the Hill fit lay around the steepest sample. One odd sample beside the edge moved the inflection point by 0.1 mm, and by up to 0.5 mm in a simulation, without a warning | The window follows the fitted edge; both calculations agree within 0.012 mm on all 88 FFF profiles |
| New files: Elekta linacs, BeamScan | `FILTER=WFF` (with flattening filter) was not known, and the program asked for the beam type | Read as flattened |
| New files: electrons | PTW writes the applicator into the wedge entry; it was reported as a wedge without an angle | Read as the applicator; another applicator than in the baseline is reported |
| New files: 60° wedges | "Check the field size" for 15 of 78 correct profiles: the thick side of the wedge moves the 50 % point inwards | Only gross errors are reported for wedged fields |
| New files: Eclipse | Open-beam depth doses with the depth in the first column were read as profiles at depth 0 | Read as depth doses, with a remark |
| The app in the browser | A file added within a few milliseconds of the start of a calculation was missing from the list, without a message | Streamlit's answer to the upload request is kept; no file is lost |
