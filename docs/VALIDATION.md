# Validation with published beam data

Synthetic beams show that the formulas are right ([METHODS.md](METHODS.md)). They do not show that the program copes with
real files. For that, it was run on beam scans that hospitals, manufacturers and other software projects have published,
and its results were compared with independent programs and with published values. 21 December 2026, version 0.1.0.dev0.

**What this does not replace:** a comparison with your own scanner software on your own scans, before you rely on the
results. See [What is still open](#6-what-is-still-open).

**Repeat it yourself**

```
pip install -e ".[dev,validation]"           # PyMedPhys 0.41, pylinac 3.51
python tools/fetch_public_data.py --varian   # 43 files, 7 MB
pytest tests/test_public_data.py             # the tests on these files
python tools/validation_study.py             # prints the comparisons below, about two minutes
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
1,289 scans in 149 files. None stopped the program. 61 scans were not analysed, with a reason: 40 array rows with fewer than 5
samples, 18 without signal on the beam axis (array rows outside the field), 3 that do not cover the axis. 23 files were refused
as a whole: tables of output and wedge factors, detector maps, and formats that are not supported.

---

## 2. Comparison with independent software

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
| TrueBeam 6 MV FFF | inflection points (Hill fit, same samples and window) | 40 | −0.001 mm | 0.005 | −0.014 … +0.012 |
| TrueBeam 10 MV FFF | inflection points | 42 | 0.000 mm | 0.007 | −0.013 … +0.014 |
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

---

## 5. Do the results make physical sense?

**FFF field size.** AERB defines the field size of an FFF beam as the distance of the inflection points. It should be the
collimator setting projected to the depth:

| Beam, 10×10 to 40×40, all depths | n | Mean difference | SD | Range |
|---|---|---|---|---|
| TrueBeam 6 MV FFF | 20 | −0.08 mm | 0.35 | −0.79 … +0.46 |
| TrueBeam 10 MV FFF | 21 | −0.34 mm | 0.28 | −0.84 … +0.34 |
| Halcyon 6 MV FFF | 15 | −0.26 mm | 0.40 | −0.99 … +0.27 |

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

* **Comparison with PTW BeamScan's own analysis** of depth doses and electron beams. For FFF profiles a medical physicist found the FFF values of AERB Table 1 to match for their own scans; the numbers were not recorded.
* **Left and right in IBA, w2CAD and Sun Nuclear files.** They do not say in which direction the axes run. Within one
  export path this does not matter.
* **Sun Nuclear text and the IBA scan table** were tested with one public file each.
* **A real change of a real beam.** No public pair of scans "before and after" was found; the changes in section 4 were applied
  by calculation.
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
