# Methods as implemented, and the evidence for them

Version 0.1.0, 24 December 2026. This document describes what the code does. The protocol research behind it is in
[RESEARCH.md](RESEARCH.md), the file formats are in [FORMATS.md](FORMATS.md), and the results on published beam data and
against other programs are in [VALIDATION.md](VALIDATION.md).

The evidence on synthetic beams is reproduced by running `pytest`, and the evidence on published beams by
`python tools/validation_study.py`. Three surveys were made once, on all readable files of the public sources: the limits of the
shape test (§2.1), the rule for field edges (§2.5) and the left–right check (§6).

**Not a medical device.** The tool supports, and does not replace, the judgement of a qualified medical physicist.

---

## 1. Pre-processing (profiles and depth doses)

| Step | Implementation | Code |
|---|---|---|
| Clean-up | Sort by position, average duplicate positions, drop non-finite values; at least 5 points | `preprocess.prepare` |
| CAX value (profiles) | Least-squares quadratic through the samples with \|x\| ≤ 5 mm (≤ 20 % of the half-width for small fields; window widened ×1.5 until ≥ 5 points), evaluated at x = 0. A difference above 0.3 % from linear interpolation at 0 is warned. `P(x) = 100 · D(x) / D(0)` | `preprocess.cax_value` |
| Normalisation (depth doses) | `PDD(z) = 100 · D(z) / Dmax`, Dmax = maximum of the dmax fit (§4.1) | `depthdose` |
| Level crossings | First crossing walking outward from the CAX (profiles) or the deepest descending crossing beyond dmax (depth doses). The two samples that bracket the level are found first; the crossing is then located on a **local cubic spline** through up to four samples on each side (straight line if the spline does not bracket the level) | `edges.crossing`, `edges.deepest_crossing` |

**Why a spline.** On an FFF profile the 60 % level lies in the shoulder, where the curve bends sharply. A straight line
between samples cuts the corner:

| X60 crossing error, one side (FFF 20×20, erfc edge σ = 2 mm) | 0.5 mm steps | 1 mm | 2 mm | 3 mm |
|---|---|---|---|---|
| Linear interpolation | −0.018 mm | −0.054 | −0.281 | −0.131 |
| Local cubic spline (implemented) | 0.000 | 0.000 | +0.004 | −0.049 |

Over five FFF models (σ = 2–5 mm, 10×10 to 40×40) the X90, X75 and X60 widths are within **0.008 mm** of the
analytic truth at ≤ 2 mm sampling and within 0.04 mm at 3 mm (`test_profiles.py::test_fff_parameters_against_truth`,
`test_fff_at_3mm_sampling`). With 0.3 % noise the spline is as robust as the straight line (X60: SD 0.036 vs
0.029 mm).

---

## 2. Profiles

### 2.1 Which protocol is applied

| Beam (from the file, else from the shape of the profile, with a warning) | Analysis |
|---|---|
| FFF, nominal field ≥ 10×10 | AERB un-flat beam method (§2.2) |
| FFF, nominal field < 10×10 | AERB 2(c): the variation `100·(max − min)/(max + min)` over the IEC area is computed; ≤ ±3 % → flattened-beam method (§2.3), reported as `fff-small`; > ±3 % → un-flat method. A comparison analyses the measurement along the same path as its baseline |
| Flattened photons | IEC 60976 / AERB (§2.3) |
| Electrons | AERB/IEC (§2.4) |
| Wedged | 50 % field size and gamma only |

**FFF or flattened, when the file does not say so.** The dose at 70 % of the half-width (mean of both sides, in % of the
CAX value) is compared with a limit that depends on the width of the field. The limits lie midway between the two groups in
187 published profiles of known beam type:

| 50 % width | FFF: highest value | Flattened: lowest value |
|---|---|---|
| 95–125 mm | 93.6 % | 95.6 % |
| 125–170 mm | 90.6 % | 94.6 % |
| 170–240 mm | 85.6 % | 93.6 % |
| 240–330 mm | 81.3 % | 91.3 % |
| 330–520 mm | 75.5 % | 89.9 % |

Within ±0.7 % of the limit, and for fields narrower than 95 mm, the program does not decide: it analyses the beam as
flattened and asks for the beam type (`--beam`, `--set fff=yes`, or *Scans and pairing* in the app). These entries are used only
where the file states nothing; a single scan with a wrong label is corrected in the set-up table. When a scan covers one side
of the field only, that side and the width expected from the set-up are used.

The same test checks the label of a file: an FFF beam labelled as flattened, or the other way round, gives a warning.

### 2.2 FFF (AERB 2012 guideline and QA format §6)

| Output | Definition |
|---|---|
| IPL, IPR | Inflection point = maximum gradient of each penumbra (method in §2.5) |
| IP separation, centre | IPR − IPL; (IPL + IPR)/2 |
| RDV left/right | Profile value at each IP (from the curve the IP method fitted) |
| Penumbra left/right | \|x(1.6·RDV) − x(0.4·RDV)\| on each side (AERB "Pa"–"Pb"); not defined when 1.6·RDV is above 100 % |
| X90, X75, X60 | Full widths between the crossings of 90, 75, 60 % of the CAX value; each half-width is reported too |
| OAR ±30 mm | P(−30), P(+30), their mean |
| Symmetry | `100 · max over 0 ≤ t ≤ a of max[P(t)/P(−t), P(−t)/P(t)]`, `a` = half the IEC area of the IP separation (decision D2) |
| NCS-33 extras | Area symmetry, top position (≥ 15×15), gradient at each IP, profile at ±20/50/80 % of the half field |
| Information | 50 % width and centre |

### 2.3 Flattened photons (IEC 60976, AERB QA format §2.6 and §3.2)

| Output | Definition |
|---|---|
| Field width, centre | 50 % crossings |
| Penumbra | \|x(80 %) − x(20 %)\| each side |
| IEC area | Half-width `a = W/2 − dm`, dm = 10 mm (5 ≤ F ≤ 10 cm), 0.1·F (10–30 cm), 30 mm (> 30 cm). The row is chosen from the nominal field when known (so a 5×5 measuring 49.8 mm is still evaluated) |
| IEC area on a diagonal | `a = W/2 − 2·dm`, with dm from the side of the field |
| Flatness | `100 · Pmax/Pmin` within \|x\| ≤ a (samples plus interpolated end points) |
| Symmetry | as for FFF, over the IEC area |
| Vendor-style values | Variation over 80 % of the field, signed point-difference symmetry (R − L), area symmetry, maximum/CAX ("horns") |

**When flatness and symmetry are not evaluated** (flattened and FFF beams):

* The field is smaller than 5×5: IEC 60976 does not define the area.
* The field lies so far off the beam axis (asymmetric jaws, displaced field) that less than half of dm remains between the
  area and one field edge. The area is centred on the axis, so the numbers would describe the penumbra. A warning says so.

Such parameters are marked "n/a". A parameter that the protocol does define, but that could not be measured, is marked
"missing" (§6).

### 2.4 Electrons (AERB QA format §2.7)

90 %–50 % separation each side; symmetry over \|x\| ≤ min(\|x90L\|, x90R) − 10 mm; 80–20 % penumbra; 50 % width.

AERB gives limits for electron profiles, but no tolerance against a baseline. The limits hold near the depth of maximum dose
(for the 90–50 % separation AERB names the "IEC standard measurement depth"). Edges get wider with depth and in air, so the
program checks the limits only for profiles at a depth between min(1.5·E, 20) and min(2.45·E, 36) mm (E = nominal energy in
MeV), and the 90–50 % separation only for fields of 10×10 and larger. This range is our reading, chosen to include dmax at
every energy; the IEC text was not available. It is an assumption to confirm.

### 2.5 Inflection point (maximum gradient)

**The edge must be in the scan.** The steepest sample is looked for only where the dose falls as at a field edge: within
10 mm further out it must drop below 0.7 times its value. In published profiles the ratio is at most 0.58 at real edges (up
to 40×40, 30 cm deep), and at least 0.94 on the slope of an FFF profile inside the field. A scan that ends inside the field, or
in the middle of the penumbra, therefore gives no inflection point and no field size, and a warning names the place where the
scan ends.

Three methods are implemented; all start from the steepest sample (central differences, refined by a parabola). The window of the
Hill fit is then moved until it lies around the fitted inflection point itself, so that the result does not depend on the start:
one odd sample beside the edge would otherwise move it by up to 0.5 mm.

| Method | How | Option |
|---|---|---|
| **Hill** (default) | NCS Report 33 four-parameter Hill function `F(u) = d + a/(1 + (u/b)^c)` fitted to the samples within ±8 mm of the inflection point (widened to ≥ 8 points), in mirrored coordinates for the left edge; IP from the closed form `u = b((c−1)/(c+1))^(1/c)` | `--edge hill` |
| Local cubic | Least-squares cubic through the samples within ±1 edge width σ (σ = 2·P/(slope·√(2π)) at the steepest sample, clamped to 2–10 mm, ≥ 7 points), re-centred three times; IP where its second derivative is zero | `--edge cubic` |
| Derivative | Maximum of the central-difference gradient, parabola-refined | `--edge derivative` |

Hill and cubic are always both computed; if they differ by more than 0.4 mm a warning is printed.

**Evidence (analytic FFF profiles, worst case over five models, noiseless, sampling ≤ 2 mm):**

| Method | IP error | RDV error | AERB penumbra error | IP noise, 1 SD (0.3 % noise) |
|---|---|---|---|---|
| Hill | 0.17 mm, always inward | +1.5 % | 0.26 mm | 0.005–0.032 mm |
| Local cubic | 0.044 mm | 0.43 % | 0.07 mm | ≤ 0.07 mm |
| Derivative | 0.014 mm | 0.02 % | 0.012 mm | up to 0.55 mm (0.5 mm sampling) |

**Why Hill is the default although it is not the most accurate on analytic curves.** Constancy needs a method that gives the
same answer again. 56 published FFF profiles were thinned to steps of 2 and 3 mm, and the field size was calculated again:

| Method | Largest change, 2 mm steps | Largest change, 3 mm steps |
|---|---|---|
| Hill | 0.20 mm | 0.37 mm |
| Local cubic | 0.40 mm | 0.82 mm |
| Derivative | 1.88 mm | 1.95 mm |

A real penumbra has fine structure and noise, which a local method follows and the fit averages out. The constant offset of
about 0.15 mm cancels in a comparison. The Hill fit is also the published method (NCS-33).

**The Hill IP depends on the fit window.** pylinac's independent implementation, given the same samples and the same ±8 mm
window, agrees within 0.02 mm on synthetic and on published profiles. With pylinac's default window (±10 % of the field width,
±20 mm for 20×20) its IPs lie 0.1–0.5 mm further inside. Use the same method and window for the baseline and every later
measurement.

### 2.6 Noise and the "max" parameters

Flatness and symmetry are maxima over many points, so random noise raises them. Monte Carlo, 20×20 at 1 mm steps
(60 runs each):

| Noise (1 SD) | FFF symmetry | Flattened flatness | Flattened symmetry | X90 width (FFF), 1 SD | IP separation, 1 SD |
|---|---|---|---|---|---|
| 0.1 % | +0.39 % | +0.31 % | +0.37 % | 0.33 mm | 0.005 mm |
| 0.3 % | +1.15 % | +1.10 % | +1.14 % | 0.92 mm | 0.018 mm |

So the bias is about 3.5 × the noise. Water-tank profiles of 20×20 FFF fields that were published show 0.04 % noise, which
gives a bias of about 0.15 %. Compare scans of similar noise.

**X90 is a sharp test.** At the 90 % level the dose of a 20×20 FFF field falls by only 0.30–0.45 % per mm. An error of 0.5 %
in the CAX value, or a real change of 0.5 % in the shape, moves the X90 width by 2–3 mm, which is more than AERB's ±2 mm
(X75: 1.1–1.9 mm, X60: 0.1–0.8 mm). When only X90 is out of tolerance, look at the noise and at the CAX value first.

The noise is estimated from the residuals of quadratics through 7 neighbouring samples at their real positions, in the region
≥ 80 % (it reads 0.92–0.96 of the true value). A quadratic must not span more than 25 mm or 15 % of the field width: in a 2×2
field, 7 mm of the profile are already curved. Above 0.15 % the program warns, if flatness, symmetry or X90 were evaluated.

---

## 3. Gamma

Exact 1D gamma (Ju et al. 2008): for each reference point, the minimum over every segment of the linearly
interpolated evaluated curve of the distance in the space (x/DTA, D/ΔD), found in closed form (point to segment).
Reference = baseline; global ΔD = criterion × 100 % (curves in percent of CAX or Dmax); local ΔD = criterion × D_ref;
points below the threshold (default 10 %) are not counted; points outside the measured range are not evaluated and
are counted separately; γ ≤ 1 + 1e-9 passes. Pass rates are also given per region (in-field = central 80 % of the
field, penumbra, out-of-field; build-up, fall-off, tail for depth doses).

| Test | Result |
|---|---|
| V1 closed forms: identical curves; flat offset c (γ = c/ΔD); shifted ramp (γ = \|s·δx\|/√(ΔD² + s²Δd²)); moved step edge; local vs global; γ = 1 exactly | all within 1e-9 (`test_gamma.py`) |
| V2 brute force on a 0.001 mm grid, noisy shifted profiles, global and local | \|Δγ\| < 1e-3, and never above the brute-force value |
| V3 PyMedPhys 0.41 (`interp_fraction=1000`), 2/2, 1/1, 3/3 global and 2/2 local | γ within 0.002, pass rates within 0.5 % |

PyMedPhys searches shells of DTA/`interp_fraction`; at its default (10), local gamma on steep low-dose edges was
off by up to 2 in this test. The exact method has no such discretisation.

---

## 4. Depth doses

### 4.1 dmax

Maximum of a least-squares **quartic** through the contiguous samples ≥ 95 % of the highest sample (at least 9
points), located on a fine grid and refined by the root of the derivative. If the maximum falls on the window edge,
the highest sample is used with a warning. The highest sample is reported too.

| dmax error on analytic photon curves (4–18 MV-like, 0.5/1/2 mm) | Bias, noiseless | Worst SD, 0.2 % noise |
|---|---|---|
| Quadratic through ≥ 98 % (draft 0.1) | up to 1.25 mm (always deep) | 0.25 mm |
| Quartic through ≥ 95 % (implemented) | ≤ 0.25 mm (4 MV-like), ≤ 0.09 mm from 6 MV-like up | 0.32 mm |

A depth-dose peak is asymmetric (steep build-up, gentle fall-off); a parabola through its top leans deep. PDDs are
normalised to the fitted maximum, which is up to 0.16 % above the true one (4 MV-like at 2 mm steps), so PDD values
read up to 0.16 % low; this cancels in a comparison with a baseline analysed the same way.

### 4.2 Photon parameters

PDD at 5, 10, 20 cm (interpolated); PDD20,10; TRS-398 estimates `TPR20,10 = 1.2661·PDD20,10 − 0.0595` and
`TPR20,10 = −0.7898 + 0.0329·PDD10 − 0.000166·PDD10²` for 10×10 at SSD 100 cm only (with a note for FFF beams, for
which these flattened-beam relations are approximate); surface dose D(0.5 mm)/Dmax, with a warning when the file
names a thimble chamber.

### 4.3 Electrons

| Output | Definition | Evidence (6, 9, 15 MeV-like curves, 0.5/1 mm) |
|---|---|---|
| R90, R80, R50 | Deepest descending crossing beyond dmax | ≤ 0.06 mm (R90), ≤ 0.015 mm (R50) |
| R50 from I50 | TRS-398 Rev.1 Eq. 37 for ionisation curves | formula test |
| Rp | Tangent at the steepest descent intersected with a straight-line fit of the bremsstrahlung tail (beyond the tangent's zero + max(5 mm, 10 %)); if no tail was measured, the tangent's zero, with a warning | ≤ 0.05 mm |
| Dx | Tail line at Rp (decision D5); D(Rp + 100 mm) also when measured | within 0.03 % |
| R100 | dmax fit (§4.1) plus the depth range within 1 % of the maximum; a range over 10 mm is flagged | see below |
| z_ref, E0, Ep,0 | z_ref = 0.6·R50 − 0.1 (TRS-398). For information only: E0 = 2.33·R50 (TG-21 and older IAEA protocols; Rogers 1996, Eq. 21) and Ep,0 = 0.22 + 1.98·Rp + 0.0025·Rp² (cm, MeV; coefficients agree in several teaching texts, the ICRU original was not checked) | — |

**Steepest descent.** The slope at each sample is that of a cubic fitted at the real positions over ± half the distance between
R80 and R20 (at least ±2 mm, at least 6 samples). Differences between neighbouring samples would make single steps of a rounded
or unevenly sampled curve look steep, and a fixed window would flatten the short fall-off of low energies. On 35 published
electron curves Rp differs from that of a sigmoid fitted to the whole fall-off by +0.05 mm on average (SD 0.11 mm).

On a 15 MeV-like curve the dose stays within 1 % of its maximum over more than 20 mm, and the fitted R100 was 2.5 mm
from the analytic maximum. No smooth fit locates such a peak better under noise, so the tool reports the plateau
and recommends R50 and Rp as the range parameters.

---

## 5. Data-quality checks

Warnings are printed with every analysis and comparison; none of them changes a number.

| Check | Rule |
|---|---|
| Steps and spikes ("glitches") | A quadratic-plus-step model is fitted to 6 samples on each side of every gap, at their real positions: inside the field up to max(15 mm, 10 % of the width) from the edge and over at most 25 mm, or from dmax + 10 mm (photons) / dmax to R80 (electrons) in a depth dose. Steps above max(8 × their random error, 0.2 %) are reported. 0 false alarms in 100 smooth curves with 0.1 % noise; a 0.3 % step is found at the right position and size |
| Reference chamber | (max − min)/mean of the reference signal above 1 % |
| Noise | Profiles above 0.15 % (§2.6); depth doses above 0.5 % |
| Beam label | The label (FFF or flattened) does not fit the shape of the profile (§2.1) |
| Field width | The measured width does not fit the set-up. Photon profiles on the main axes: more than 3 mm or 4 % (the larger one) from the field size projected to the depth. Electrons: outside 0.7–1.5 times, wedged fields: outside 0.7–1.3 times, diagonals: outside 0.5–1.1 times, no SSD or depth: outside 0.7–1.6 times. Finds a wrong field size, SSD, isocentre distance, depth or unit (cm/mm), and exchanged field sides |
| Depth unit and energy | Photons: dmax outside 3–45 mm. Electrons: 2.33·R50 outside 0.6–1.4 times the nominal energy |
| Scan range | The profile does not reach 20 % on both sides, or the field edge is not in it; the depth dose ends before 5, 10 or 20 cm |
| Sampling | Penumbra sampled at more than 1 mm; CAX window widened |
| Scanner processing | `CORRECTIONS=` in an mcc scan (e.g. `SMOOTHED_CORR`): baseline and measurement should be processed alike |
| Set-up | Off-axis scans, scan angle, wedge, field centre > 1 mm off the CAX |
| Detector | Surface dose with a thimble chamber |

---

## 6. Comparison with the baseline

**Pairing.** A measurement is compared only with a baseline scan of the same curve type, modality, energy (±0.05), FFF flag, field
size (±1 mm each axis), depth for profiles (±0.5 mm), SSD (±1 mm), wedge, off-axis position (±1 mm), field centre (±1 mm) and,
for diagonals, direction (±2°). If several match, the one with the fewest other differences is taken, then the most recent.
Differences in machine, detector, EPOM, electron applicator, gantry and collimator angle, processing and measurement order are
reported and do not block. A pair that breaks the rule is compared only on request (`--force`, or by hand in the app), and the
report says so.

**Left and right.** PTW files state the direction of each axis. If the two scans run in opposite directions, the measurement is
mirrored, and the report says so. Files of IBA, w2CAD and Sun Nuclear do not state it. The program therefore also compares
the two profiles with left and right exchanged: if the mean difference in the field is above 0.3 % and at least halves that
way, a warning asks you to check. "Swap left/right" in the app and `--mirror` on the command line exchange the sides of the
measurement. In 40 published pairs of scans of the same field this warning gave no false alarm.

**Tolerances** (`protocols/aerb.py`): AERB values as deviations from the baseline; percent tolerances as relative change by
default (decision D1, `--percent points` for percentage points). Where AERB defines a tolerance for one field size only, it is
applied to the others too, with a remark.

**Acceptance limits:** AERB limits on the value itself (flatness ≤ 106 %, symmetry ≤ 103 %, …) under the stated conditions, for
scans through the beam axis. Only the measurement counts for the verdict; the baseline is checked for information.

**Status of a parameter**

| Status | Meaning |
|---|---|
| pass, fail | Compared with its tolerance |
| missing / not measured | It has a tolerance or an AERB limit, but could not be measured in the baseline, the measurement or both: the scan ends too early, or the edge is not in it |
| n/a | The protocol does not define it for this set-up (flatness below 5×5, TPR20,10 for fields other than 10×10), or it has no tolerance and no value |
| info | No tolerance |

**Verdict**

| Verdict | Condition |
|---|---|
| FAIL | A tolerance or an acceptance limit is exceeded, or the gamma pass rate is below the action level (95 %, decision D3) |
| INCOMPLETE | Nothing fails, but a parameter is missing |
| PASS | Everything that applies was evaluated and is within its limits |

Gamma is calculated at the baseline points inside the measured range. Without the verdict INCOMPLETE, a scan that ends inside
the field would pass: gamma would be 100 %, and there would be no field size to fail.

---

## 7. Measured beams

Results on 1,592 published scans, the comparison with PyMedPhys, pylinac, a second calculation and published values, and the
effect of known changes of a beam on real scans are in [VALIDATION.md](VALIDATION.md). The comparison with PTW BeamScan's own
analysis of the same scans (V8): a medical physicist found the values of AERB Table 1 to match for their own FFF profiles; the
numbers were not recorded. Depth doses and electrons are still open.

To check the program on your own scanner software, put your exports into `tests/data/local/` (ignored by git) and follow
[tests/README.md](../tests/README.md#real-scans-never-committed).

---

## 8. Web app, figures and the PDF report (Phase 2)

The app, the report and the command line call the same functions (`compare`, `analyze_profile`,
`analyze_depth_dose`), so a result does not depend on where it is viewed. `tests/test_app.py` checks that the app
shows the library's verdicts, pass rates and failure counts for the shipped example, also after the settings change.

**Where the files go.** In the browser version on GitHub Pages the app runs on Pyodide (Python compiled to
WebAssembly, via stlite): files are read in the visitor's browser and never uploaded. Run locally
(the Windows program `gamma-analyzer.exe`, or `gamma-analyzer app`), the files go to a local Streamlit server that only this
computer can reach, are kept in memory for the session and are not written to disk. Results are cached by file content and settings, so changing tabs does not recompute them.

**FFF profiles in the form of AERB's 2012 guideline** (app and report, `aerb_form.py`):

* *Figure 1:* IPL and IPR, the line through each inflection point, Pa and Pb at 1.6 and 0.4 × RDV, S, E and h. *Figure 2:* X90, X75
  and X60. The measurement is marked; the baseline is drawn behind it.
* *Table 1* has the guideline's columns, with one row for the baseline and one for the measurement. X90/X75/X60 are given as the full
  width (QA format 6.9–6.11) with the distances left and right of the axis below it (guideline 2(f)(iii)). Penumbra and distances
  are judged on each side; a cross marks a value out of tolerance. The tolerances shown are the ones applied.
* S and E are drawn where the gradient has fallen to half of its maximum. AERB does not define them numerically, and no result uses
  them: the inflection point follows its mathematical definition (§2.2), not the h/2 approximation.
* FFF fields below 10×10 that are evaluated as flattened beams (AERB 2(c)) have no inflection points: the result says that the
  figures and the table do not apply.

**Figures** (the same three panels in the app and the report, on the baseline's positions):

* *Overlay*: baseline (blue) and measurement (orange), each normalised as for the gamma analysis (profiles to the
  CAX value, depth doses to the maximum). With "centre each profile" both are drawn on the field-centre axis, as
  gamma saw them.
* *Dose difference*, measured − baseline in % of the normalisation value. The axis spans ±1.15 × the largest
  difference at evaluated points, at least ±1.5 × the dose criterion, at most ±10 %; larger values are drawn at
  the limit (the PDF marks them with triangles). The ±criterion lines are shown for global gamma only, because
  a local criterion is not a constant line.
* *Gamma*, with the γ = 1 line, drawn only at the evaluated points (inside the measured range and above the
  low-dose threshold), so every gamma value shown counts in the pass rate. The axis ends at 1.1 × the largest
  gamma, between 1.5 and 3. Failing points (γ > 1) are red and counted in the legend.
* Colours: the categorical pair was checked with the colour-vision-deficiency validator of the chart guidelines
  used for this project (light and dark backgrounds); the light-mode orange is below 3:1 contrast on white, so
  every chart also has a legend and a table view. Status colours appear only with a word (pass, FAIL, INCOMPLETE).

**Tables.** Values are rounded for display only: 2 decimals for mm and %, 3 for ratios such as PDD20,10. Verdicts
use the unrounded values, and the CSV/JSON exports carry 6 significant digits.

**PDF report** (`comparison_report`, `analysis_report`; matplotlib, A4):

* Page 1: title, institution and logo; machine, dates and files of the measurement and the baseline; gamma criteria and
  action level; the tolerance convention, with every tolerance changed in the app listed by name and old value; the FFF edge
  method; the overall verdict (FAIL if one comparison fails, else INCOMPLETE if one is incomplete, else PASS); a summary row
  per comparison with the reasons for each failure and the missing parameters; measurements without a baseline and why;
  comments; lines for "Measured by", "Reviewed by (qualified medical physicist)" and the signature.
* One section per comparison: verdict, files and dates, the method, the figure, the gamma table (main criterion
  with the action level, 1 %/1 mm and 3 %/3 mm for information, pass rates by region), the parameters with a
  tolerance (baseline, measured, deviation, tolerance and its source, result), the AERB acceptance limits on both
  scans, the other parameters, and the warnings and notes.
* Every page carries the disclaimer, the software version and "page i of n". The report is reproducible: the same
  results and creation time give the same file, byte for byte. The PDF dates are written in UTC because
  matplotlib writes zone offsets that are not whole hours incorrectly (India's +05:30 became `+05'1800'`).
* A logo that cannot be read as an image is left out with a note on the first page; it does not stop the report.

**Example data.** `src/gamma_analyzer/examples/` holds synthetic files written by `tools/make_examples.py` from the
analytic models of the test suite (fixed seed; `tests/test_site.py` checks that the shipped files are the ones the
script writes). They are not measurements of any machine. The measured in-plane FFF field is 3 mm wider than the
baseline: gamma 2 %/2 mm passes 100 % of the points, but the inflection-point separation (+2.98 mm) and the X60
width (+2.57 mm) are outside the AERB ±2 mm, so the comparison fails. That is the case for reporting both.
