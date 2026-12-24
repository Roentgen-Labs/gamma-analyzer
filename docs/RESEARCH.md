# Gamma Analyzer — research and design specification

**Status:** version 0.5, 24 December 2026, for release 0.1.0. Phase 1 (library, readers, gamma, verification tests, CLI) and Phase 2
(web app, PDF report, browser build for GitHub Pages) are implemented. Where the implementation departs from draft
0.1 the text below is corrected and marked *(Phase 1)* or *(Phase 2)*; the evidence for each change is in
[METHODS.md](METHODS.md). The program was then tested on published beam data ([VALIDATION.md](VALIDATION.md)); the
changes that followed are listed below.
**Project:** Roentgen Labs, repository `Roentgen-Labs/gamma-analyzer`.

> **Changes made while implementing Phase 1** (details and numbers in METHODS.md)
> 1. Level crossings use a local cubic spline instead of a straight line between samples: linear interpolation was
>    off by up to 0.57 mm (X60 of an FFF profile sampled at 3 mm); the spline keeps every width within 0.01 mm at
>    ≤ 2 mm sampling.
> 2. dmax: quartic fit through the samples ≥ 95 % of the maximum, not a quadratic through ≥ 98 % (which was biased
>    0.6–1.4 mm deep on analytic curves).
> 3. The Hill fit stays the default IP method (most reproducible on measured profiles). It sits 0.12–0.17 mm inside the
>    true maximum gradient of an erfc-shaped edge; a local-cubic IP (within 0.05 mm of the truth) is the cross-check,
>    with a warning above 0.4 mm. pylinac's independent Hill fit agrees within 0.02 mm when given the same window.
> 4. New data checks: steps/spikes in the curve (glitch detector), scanner-side processing (`CORRECTIONS=` in mcc
>    files), and a noise warning for profiles above 0.15 %, because noise raises max-based flatness and symmetry by
>    about 3.5 × the noise level.
> 5. Electron R100 is reported with the depth range within 1 % of the maximum; a plateau wider than 10 mm is
>    flagged, as the position of a flat peak is uncertain by several millimetres.
> 6. The readers live in `gamma_analyzer/readers/` (not `io/`).
>
> **Changes made while implementing Phase 2** (METHODS.md §8)
> 1. The web app is first of all the browser version on GitHub Pages (stlite: Streamlit on Pyodide), so a
>    hospital's scans never leave the physicist's computer; the same app runs locally with `gamma-analyzer app`.
>    It needs Streamlit ≥ 1.51 locally (`st.altair_chart(width=...)`); the browser version runs Streamlit 1.65 on
>    Python 3.14.
> 2. The PDF report is drawn with matplotlib (already needed for the figures), not a separate PDF library. Its
>    first page lists every tolerance changed from the AERB values, with the old value.
> 3. The app ships a synthetic example (an FFF field 3 mm wider than at commissioning: gamma passes, the AERB
>    field-size parameters fail), so the tool can be tried without real data.
> 4. Interactive charts (Altair) and the report figures share one colour rule: baseline blue, measurement orange,
>    derived quantities in ink, red only for failing gamma points, always with a legend and a table view.
>
> **Changes made after the test with published data** (VALIDATION.md §7)
> 1. A field edge must be in the scan (METHODS.md §2.5), and a comparison in which something could not be measured is
>    INCOMPLETE, not a pass (§6).
> 2. The shape test for unlabelled beams depends on the field size (§2.1), and the label, field width and depth unit are
>    checked against the data (§5).
> 3. The pairing rule includes the wedge, the off-axis position, the field centre and the direction of a diagonal; opposite
>    axis directions are mirrored (§6).
> 4. Rp uses a slope fitted over the width of the fall-off (§4.3).
> 5. AERB's electron limits apply near dmax only (§2.4). The IEC flattened area on diagonals ends 2·dm before the edge (§2.3).
> 6. The window of the Hill fit follows the fitted inflection point, so that one odd sample cannot move it (§2.5).

This document is the basis for building the tool. It records which protocol each calculation follows, the exact
formula behind every reported number, the choices still open, and how the software will be verified before a
physicist relies on it. Items marked ⚠ could not be checked against the primary text. Three are left in version 0.1.0, and
none of them changes a result silently: the depth at which AERB wants electron flatness measured (named in the limit that the
program shows), which of two definitions of the X-ray contamination AERB means (both are reported), and the full conversion of
ionisation curves (not implemented; R50 is converted by TRS-398 and a note says so).

---

## 1. What the tool does

A medical physicist uploads water-phantom scans (beam profiles and depth-dose curves) and selects a **reference**:
normally the commissioning (baseline) data of the same beam. For every measured scan the tool:

1. finds the matching reference scan (same machine, energy, flattened/FFF, field size, depth, SSD, curve type);
2. computes the beam parameters of both scans with the protocol that applies (AERB for FFF beams, AERB/IEC 60976
   for flattened beams, AERB/IEC for electrons);
3. reports each parameter with its baseline value, the deviation and the AERB tolerance, as pass or fail;
4. runs a 1D **gamma analysis** of the measured curve against the reference, with the dose-difference curve;
5. writes a report (PDF, CSV, JSON) and, optionally, stores the result so drift since commissioning can be trended.

**Out of scope for version 1:** absolute dosimetry (output), 2D arrays and EPID images, wedged-field flatness and
symmetry (wedged profiles get gamma only), TPS dose-plane comparison.

**Not a medical device.** Like trs398-calibrator, the tool supports the physicist's judgement and does not replace it.

---

## 2. Decisions at a glance

| Topic | Decision (proposed) | Basis |
|---|---|---|
| FFF profile analysis | AERB method: inflection-point (IP) separation, X90/X75/X60 lateral widths, penumbra between 1.6×RDV and 0.4×RDV, IEC symmetry, OAR at ±3 cm | AERB 2012 FFF guideline; AERB linac QA format §6 |
| How the IP is found | "Mathematical definition" = maximum gradient. Default: 4-parameter Hill fit of each penumbra (NCS-33); the derivative maximum is computed as a cross-check | AERB 2012; NCS Report 33 |
| Flattened photon beams | IEC 60976 flatness (Dmax/Dmin within the flattened area) and symmetry (max D(x)/D(−x)); 80–20 % penumbra; 50 % field size. Vendor variants shown alongside for comparison with vendor reports | AERB linac QA format §2.6; IEC 60976 |
| Electron beams | AERB/IEC: 90 %–50 % separation each side, symmetry >1 cm inside the 90 % line, 80–20 % penumbra; PDD: R100, R90, R80, R50, Rp, Dx, Ds, E0, Ep,0 | AERB linac QA format §2.7; TRS-398 |
| Gamma | Exact 1D gamma (geometric point-to-segment, Ju et al. 2008); reference = baseline; global; 2 %/2 mm; 10 % threshold; 1 %/1 mm and 3 %/3 mm shown too | Low 1998; Low & Dempsey 2003; TG-218 |
| Tolerances | AERB values, deviation from baseline; every tolerance editable per institution | AERB linac QA format |
| Stack | Python library + CLI + Streamlit app that also runs in the browser from GitHub Pages (stlite), PDF report — same pattern as trs398-calibrator | Roentgen Labs conventions |

---

## 3. Protocol basis

### 3.1 AERB (India) — the governing documents

| Document | What it gives us |
|---|---|
| **AERB, *Quality Assurance/Acceptance Test for Un-flat (FFF) beam*, Radiological Safety Division, 2012** ([PDF](https://www.aerb.gov.in/images/PDF/Guidelines_for_Un-flat_Beam.pdf)) | The FFF method: inflection points, degree of un-flatness (X90/X75/X60), penumbra by RDV, symmetry by flat-beam methods, OAR, PDD, TPR20/10, Table 1 tolerances, daily and monthly QA |
| **AERB QA format "Medical Linear Accelerator"** (eLORA spreadsheet, [xlsx](https://www.aerb.gov.in/images/PDF/Medical_Linear_Accelerator.xlsx), linked from the [AERB radiotherapy page](https://www.aerb.gov.in/english/regulatory-facilities/radiation-facilities/application-in-medicine/radiotherapy)) | Acceptance limits for flattened photons (§2.6) and electrons (§2.7), constancy for IMRT/SRS/VMAT (§3–5), and the **FFF table §6** with tolerances relative to baseline |
| **Sahani G, Sharma SD, Dash Sharma PK, et al. *Acceptance criteria for flattening filter-free photon beam from standard medical electron linear accelerator: AERB task group recommendations*. J Med Phys 2014;39(4):206–211** ([PMC4258727](https://pmc.ncbi.nlm.nih.gov/articles/PMC4258727/)) | The task-group paper behind the 2012 guideline; states that FFF symmetry follows IEC 60976, reviews the renormalisation-based definitions of Fogliata et al. 2012 and recommends simpler, easily implemented ones |
| **AERB Safety Code AERB/RF-MED/SC-1 (Rev. 1), 2011** ([PDF](https://aerb.gov.in/images/PDF/CodesGuides/RadiationFacility/MedicalApplicationsInvolvingRadiation/4.pdf)) | Penumbra limit for a 10×10 field: 1.0 cm (photons), 1.5 cm (electrons); linac QA frequencies: PDD/TPR, flatness and symmetry constancy monthly; off-axis factor constancy annually |
| AERB task group on revised acceptance criteria, slides (Smriti Sharma, AERB, 2018) | Confirms the photon/electron test list used in the QA format |

#### AERB FFF method (2012 guideline + QA format §6)

Measured for each un-flat energy:

* **Beam energy:** TPR20/10 for a 10×10 cm collimator setting.
* **Surface dose:** 10×10 and 20×20, compared with the flattened beam of the same nominal energy.
* **Fields smaller than 10×10:** field size, penumbra, flatness and symmetry are evaluated **as for a flattened beam**
  (IEC flat region = field width minus 1 cm each side, e.g. central 3 cm for 5×5). If the flatness of such a field
  exceeds ±3 %, the un-flat criteria are used instead.
* **OAR** at ±3 cm from the central axis, 10 cm depth, 10×10.
* **Depth dose** for 5×5, 10×10, 20×20: depth of maximum dose (dm) and PDD at 10 cm.
* **Beam profiles: 20×20 at 10 cm depth, isocentric (SAD) set-up**, along both major axes:
  * **Field size** is defined by the collimator setting; for constancy the **lateral separation between the left and
    right inflection points (IPL, IPR)** is recorded.
  * **Inflection point:** found by its mathematical definition (maximum gradient). As a practical approximation it is
    the point halfway up the steep part of the penumbra (between its start S and end E).
  * **Symmetry:** by the methods for flattened beams (IEC 60976 per the task-group paper).
  * **Degree of un-flatness:** the profile's width at the 90 %, 75 % and 60 % dose levels (X90, X75, X60). The QA
    format calls these "lateral width at 90 % dose level"; the guideline text speaks of the distance from the central
    axis on either side. The tool reports **both**: the full width (the AERB table value) and the left and right
    half-widths.
  * **Penumbra:** the dose at the IP is the reference dose value **RDV**. Pa and Pb are the points at **1.6×RDV** and
    **0.4×RDV**; their lateral separation on each side is the penumbra.
* **Frequency:** the values in Table 1 are the baseline; periodic QA is **monthly**. Daily: TPR20/10 (10×10), OAR at
  ±3 cm (10×10), and profiles of 20×20 with an array.

**AERB FFF tolerances (QA format §6; deviation from baseline unless marked \*):**

| # | Parameter | Field | Tolerance |
|---|---|---|---|
| 6.1 | TPR20/10 | 10×10 | 2 % |
| 6.2 | Difference in % surface dose, flat vs un-flat beam | 10×10, 20×20 | ≤ 10 %\* (absolute) |
| 6.3–6.4 | OAR at ±3 cm, 10 cm depth, cross-plane and in-plane | 10×10 | 2 % |
| 6.5 | Depth of dose maximum dm | 5×5, 10×10, 20×20 | ±2 mm |
| 6.6 | PDD at 10 cm | 5×5, 10×10, 20×20 | 2 % |
| 6.7 | Symmetry | 20×20 | 2 % |
| 6.8 | Separation between IPL and IPR | 20×20 | ±2 mm |
| 6.9–6.11 | X90 %, X75 %, X60 % lateral widths | 20×20 | ±2 mm |
| 6.12 | Penumbra (Pb − Pa) | 20×20 | ±2 mm |

The "2 %" cells are percent-formatted in the spreadsheet. Whether they mean a relative change or a change in
percentage points is not stated (decision **D1**, section 12).

**AERB acceptance limits, flattened photons (QA format §2.6):** flatness at 10 cm depth, isocentric, 5×5 to 30×30:
**≤ 106 %**, larger than 30×30: **< 110 %**; symmetry **≤ 103 %**; penumbra 10×10 at dmax **≤ 10 mm**; surface dose
(30×30, D0.5 mm/Ddmax) ≤ 70 % (4 MV), ≤ 60 % (6 MV), ≤ 50 % (8–18 MV); typical dmax 1.0/1.5/2.3/2.9/3.2 cm
(±0.2 cm) and PDD10 63.0/67.5/73.0/77.0/79.0 % (±2 %) for 4/6/10/15/18 MV; TPR20/10 typical 0.626/0.677/0.731/0.763/0.775
(±3 %); energy stability ±1 %. Constancy for IMRT/SRS-capable linacs: flatness and symmetry ±1 %, PDD and TPR 1 %.

**AERB acceptance limits, electrons (QA format §2.7):** flatness as the **90 %–50 % separation on either side ≤ 10 mm**
(at the IEC standard measurement depth, 10×10 and the largest applicator); symmetry at dmax, SSD set-up, **maximum ratio
of doses at symmetrical points more than 1 cm inside the 90 % isodose ≤ 1.05**; penumbra at dmax (10×10) ≤ 15 mm; dmax
±2 mm of the manufacturer value; X-ray contamination < 4 % (≤ 6 MeV), < 5 % (6–15 MeV), < 10 % (> 15 MeV); Ep,0 for
20×20 quoted from the beam data; R50 against the manufacturer value; R50 stability ±4 %.

### 3.2 IEC 60976 (flattened beams)

IEC 60976:2007 is paywalled; its definitions reach us through AERB (which adopts them) and NCS Report 33 (which
tabulates the flattened area). The flattened area along a major axis is the field width F minus dm on each side:

| Field size F | dm (major axes) | dd (diagonals) |
|---|---|---|
| 5 cm ≤ F ≤ 10 cm | 1 cm | 2 cm |
| 10 cm < F ≤ 30 cm | 0.1 F | 0.2 F |
| F > 30 cm | 3 cm | 6 cm |

* Flatness (IEC) = 100 × Dmax / Dmin within the flattened area.
* Symmetry (IEC) = 100 × max[D(x)/D(−x)] over symmetric pairs within the flattened area.
* Field size: distance between the 50 % points. Penumbra: distance between the 80 % and 20 % points.
* ⚠ The IEC "standard measurement depth" for electron flatness is referenced by AERB but not available to us; the tool
  reports the depth of each scan and asks the user to confirm it.

### 3.3 NCS Report 33, *Beam parameters* (Netherlands, prepublication 29 July 2020)

([PDF](https://radiationdosimetry.org/files/Prepublication_-_NCS_Report_33_Beam_parameters_V2020-07-29.pdf))
A vendor-neutral framework for flattened and FFF beams. We use it for **robust numerics**, not as a second protocol:

* **Field edge = inflection point** of a 4-parameter Hill (4PL) fit of each penumbra, after normalising to the value
  at the origin: `F(x) = a / (1 + (x/b)^c) + d`, inflection at `x = b·((c−1)/(c+1))^(1/c)`.
  Fit range: about 8 mm around the edge for 0.5 mm water-tank data, 24 mm or more for a 3 mm array, and at least
  8 points. Linear interpolation of array data shifts the field size by up to 0.4 mm depending on detector
  position; the fit removes this.
* **FFF penumbra** = distance between 0.4× and 1.6× the dose at the inflection point — **identical to the AERB
  definition** (the IP plays the role of the 50 % level, so 0.4× and 1.6× are the 20 % and 80 % points).
* In-field area (IFA) = flattened area of IEC (table above), centred on the origin, from the **nominal** field size.
* Symmetry (area) = 2 × (Sum_left − Sum_right) / (Sum_left + Sum_right) × 100 % within the IFA (signed).
* **Top position** (FFF only): vertex of a 2nd-order polynomial fitted over the central 5 cm; not for fields smaller
  than 15×15 cm.
* Penumbra steepness at the IP, in %/mm.
* Profile evaluation points: profile values at 20 %, 50 %, 80 % of the distance from the origin to the nominal edge.
* The measuring device's origin must sit on the collimator axis within 0.5 mm (preferably 0.2 mm): an offset goes
  straight into the edges and the top position.

### 3.4 Other references and why they are not the primary method

* **Fogliata et al., Med Phys 2012;39:6455** (unflatness, slope, peak position after renormalising the FFF profile
  to the matching flattened beam). The AERB task group reviewed it and chose simpler definitions; the
  renormalisation also needs machine-specific factors tied to a flattened beam (NCS-33's criticism; Halcyon has no
  flattened beam). Not implemented in version 1; can be added as informative output later.
* **AAPM TG-142 / TG-198:** routine constancy of photon flatness and symmetry ±1 % from baseline, evaluated over the
  central 80 % of the field (TG-198, Hanley et al. 2021). Shown as context only; AERB governs.
* **pylinac** field analysis: offers Varian, Elekta and Siemens protocols and Hill-fit edges; used as an independent
  cross-check in testing (section 9).

---

## 4. Profile analysis — exact definitions

Notation: `x` = off-axis position in mm, `x = 0` is the central axis (CAX, the tank origin on the collimator axis).
`D(x)` = measured signal. All crossing points are found **walking outward from the CAX** (first crossing on each
side), bracketed between two samples and located on a **local cubic spline through up to four samples on each side**
*(Phase 1; draft 0.1 said linear interpolation)*. No smoothing and no symmetrisation by default.

### 4.1 Pre-processing (all beams)

1. Sort by position; average duplicate positions; reject non-finite values; convert units to mm.
2. **Normalisation value D(0):** least-squares quadratic fit to the samples with |x| ≤ 5 mm, evaluated at 0 (reduces
   single-point noise). Linear interpolation at 0 is computed as a check; a difference over 0.3 % raises a warning.
   `P(x) = 100 · D(x) / D(0)`.
   *Why this matters:* on 20×20 FFF profiles (TrueBeam 6 and 10 MV, Halcyon) the dose falls by only 0.30–0.45 %/mm at the
   90 % level, so a 0.5 % error in D(0) changes the X90 width by 2–3 mm — more than the ±2 mm AERB tolerance (X75:
   1.1–1.9 mm, X60: 0.1–0.8 mm). The X90 check is in effect a check of the dose near ±50 mm relative to the CAX to a few
   tenths of a percent, so the CAX value must be robust and its noise is reported.
3. **Centring: off by default.** Symmetry, OAR and edges refer to the CAX. The field centre offset is always reported,
   with a warning above 1 mm (AERB jaw-symmetry tolerance). Centring can be switched on for the gamma comparison only,
   and the applied shift is printed in the report.
4. Smoothing: off by default; optional Savitzky–Golay or median filter, always printed in the report.

### 4.2 Edge detection

* **50 % edges (flattened beams, electrons):** crossings of P = 50 %.
* **Inflection points (FFF):**
  1. Initial estimate: position of the maximum |dP/dx| (central differences, refined by a parabola through the
     three samples around the extremum).
  2. **Default: Hill (4PL) fit** (section 3.3) to the samples within ±8 mm of that estimate (window widened until at
     least 8 points for coarse data); IP from the closed-form inflection formula.
  3. Quality checks: fit RMS residual, convergence, IP inside the window, and |IP(Hill) − IP(local cubic)|; a
     disagreement above 0.4 mm raises a warning *(Phase 1: the local cubic over ±1 edge width replaced the raw
     derivative as the cross-check, being far less noisy)*. Cubic and derivative IPs are selectable methods.
* **RDV** (dose at the IP) = P(IP) for each side separately (from the fitted curve; the interpolated value is shown as
  a check).

### 4.3 FFF photon profiles — AERB (default for FFF fields ≥ 10×10)

| Output | Definition |
|---|---|
| IPL, IPR | Inflection points (4.2) |
| IP separation | IPR − IPL |
| IP field centre | (IPL + IPR)/2 |
| RDV left/right | P(IPL), P(IPR) |
| Penumbra left/right (Pb − Pa) | \|x(1.6·RDV) − x(0.4·RDV)\| on each side |
| X90, X75, X60 | xR(L) − xL(L) at L = 90, 75, 60 % (full widths); xL(L) and xR(L) also reported |
| OAR(±30 mm) | P(−30), P(+30) and their mean (AERB: 10×10, 10 cm depth) |
| Symmetry (IEC, AERB) | 100 · max over 0 ≤ x ≤ a of max[P(x)/P(−x), P(−x)/P(x)], with a = half the IEC flattened area computed from the IP field width (decision **D2**) |
| Supplementary (NCS-33) | Area symmetry, top position (≥ 15×15), penumbra steepness at IP, profile evaluation points |

For FFF fields below 10×10 the flattened-beam analysis (4.4) is used, as AERB requires, and the AERB "flatness > ±3 %"
switch-over is evaluated and reported.

### 4.4 Flattened photon profiles — AERB/IEC 60976 (default)

| Output | Definition |
|---|---|
| Field size, centre | 50 % crossings; their distance and midpoint |
| Penumbra L/R | \|x(80 %) − x(20 %)\| (90–10 % optional) |
| Flattened area | F − 2·dm with dm from the IEC table, F = measured 50 % width; centred on the CAX |
| Flatness (IEC) | 100 · Pmax/Pmin in the flattened area (AERB limit ≤ 106 %, > 30×30: < 110 %) |
| Symmetry (IEC) | 100 · max ratio of symmetric points in the flattened area (AERB limit ≤ 103 %) |
| Also shown (cross-check with vendor reports) | Varian flatness 100·(Pmax−Pmin)/(Pmax+Pmin) and point-difference symmetry 100·max\|P(x)−P(−x)\|/P(0), both over 80 % of the field; area symmetry; ratio of maximum to CAX ("horns") |

### 4.5 Electron profiles — AERB/IEC

| Output | Definition |
|---|---|
| Field size, centre | 50 % crossings |
| 90 %–50 % separation L/R | \|x(50 %) − x(90 %)\| on each side (AERB ≤ 10 mm) |
| Symmetry | 100 · max ratio of symmetric points for \|x\| ≤ a, a = min(\|xL(90 %)\|, xR(90 %)) − 10 mm (AERB ≤ 105 %) |
| Penumbra L/R | 80–20 % (AERB ≤ 15 mm at dmax, 10×10) |

---

## 5. Depth-dose analysis — exact definitions

### 5.1 Photons

| Output | Definition |
|---|---|
| dmax | Maximum of a least-squares **quartic** fitted to the contiguous samples with D ≥ 95 % of the raw maximum (≥ 9 points; window widened if fewer) *(Phase 1; draft 0.1 had a quadratic through ≥ 98 %, biased 0.6–1.4 mm)*. Falls back to the raw maximum with a warning if the maximum falls on the window edge. The raw-grid maximum is also shown. |
| PDD(z) | 100 · D(z)/D(dmax) with D(dmax) from the fit; reported at 5, 10, 20 cm (configurable) |
| PDD20,10 | PDD(20 cm)/PDD(10 cm) |
| TPR20,10 (estimate) | TRS-398: `TPR20,10 = 1.2661·PDD20,10 − 0.0595` and `TPR20,10 = −0.7898 + 0.0329·PDD10 − 0.000166·PDD10²`. Valid only for 10×10 at SSD 100 cm and derived for flattened beams; labelled "estimate". AERB asks for a **measured** TPR20/10. |
| Surface dose | Ds = 100 · D(0.5 mm)/D(dmax) (AERB definition). Flagged as unreliable when the detector is a thimble chamber (from file metadata). |
| AERB checks | FFF: dm ±2 mm, PDD10 2 %, TPR20/10 2 % vs baseline. Flattened: typical values of §2.6.12–2.6.15 shown as information. |

The two TPR equations are the ones already used in `trs398-calibrator` (`beam_quality.py`), so both tools agree.

### 5.2 Electrons

| Output | Definition |
|---|---|
| R100 (dmax), R90, R80, R50 | Fitted maximum as in 5.1; R-levels = deepest crossing on the descending part |
| I50 → R50 (ionisation curves) | TRS-398 Rev.1 Eq. (37): R50 = 1.029·I50 − 0.06 (I50 ≤ 10 g/cm²), 1.059·I50 − 0.37 (above) — same code as trs398-calibrator |
| Rp | Tangent at the point of steepest descent (gradient from a lightly smoothed curve) intersected with a straight-line fit of the bremsstrahlung tail |
| Dx (X-ray contamination) | Tail line at Rp; also D(Rp + 100 mm) when the scan reaches it (⚠ which one AERB means is to be confirmed, decision **D5**) |
| Ds | D(0.5 mm)/D(dmax) |
| E0, Ep,0 | E0 = 2.33·R50 (MeV, cm; TG-21 and older IAEA protocols, Rogers 1996 Eq. 21); Ep,0 = 0.22 + 1.98·Rp + 0.0025·Rp² (MeV, cm; confirmed in secondary sources only). For information, no tolerance |
| z_ref | 0.6·R50 − 0.1 (g/cm²) |
| Full depth-ionisation → depth-dose conversion | ⚠ Burns et al. 1996 stopping-power ratios; version 1.1 (most scanner software already exports dose) |

---

## 6. Gamma analysis

### 6.1 Definition

For each reference point (x_r, D_r) and each point (x_e, D_e) of the evaluated curve
(Low et al. 1998):

```
Γ = sqrt( ((x_e − x_r)/Δd)² + ((D_e − D_r)/ΔD)² ),     γ(x_r) = min over the evaluated curve of Γ
```

A point passes when γ ≤ 1. **Pass rate** = 100 × (points with γ ≤ 1) / (points evaluated above the threshold).

### 6.2 Choices and why

* **Reference = the baseline (commissioning) scan; evaluated = the new measurement.** Gamma is reported at every
  reference point. Gamma is not symmetric (Low & Dempsey 2003), so the direction is printed and the user can swap it.
* **Exact computation, no interpolation step.** Low & Dempsey recommend that the evaluated distribution's spatial
  resolution be at least one-third of the DTA criterion, because a coarse evaluated grid inflates γ. In 1D we avoid
  the problem entirely: the evaluated curve is treated as piecewise linear and γ is the exact distance, in the
  normalised (x/Δd, D/ΔD) plane, from each reference point to the nearest **segment** of the evaluated curve
  (the geometric method of Ju et al. 2008, which reduces to a point-to-segment distance in 1D). All segments are
  searched, so there is no search-radius cut-off.
* **Global normalisation (default):** ΔD = δ% × the reference normalisation value (CAX for profiles, D(dmax) for
  PDDs, i.e. 100 %). **Local** option: ΔD = δ% × D_r.
* **Low-dose threshold:** reference points below 10 % of the normalisation value are excluded from the pass rate
  (still computed and drawn in grey).
* **Criteria:** default **2 %/2 mm**, matching AERB's ±2 %/±2 mm constancy philosophy. The report always also lists
  pass rates at 1 %/1 mm and 3 %/3 mm, and 3 %/2 mm (the TG-218 IMRT criterion) is a preset. TG-218's 95 % tolerance
  and 90 % action limits are for patient-specific IMRT QA; there is **no published pass-rate limit for beam-data
  constancy**, so the action level is a local setting (default 95 %, decision **D3**).
* **Regional pass rates:** profiles split into in-field (inside 80 % of the field), penumbra and out-of-field; PDDs into
  build-up and fall-off. A whole-curve pass rate can hide a penumbra or field-size change.
* **Statistics:** mean, median, maximum and 95th-percentile γ; failing intervals listed by position.
* **Always shown with gamma:** the dose-difference curve D_e − D_r on the reference grid.

### 6.3 Known limitations (printed in the help and the report)

* Gamma tolerates a shift up to the DTA: a 1.5 mm field-size change passes 2 %/2 mm. **The parameter checks (section 4)
  are the primary test; gamma is the overall shape check.**
* Noise in the evaluated curve raises the pass rate; noise in the reference adds noise to γ (Huang et al. 2014).
  The tool estimates high-frequency noise in each scan and warns above 0.5 %.
* Normalising each curve to itself removes output changes: this is a shape comparison, not an output check.
* Differences in detector, EPOM shift, scan speed or smoothing between baseline and new scan show up as "beam
  changes"; metadata differences are listed next to the result.

---

## 7. File formats

Read directly (details, assumptions and what was tested: [FORMATS.md](FORMATS.md)):

| Format | Basis | Tested with real files |
|---|---|---|
| **PTW CC-Export (.mcc)** — BeamScan, MEPHYSTO mc², array programs | Real exports: key=value metadata; data columns position (mm), signal, reference-chamber signal | Yes; equal to PyMedPhys' reader |
| **IBA OmniPro-Accept / RFA-300 ASCII ("BDS format")** | IBA technical note 997-103_TN006 (2009), complete key list | Yes |
| **OmniPro-Accept text export (v6, v7, v8)**, **IBA scan table (CSV)** | Real exports | Yes (scan table: one file) |
| **w2CAD** (`$STOM … $ENOM`, `%TYPE OPD/OPP`, data `< x y z dose >`) | Real exports for Eclipse | Yes; same results as an RFA-300 copy made by another converter |
| **Sun Nuclear SNC text** | One real export | One file |
| Generic text/CSV (2 or more columns) | Any system | Delimiter, header and units detected; the user confirms the curve type |

Metadata used for pairing and checks (mcc keys in brackets): curve type [`SCAN_CURVETYPE`: PDD, INPLANE_PROFILE,
CROSSPLANE_PROFILE…], modality and energy [`MODALITY`, `ENERGY`], flattened/FFF [`FILTER`], field size
[`FIELD_INPLANE`, `FIELD_CROSSPLANE`], depth [`SCAN_DEPTH`], SSD [`SSD`], detector [`DETECTOR_NAME`, `DETECTOR_TYPE`],
EPOM [`EPOM_MODE`, `EPOM_DEPTH_SHIFT`], date [`MEAS_DATE`], machine [`LINAC`]. The third mcc column (reference
chamber) is not divided into the signal; its spread during the scan is reported as a beam-stability check.

**Pairing rule:** a measurement is compared only with a reference of the same curve type, modality, energy, FFF flag,
field size (±1 mm), depth (±0.5 mm) and SSD (±1 mm), and since the test with published data also wedge, off-axis position,
field centre and direction of a diagonal. Anything else needs an explicit override, which is printed in the report. This
matters: at 10 cm depth, SSD 100 cm instead of SSD 90 cm magnifies the field by 10 %, which alone changes the 20×20 X90 width
by about 10 mm.

---

## 8. Data-quality checks (warnings)

Step size larger than 1 mm in a penumbra · scan does not reach both tails (≤ 20 %) · positions not monotonic or
duplicated · CAX normalisation fit disagrees with interpolation · field centre more than 1 mm off the CAX · Hill and
derivative IPs differ by more than 0.3 mm · high-frequency noise above 0.5 % · reference-chamber spread above 1 % ·
PDD shorter than 20 cm (no PDD20) · surface dose from a thimble chamber · detector, EPOM, SSD, depth or field size
different between baseline and measurement · scan date older than the baseline.

---

## 9. Verification plan — how we show it is right

Nothing is released until every item below passes in CI on Windows and Linux.

| # | Test | Acceptance |
|---|---|---|
| V1 | Gamma, analytic cases: identical curves (γ = 0); dose offset c in a flat region (γ = c/ΔD); linear ramp of slope s shifted by δx (γ = \|s·δx\| / √(ΔD² + s²·Δd²)); step edges | Error < 1e-9 |
| V2 | Gamma vs brute-force search on a 0.001 mm grid, random and real curves | \|Δγ\| < 1e-3 |
| V3 | Gamma vs **pymedphys.gamma** (independent, published implementation) at fine interpolation | Pass rates within 0.5 % |
| V4 | Synthetic FFF and flattened profiles with known edges, widths and slopes, sampled at 0.5/1/2/3 mm, noiseless and with 0.3 % noise | IP < 0.05 mm (noiseless, ≤ 1 mm sampling); widths < 0.05 mm; penumbra < 0.1 mm; flatness/symmetry < 0.01 %. *Achieved (Phase 1): widths ≤ 0.01 mm; local-cubic IP ≤ 0.05 mm; Hill IP ≤ 0.2 mm (model offset, see METHODS.md); symmetry/flatness ≤ 0.01 %* |
| V5 | Invariances: scaling the signal; shifting by +1 mm (centre +1 mm, widths unchanged); mirroring (symmetry sign flips); resampling | Exact or within V4 limits |
| V6 | PDD: analytic depth-dose model with known dmax and PDD values; electron curves with known R50/Rp | dmax < 0.3 mm, PDD < 0.05 %, R50 < 0.1 mm. *Achieved (Phase 1): photon dmax ≤ 0.25 mm; PDD ≤ 0.16 % (normalised to the fitted maximum); R50 ≤ 0.02 mm; Rp ≤ 0.3 mm* |
| V7 | Parsers: real files (point counts, first/last values, metadata), the IBA example, and the same scan in two formats | Exact. *Achieved: 43 published files, PTW files equal to PyMedPhys' reader; then 295 files that had played no part in the development, none refused (VALIDATION.md)* |
| V8 | **PTW BeamScan's own analysis** of the same files, and pylinac's Hill-fit edges | Positions/widths within 0.2 mm, OAR/symmetry/PDD within 0.2 %; every difference explained. *pylinac: achieved; BeamScan: FFF Table 1 values reported to match by a user, not recorded; depth doses and electrons open* |
| V9 | Web app gives the same numbers as the library (as trs398-calibrator does) | Exact. *Achieved: 58 comparisons of public files in the browser, 10,964 numbers (VALIDATION.md)* |

[VALIDATION.md](VALIDATION.md) holds the results on published data, printed by `tools/validation_study.py`.

---

## 10. Feasibility check

Before the library was written, a prototype script was tried on one hospital's BeamScan files of a 6 MV FFF beam. The
measurements stay with that hospital. What the trial showed was confirmed later on published data:

1. The AERB method works on 1 mm water-tank data. The Hill fit gives consistent left and right RDV and penumbra; the plain
   maximum gradient does not (TrueBeam 6 MV FFF, 20×20: penumbra 9.1 and 9.0 mm with the Hill fit, 8.3 and 15.2 mm with the
   gradient). **The Hill fit is therefore the default.**
2. The peak of a photon depth dose is broad: the highest sample and a fit can differ by 1 mm (TrueBeam 10×10: 1.0 mm at 6 MV
   FFF, 1.2 mm at 6 MV). The method for dmax (5.1) needs its own validation.
3. The surface dose read with a thimble chamber is far above the true one: the warning in 5.1 is needed.
4. **X90 is very sensitive to the CAX normalisation** (4.1).

**Mistakes to avoid** (seen in simple analysis scripts): gamma as the larger of the dose and distance terms, or between
measured points only; "TPR20/10" taken at 10 and 20 mm because the file is in mm, or from the PDD ratio with the inverse-square
law only; an 80–20 % penumbra for FFF beams (25–54 mm at 20×20, where the AERB value is 9 mm); comparing scans without checking
that field, depth and SSD are the same.

---

## 11. Architecture (Roentgen Labs conventions, as in trs398-calibrator)

```
gamma-analyzer/
  pyproject.toml            Python ≥ 3.11; numpy, scipy; extras: pdf (matplotlib), app (streamlit, matplotlib),
                            dev (pytest + pdf + app), validation (pymedphys, pylinac)
  src/gamma_analyzer/
    model.py                Scan: curve type, axis, positions, values, metadata
    readers/                mcc.py, omnipro.py, omnipro_text.py, w2cad.py, snc.py, text.py, detect.py
    preprocess.py           sorting, normalisation, centring, quality checks
    edges.py                crossings, Hill (4PL) fit, derivative inflection
    profiles.py             flattened (IEC/AERB + vendor variants), FFF (AERB + NCS-33), electrons
    depthdose.py            photon and electron depth-dose parameters
    gamma.py                exact 1D gamma, statistics, regional pass rates
    protocols/aerb.py       AERB tolerances and acceptance limits, all overridable
    compare.py              pairing, deviations from baseline, verdicts
    export.py               CSV and JSON
    plots.py, report.py     figures and the PDF report (matplotlib)                         (Phase 2)
    charts.py, appdata.py   interactive charts (Altair) and the app's tables                  (Phase 2)
    app.py, uploads.py      Streamlit app; keeps files from getting lost in its uploader      (Phase 2)
    desktop.py              start of the Windows program (gamma-analyzer.exe)                 (Phase 2)
    examples/               synthetic example files for the app                              (Phase 2)
    cli.py                  gamma-analyzer scans | analyze | compare | app
    baseline.py             baseline library and trend records (JSON)                        (Phase 4)
  tests/                    V1–V8, app, report, site
  tools/                    build_site.py (GitHub Pages), make_examples.py, fetch_public_data.py, validation_study.py,
                            second_calculation.py (independent check of every parameter)
  docs/                     RESEARCH.md (this file), METHODS.md, FORMATS.md, VALIDATION.md
  site/                     GitHub Pages templates (stlite: Streamlit on Pyodide; data stay in the browser)
  .github/workflows/        tests (3.11–3.14, Linux + Windows, oldest Streamlit, cross-checks), pages
```

**App flow:** upload reference and measurement files (a stored baseline library is Phase 4) → scan table with
automatic pairing (editable; set-up editable for files that do not state it) → settings (protocol auto-selected;
gamma criteria; normalisation; centring; editable tolerances) → per pair: overlay plot with zoom, dose-difference
and gamma plots, parameter table (baseline / measured / deviation / AERB tolerance / pass-fail), acceptance limits,
warnings → export PDF/CSV/JSON *(Phase 2: as built)*.

**Build phases:**

1. Core library, readers, gamma and all verification tests (V1–V8), CLI with CSV/JSON output. *(done)*
2. Streamlit app and PDF report. *(done)*
3. Repository under Roentgen-Labs: publish, CI and GitHub Pages live, V8, first release. *(done, 24 December 2026; V8 with BeamScan
   for FFF profiles only)*
4. Baseline library with trend charts since commissioning; optional Windows desktop program.

---

## 12. Open decisions

| # | Question | Proposed default |
|---|---|---|
| D1 | AERB's "2 %" for TPR20/10, OAR, PDD10 and symmetry: relative change or percentage points? (PDD10 ≈ 63 %: 1.3 vs 2.0 points) | Evaluate **relative** change (the stricter for PDD and TPR; equivalent within 0.1 % for symmetry and OAR); show both |
| D2 | Region for FFF and flattened symmetry/flatness: IEC table applied to the **measured** field width, or to the **nominal** field size (NCS-33)? | Measured width (IP for FFF, 50 % for flattened); nominal as an option. Both give ±80 mm for the AERB 20×20 test |
| D3 | Gamma defaults and pass-rate action level | 2 %/2 mm, global, 10 % threshold, reference = baseline; action level 95 % (local policy, editable) |
| D4 | Delivery | Python library + CLI + Streamlit (local and GitHub Pages), PDF report; desktop .exe later |
| D5 | Electron X-ray contamination: tail at Rp, or dose 10 cm beyond Rp? | Report both until confirmed |
| D6 | Scope of version 1 | Photons (flattened + FFF) and electrons, profiles + PDDs; wedges gamma-only |
| D7 | Real scans of a hospital as test data in the public repository? (They contain the machine name and serial numbers.) | No. Published scans are used instead, downloaded by a script; a hospital's own files stay in `tests/data/local/`, which git ignores |

**What would make the validation much stronger:** the analysis report of a scanner program (PTW BeamScan, IBA myQA Accept, SNC
Dosimetry) for the same files that this program reads, and pairs of scans before and after a real change of a beam.

---

## 13. References

1. AERB. *Quality Assurance/Acceptance Test for Un-flat (FFF) beam.* Radiological Safety Division, Mumbai, 2012. https://www.aerb.gov.in/images/PDF/Guidelines_for_Un-flat_Beam.pdf
2. AERB. *QA format: Medical Linear Accelerator* (eLORA). https://www.aerb.gov.in/images/PDF/Medical_Linear_Accelerator.xlsx
3. Sahani G, Sharma SD, Dash Sharma PK, Deshpande DD, Negi PS, Sathianarayanan VK, Rath GK. Acceptance criteria for flattening filter-free photon beam from standard medical electron linear accelerator: AERB task group recommendations. J Med Phys 2014;39(4):206–211. doi:10.4103/0971-6203.144482
4. AERB. *Radiation Therapy Sources, Equipment and Installations*, AERB/RF-MED/SC-1 (Rev. 1), 2011.
5. IEC 60976:2007. Medical electrical equipment — Medical electron accelerators — Functional performance characteristics.
6. NCS Report 33: Beam parameters (prepublication, 29 July 2020). Netherlands Commission on Radiation Dosimetry. https://radiationdosimetry.org/files/Prepublication_-_NCS_Report_33_Beam_parameters_V2020-07-29.pdf
7. Fogliata A, Garcia R, Knöös T, et al. Definition of parameters for quality assurance of flattening filter free (FFF) photon beams in radiation therapy. Med Phys 2012;39:6455–6464. doi:10.1118/1.4754799
8. Low DA, Harms WB, Mutic S, Purdy JA. A technique for the quantitative evaluation of dose distributions. Med Phys 1998;25:656–661.
9. Low DA, Dempsey JF. Evaluation of the gamma dose distribution comparison method. Med Phys 2003;30:2455–2464. doi:10.1118/1.1598711
10. Ju T, Simpson T, Deasy JO, Low DA. Geometric interpretation of the γ dose distribution comparison technique: interpolation-free calculation. Med Phys 2008;35:879–887. doi:10.1118/1.2836952
11. Miften M, Olch A, Mihailidis D, et al. Tolerance limits and methodologies for IMRT measurement-based verification QA: AAPM Task Group No. 218. Med Phys 2018;45(4):e53–e83. doi:10.1002/mp.12810
12. Huang JY, Pulliam KB, McKenzie EM, Followill DS, Kry SF. Effects of spatial resolution and noise on gamma analysis for IMRT QA. J Appl Clin Med Phys 2014;15(4):93–104. doi:10.1120/jacmp.v15i4.4690
13. Hussein M, Clark CH, Nisbet A. Challenges in calculation of the gamma index in radiotherapy — towards good practice. Phys Med 2017;36:1–11. doi:10.1016/j.ejmp.2017.03.001
14. IAEA TRS-398 Rev. 1 (2024). Absorbed Dose Determination in External Beam Radiotherapy.
15. Hanley J, et al. AAPM Task Group 198 Report: An implementation guide for TG 142 quality assurance of medical accelerators. Med Phys 2021. doi:10.1002/mp.14992
16. IBA Dosimetry. Technical Note 997-103_TN006: OmniPro-Accept ASCII Format, 2009.
17. Tanaka Y, et al. Impact of detector selections on inter-institutional variability of flattening filter-free beam data for TrueBeam linear accelerators. J Appl Clin Med Phys 2020;21(1):36–42. doi:10.1002/acm2.12766
18. pylinac documentation, Field Analysis. https://pylinac.readthedocs.io/en/latest/field_analysis.html
