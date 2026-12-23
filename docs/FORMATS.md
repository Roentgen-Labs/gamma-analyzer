# File formats

What is read from each format, what is assumed, and what is refused. Every reader was tested on published files of
other people as well as on synthetic ones; the list of files is in [VALIDATION.md](VALIDATION.md).

| Format | Files | Recognised by |
|---|---|---|
| [PTW CC-Export](#ptw-mcc) | `.mcc` from BeamScan, MEPHYSTO and the array programs | `BEGIN_SCAN_DATA` |
| [IBA RFA-300 ASCII](#iba-rfa-300-ascii-bds) | `.asc` from OmniPro-Accept, myQA Accept | `:MSR`, `:SYS`, `%VNR` |
| [IBA OmniPro-Accept text](#iba-omnipro-accept-text-versions-6-7-and-8) | reports of version 6, tables of versions 7 and 8 | a `Points [mm]:` line and a Crossline column |
| [IBA scan table](#iba-scan-table-csv) | `.csv` | `ScanColor,ScanType,…` in the first line |
| [w2CAD](#w2cad) | `.asc` for Eclipse beam data | `$STOM` |
| [Sun Nuclear 3D SCANNER text](#sun-nuclear-3d-scanner-text) | `.snctxt` | `BEGIN SCAN`, `BEGIN DOSE TABLE` |
| [Text and CSV](#text-and-csv) | position and signal columns | everything else |

The content decides, not the file name. Text is decoded as UTF-8 (with or without BOM), UTF-16 (Excel's "Unicode text"),
Windows-1252 or Latin-1. Positions are in mm inside the program.

**General rules**

* **The coordinates decide what was scanned, not the name of the scan.** Where a file gives in-plane, cross-plane and
  depth positions, the one that moves gives the curve type: only depth → depth dose; one lateral coordinate → in-plane or
  cross-plane profile; both → diagonal profile, positive towards positive cross-plane positions. The other coordinates give
  the depth and the off-axis position. A coordinate counts as still when it changes by less than 2 mm or 2 % of the scan
  (tank tilt).
* **A scan that cannot be used is skipped, and the file says why** (for example fan lines, in which depth and lateral
  position change together). A file that is not a list of scans is refused with a hint what to export instead.
* **What the file does not say stays unknown.** The missing values are listed; they can be entered in the app or with
  `--set`.
* **Dates.** A numeric date such as 06/12/2012 can be 6 December or 12 June, depending on the computer that wrote it: it is
  not used, and a warning says so. 22/05/2021 is unambiguous and is used.
* **Personal data.** Clinic, address, operator and similar lines are not stored.
* **Left and right.** Only PTW files say in which direction the position axes run. With the other formats, compare scans
  from the same export path; the program warns when a measurement fits its baseline clearly better with left and right
  exchanged ([METHODS.md §6](METHODS.md#6-comparison-with-the-baseline)).

## PTW mcc

Structure: `BEGIN_SCAN_DATA` … `BEGIN_SCAN n` … `KEY=VALUE` lines … `BEGIN_DATA` … rows … `END_DATA` … `END_SCAN n`
… `END_SCAN_DATA`. Data rows: position (mm), signal, and optionally the reference-chamber signal. Array files have the
number of the chamber (`#12`) in the third column.

| Key | Used as |
|---|---|
| `SCAN_CURVETYPE` | `PDD`, `INPLANE_PROFILE`, `CROSSPLANE_PROFILE`, `DIAGONAL…`; other profile types are read as profiles of unknown axis with a warning; anything else (e.g. tables) is skipped |
| `SCAN_DIAGONAL`, `SCAN_ANGLE` | a diagonal name, or an angle that is not a multiple of 90°, makes the profile a diagonal one. Some programs write 90 for every in-plane scan, so multiples of 90 say nothing |
| `MODALITY` | `X` photons; `E` or `EL` electrons |
| `ENERGY`, `SSD`, `ISOCENTER`, `FIELD_INPLANE`, `FIELD_CROSSPLANE`, `SCAN_DEPTH`, `WEDGE_ANGLE` | set-up (mm, MV/MeV). Arrays write `SCAN_DEPTH=0`: the depth is then unknown |
| `FILTER` | `FFF`/`UNFLAT`/`FLATTENING_FILTER_FREE` → FFF; `FF`/`WFF`/`FLAT`/`FLATTENED`/`STANDARD`/`STD` → flattened; other values → unknown, with a warning |
| `WEDGE` | photons: a wedge named here without `WEDGE_ANGLE` gives a warning. Electrons: the applicator (`App10x10`), reported when baseline and measurement differ |
| `SCAN_OFFAXIS_INPLANE`, `SCAN_OFFAXIS_CROSSPLANE` | off-axis position: part of the pairing rule |
| `COLL_OFFSET_INPLANE`, `COLL_OFFSET_CROSSPLANE` | centre of asymmetric fields: part of the pairing rule |
| `INPLANE_AXIS_DIR`, `CROSSPLANE_AXIS_DIR` | direction of positive positions: `TARGET_GUN`/`GUN_TARGET`, `LEFT_RIGHT`/`RIGHT_LEFT`. Two scans with opposite directions are compared after mirroring the measurement |
| `GANTRY`, `COLL_ANGLE` | reported when baseline and measurement differ |
| `MEAS_DATE` | measurement date, read as `DD-Mon-YYYY HH:MM:SS` independently of the computer's language |
| `LINAC`, `DETECTOR`, `DETECTOR_SUBCODE`, `DETECTOR_NAME` | machine and detector (thimble chambers are recognised for the surface-dose warning) |
| `EPOM_MODE`, `EPOM_DEPTH_SHIFT` | shown when baseline and measurement differ |
| `CORRECTIONS` | processing by the scanner software before the export, e.g. `SMOOTHED_CORR`: warned, and reported when baseline and measurement differ. Single factors for the whole scan (`AIR_DENSITY_CORR`, `CROSSCALIB_CORR`) do not change the shape and are not reported |

**The reference signal is not divided into the field signal.** It is only used to check the stability of the beam during
the scan. In BeamScan exports the field signal steps up exactly where the reference reading drops, which suggests that
the exported signal has already been divided by the reference reading. To be confirmed with PTW's documentation.

## IBA RFA-300 ASCII (BDS)

Implemented from IBA Dosimetry Technical Note 997-103_TN006 (2009). Each measurement: `%` code lines, then
`= X Y Z Dose` points, then `:EOM`; the file ends with `:EOF`. Text after `#` is a comment. Decimal commas are accepted.

| Code | Used as |
|---|---|
| `= X Y Z Dose` | **X = in-plane (gun–target), Y = cross-plane, Z = depth**, mm |
| `%FSZ` | field size, **in-plane first** |
| `%SCN` | `DPT`, `PRO`, `DIA`: compared with what the points show; `MTX` and others are skipped |
| `%BMT` | `PHO`/`COB` photons (cobalt warned), `ELE` electrons; energy; `FFF` in the text → FFF |
| `%SSD`, `%WEG`, `%MEA` | SSD (mm); wedge (wedged fields get gamma only) |
| `%PRD` | profile depth: only checked against the Z column, because programs write it in mm or in 0.1 mm |
| `%DAT`, `%TIM` | `MM-DD-YYYY`, `HH:MM:SS` |
| `%FLD`, `%PTS` | `ION` ionisation chamber, `SEM` semiconductor; point count, checked against the points found |

The technical note does not say which way X and Y run. The order above is the one that two independent programs write:
BistroMath (UMC Utrecht) and a w2CAD-to-RFA-300 converter for Varian's representative beam data. Its w2CAD originals and
its RFA-300 copies give the same results here for 40 profiles. A warning with every profile repeats the assumption.
According to BistroMath, positive in-plane positions point towards the target in this format.

Doses are stored with one decimal (0.1 % resolution), which limits crossings in low gradients (X90 of an FFF profile:
0.1 % ≈ 0.3 mm).

## IBA OmniPro-Accept text, versions 6, 7 and 8

No public specification; the layouts are those of published files from several hospitals. All versions name the
coordinate columns: Inline = in-plane, Crossline = cross-plane, Depth.

* **Versions 7 and 8**: `Key: value` lines, then `Points [mm]:`, the column names and the points; several curves may follow
  each other. The unit of the energy gives the modality (`MV` photons, `MeV` electrons). The column **Ratio** (field over
  reference signal) is used; where it is not filled in, `Normalized field` is used and a warning says so.
* **Version 6**: one curve; lengths may be in cm; `Field position inline/crossline (min, max)` gives the field size and the
  centre of asymmetric fields.
* `Field size: 400 x 300 mm` is read as **in-plane first**; a warning states the reading when the two differ.
* Electron depth curves marked as ionisation are converted with TRS-398 (R50 from I50).
* According to BistroMath, positive in-plane positions point towards the target in version 6 and towards the gun in
  version 7. The files do not say it: do not compare a version 6 export with a version 7 export without checking the
  direction (*Swap left/right* in the app, `--mirror` on the command line).

## IBA scan table (CSV)

First line `ScanColor,ScanType,RadiationType,Energy,Medium,FieldSize`; then for every curve a line of values, the column
names with units and the points. The field size is in cm. The SSD is not in the file and must be entered.

## w2CAD

`$STOM` … `%KEY value` lines … `<X Y Z Dose>` points … `$ENOM`. There is no public specification. The layout below holds for
the files of all public sources that were found, which come from different programs.

| Key | Used as |
|---|---|
| `<X Y Z Dose>` | **X = cross-plane, Y = in-plane, Z = depth**, mm (not the same as in RFA-300) |
| `%FLSZ 400*150` | field size, **in-plane first** |
| `%AXIS`, `%DPTH`, `%PNTS` | checked against the points |
| `%TYPE` | types starting with `W` are wedged fields: gamma only. Depth doses (`OPD`, `WDD`, `MeasuredDepthDosesFor…`) whose points move along the first column only, from 0 on and at depth 0, are read as depth doses with a remark: Eclipse exports its open-beam curves this way |
| `%WDGL`, `%SSD`, `%BMTY`, `%DETY`, `%DATE` | wedge angle, SSD, photons/electrons, detector type, date (`DD-MM-YYYY`) |
| `%ENERGY` | often missing: then it must be entered, and so must "FFF" |

The order of axes and of the field size was derived from rectangular and wedged fields of Varian's representative beam
data, and the values were checked against Varian's own tables ([VALIDATION.md](VALIDATION.md)).

## Sun Nuclear 3D SCANNER text

`BEGIN SCAN` … keys … `BEGIN DOSE TABLE` … `X (cm)  Y (cm)  Z (cm)  Relative Dose (%)` … `END DOSE TABLE` … `END SCAN`.
X = crossline (cross-plane), Y = inline (in-plane), Z = depth. When a scan has several dose tables, one per processing step,
the last one is used and a warning says so. One public file was available, so check the set-up that is read from yours.

## Text and CSV

One table with a position column and one or more signal columns. The delimiter (comma, semicolon, tab, spaces) and a
decimal comma are detected; at least 5 rows are needed.

* When the header names two or three coordinate columns (Inline/Crossline/Depth or X/Y/Z), the scan line follows from
  them. X, Y, Z are read as cross-plane, in-plane and depth, with a warning to check it.
* Otherwise the first column holds the positions and every other column is a curve. Columns with one constant value are
  ignored. A line of numbers above the signal columns is used as their names.
* A header with "cm" or "mm" gives the unit (or `--unit`). Without it millimetres are assumed, with a second warning when the
  positions reach less than 60 mm.
* The curve type is guessed (positions on both sides of zero → profile, else depth dose) unless `--curve` gives it.
* The set-up is not in such files: energy, field size, depth, SSD and beam type must be entered
  (`--set energy=6 --set field=100 --set fff=yes …`) before the scan can be paired with a baseline.

A table read the wrong way still gives numbers, so everything that is not clearly one such table is refused: several tables
in one file, positions that do not rise or fall steadily, more than 40 columns, and tables of output or wedge factors (the
first column repeats the first line).

## Not supported

| File | What to do |
|---|---|
| WMS/RFAplus tables (`.wtx`, `.wda`) | export as RFA-300 ASCII or text |
| MapCHECK and other detector maps | export single profiles as position and dose |
| Output factors, wedge factors | these are not scans |
| Excel, PDF, HDF5 and other binary files | save the sheet as CSV, or export the scan as text |
