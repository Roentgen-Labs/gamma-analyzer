# gamma-analyzer

**Check and verify your linac beam data.** Compares water-phantom profiles and depth doses of a medical linear accelerator with
their reference (commissioning) data: beam parameters by the AERB method that applies to the beam, deviations against AERB
tolerances, and a 1D gamma analysis, so that drift of the beam since commissioning is seen early.

> **Not a medical device.** Results support, and do not replace, the judgement of a qualified medical physicist.
> Check every result that matters against your own commissioning practice before relying on it.

## What it does

* Reads PTW mcc (BeamScan, MEPHYSTO, detector arrays), IBA RFA-300 ASCII, OmniPro-Accept text exports and scan tables, w2CAD,
  Sun Nuclear text, and plain text/CSV.
* Analyses each profile with the protocol for its beam:
  * **FFF photons — AERB un-flat beam method** (AERB 2012 guideline, QA format §6): inflection points (NCS-33
    Hill fit), their separation, RDV, penumbra between 1.6 × RDV and 0.4 × RDV, X90/X75/X60 lateral widths,
    OAR at ±3 cm, IEC symmetry; FFF fields below 10×10 follow AERB rule 2(c).
  * **Flattened photons — IEC 60976 / AERB**: 50 % field size, 80–20 % penumbra, flatness and symmetry in the
    IEC flattened area, plus vendor-style values for comparison with vendor reports.
  * **Electrons — AERB/IEC**: 90–50 % separation, symmetry, penumbra.
* Analyses depth doses: dmax, PDD at 5/10/20 cm, PDD20,10, TRS-398 TPR20,10 estimates, surface dose; electron
  R100/R90/R80/R50, Rp, X-ray contamination, z_ref.
* Pairs every measurement with its reference scan (same beam, field, depth, SSD, curve type), reports each
  parameter with the baseline value, deviation, AERB tolerance and pass/fail, checks AERB acceptance limits, and
  runs an exact 1D gamma (2 %/2 mm global by default, also 1 %/1 mm and 3 %/3 mm) with regional pass rates.
* Gives the verdict PASS, FAIL or INCOMPLETE. Incomplete means that something with a tolerance could not be measured, for
  example because a scan ends inside the field.
* Flags data problems: steps and spikes in a curve, reference-chamber drift, noise, scanner-side smoothing, a beam label or
  a field size that does not fit the data, left and right exchanged, off-axis or angled scans, thimble chambers used for
  surface dose.
* Writes a PDF report for the QA record (verdict, figures, every parameter with its baseline, deviation and
  tolerance, warnings, signature lines), and CSV/JSON.

## Get the app

**In the browser, nothing to install:** <https://roentgen-labs.github.io/gamma-analyzer/app/>. Python runs inside
the browser (stlite on Pyodide), so the scans you open are read on your computer and are not uploaded. The first
visit downloads Python and its libraries, which can take a minute or two.

**For Windows, one file:** [gamma-analyzer.exe](https://github.com/Roentgen-Labs/gamma-analyzer/releases/latest/download/gamma-analyzer.exe).
It needs no installation, no administrator rights and no internet connection.

* Double-click it. A text window opens and, after a few seconds, the app in your browser. Keep the window open while you
  work; close it to stop the program. Only your own computer can reach the app.
* With arguments the same file is the command line: `gamma-analyzer.exe compare -r baseline.mcc -m measurement.mcc --pdf report.pdf`
* The file has no paid code-signing certificate, so Windows may show "Windows protected your PC" at the first start. If you
  want to run it, choose *More info*, then *Run anyway*. On a hospital computer, ask your IT department first.
* It is built and tested by GitHub from the source code here. To check a download, compare
  `Get-FileHash gamma-analyzer.exe` (PowerShell) with the SHA-256 on the [release page](https://github.com/Roentgen-Labs/gamma-analyzer/releases/latest).

## Use the app

Add the baseline files and today's measurement files; each measured scan is paired with the baseline scan of the
same set-up (the pairing and the set-up can be edited), and each pair gets its parameters, deviations, AERB limits
and gamma, with linked interactive charts. *Show the example* loads synthetic files of an FFF beam whose field is
3 mm wider than at commissioning: gamma passes, the AERB field-size parameters do not. The settings tab holds the
gamma criteria, the FFF edge method, the percent convention and the tolerances, which can be changed to a local
policy (the report lists every change).

## Install with Python

Python 3.11 or newer.

```
pip install "gamma-analyzer[app] @ git+https://github.com/Roentgen-Labs/gamma-analyzer"
gamma-analyzer app        # the app on this computer; other computers cannot open it
gamma-analyzer app --server.address 0.0.0.0   # on a server: for the computers of the network
```

The extras: `pdf` (matplotlib, for `--pdf`), `app` (Streamlit and matplotlib), `dev` (tests, with both),
`validation` (PyMedPhys and pylinac, for the cross-check tests). For development:

```
git clone https://github.com/Roentgen-Labs/gamma-analyzer
cd gamma-analyzer
pip install -e ".[dev]"
```

## Use

```
gamma-analyzer scans baseline.mcc                       # list the scans in a file
gamma-analyzer analyze measurement.mcc --json out.json  # beam parameters of every scan
gamma-analyzer compare -r baseline.mcc -m measurement.mcc --csv result.csv --curves gamma_curves/
gamma-analyzer compare -r baseline.mcc -m measurement.mcc --pdf report.pdf --institution "Hospital, Radiotherapy"
```

Useful options: `--dose 3 --dta 3`, `--local`, `--threshold 10`, `--action 95` (gamma); `--percent points`
(percent tolerances as percentage points instead of relative change); `--edge hill|cubic|derivative` (FFF
inflection point); `--beam fff|flattened|electron` (for scans whose file does not state it); `--set energy=6 --set field=100 --set fff=yes` (set-up for
files that do not carry it); `--ref-scan N --scan M --force` (compare a chosen pair that breaks the pairing rule;
the report says so); `--mirror` (exchange left and right of the measurement); `--strict` (exit code 1 if any comparison fails
or is incomplete); `--pdf`, `--institution`, `--measured-by`, `--logo` (PDF report). Exit code 2 means some scans could
not be read, analysed or paired. `gamma-analyzer <command> --help` lists all.

From Python:

```python
from gamma_analyzer import read_file, compare, pair_scans

reference = read_file("baseline.mcc").scans
measured = read_file("measurement.mcc").scans
for pair in pair_scans(reference, measured):
    if pair.reference is not None:
        result = compare(pair.reference, pair.measured)
        print(pair.measured.describe(), result.verdict, f"{result.gamma.pass_rate:.1f} %")
```

## How it was verified

* **Published beam data.** The program was run on 1,592 different scans from hospitals, manufacturers and other software projects,
  648 of them only after its development was finished. Gamma agrees with PyMedPhys, FFF inflection points with pylinac within 0.02 mm,
  and depth-dose values with published results. Known changes applied to real scans (wider field, tilted beam, other energy) are
  reported with the right size, and real scans repeated after months and years show plausible small changes. Results, open points
  and the problems found this way: [docs/VALIDATION.md](docs/VALIDATION.md).
* **A second calculation.** [tools/second_calculation.py](tools/second_calculation.py) uses no code of the program and gives the
  same results for 920 of these scans (5,571 values), except where the samples lie so far apart that the shape between them is not
  known. For your own files: `python tools/second_calculation.py my_scans`.
* **Synthetic beams.** `pytest` compares every parameter with analytic beams whose true values are calculated independently, and
  gamma with closed-form results (to 1e-9) and brute force. It also tests noise, scaling, shifting, mirroring and resampling,
  the file readers, pairing, tolerances and verdicts, the command line, the PDF report, the web app and the site build.
* **Your own scans.** Optional tests run on files in `tests/data/local/` (never committed, see
  [tests/README.md](tests/README.md)).

Documents:

* [docs/METHODS.md](docs/METHODS.md) — every formula as implemented, with the accuracy measured for it.
* [docs/VALIDATION.md](docs/VALIDATION.md) — results on published data and against other programs.
* [docs/RESEARCH.md](docs/RESEARCH.md) — protocol research (AERB, IEC 60976, NCS-33, TRS-398) and design decisions.
* [docs/FORMATS.md](docs/FORMATS.md) — what is read from each file format, and the assumptions to confirm.

## Status

Version 0.1.0 is the first release. The library, the command line, the web app and the PDF report are done and tested on
published data. Before clinical use, compare the results with those of your own scanner software for the same scans. For PTW
BeamScan one user has done this for FFF profiles, and the values matched; it is still open for depth doses and electrons, as are
the decisions D1–D6 in [RESEARCH.md](docs/RESEARCH.md). IBA, w2CAD and Sun Nuclear files do not state which side of a profile is
left: check it once for your export path.

## License

MIT — see [LICENSE](LICENSE).
