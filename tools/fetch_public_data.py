"""Download the public beam scans that tests/test_public_data.py uses into tests/data/public (ignored by git).

    python tools/fetch_public_data.py            download what is missing
    python tools/fetch_public_data.py --varian   ... and Varian's own beam data, which Varian allows nobody to pass on
    python tools/fetch_public_data.py --list     sources and licences; no download

The files belong to other people and are not part of this repository. Each one is pinned to a commit of its repository
and checked against its SHA-256 sum, so the tests always see the same data. The files are only read as text. Tests whose
file is missing are skipped. Sources and results: docs/VALIDATION.md.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "tests" / "data" / "public"

#: name: (GitHub repository, commit, licence, contents, {path: SHA-256})
SOURCES: dict[str, tuple[str, str, str, str, dict[str, str]]] = {
    "pymcc": (
        "tbezo/pymcc", "f5e6b7b66fb5e75c1ac5376273a18069baf9ee8b",
        "MIT", "PTW mcc files from water tanks and detector arrays, with published results", {
            "pymcc/testfiles_mcc/10x10FFF.mcc": "c0561569b4e62e90744b98dbf8980fa670e07813bef283257a440a82cc5c87e5",
            "pymcc/testfiles_mcc/30x30FFFxy.mcc": "d22db847855ef317dab70ec429190294de0785b7f541661635d84280267e1e69",
            "pymcc/testfiles_mcc/10x10xy.mcc": "98bbb17d2c6c391f5308c710e09cec2c6dfe78c67bf4ff0b234017ec594e12b7",
            "pymcc/testfiles_mcc/10x10PDD.mcc": "76b3e2f9a7f9cc07d45695632fc692a2f44f28c30d7d7bd42adc771b7978caec",
            "pymcc/testfiles_mcc/10x10oa.mcc": "b6c68ea21fcb5e03845e39a2d6a0e929129c77b2cbaff969d83e2ed0f5485e88",
            "pymcc/testfiles_mcc/E6_20X20pddxy.mcc": "a4874045340d84ad0dcbcb663ec4cb1ea90f7a801e10a109af168bc3f2e293c5",
            "pymcc/testfiles_mcc/E20_20x20pddxy.mcc":
                "3dd475fc3842f6052270c514c2c439eb09f09d6a63c6736c5561e325d661972d",
            "pymcc/testfiles_mcc/x1500.mcc": "7775cfaa40071c2eb2b8ad1ee1ef6d3d3841dc7da5d7ea886a20987ae45f22d2",
            "pymcc/testfiles_mcc/starcheck.mcc": "5bc0fca3a4540569bed763f9a0fbd8e39ea5056f697a116186b009dfd87e1619",
        }),
    "bistromath": (
        "kegge13/BistroMath", "7edcabc7e20ed0d4f7b7eedc5eef5fbe866007d9",
        "AGPL-3.0", "test files of the BistroMath program in many formats", {
            "output/selftest07.wtx": "78e6e15d0577f4d38e7423d94ee0a978083c27ae28acd656406720e1610ac8b2",
            "output/selftest16_snc.snctxt": "54388c937c99c1766db3dbd8824bdf26a2e8d686e09e87c745b1111c4c49d92d",
            "output/selftest17_OmniPro_v7.txt": "44f0946dc4e3aec9184ffea3aec19f6c5eb4b4e27c188ec5c3e7e793ee3975eb",
            "output/selftest18_RFA300.asc": "5e68f0347c6246a68d0ca2fe9f11b60d68c3c8f84ad0c60d7b4d7bfd90bc6d5b",
            "output/selftest19_PTW.mcc": "e97f61984863d693bf60c776d4e1c19ad7769203cebb5185f494b498f96bda3d",
            "output/selftest20_OmniPro_v74.txt": "1df603509859cb6b6713f28f41975c642c582f7c5a1e7e22a4dbe4ca1c90f376",
            "output/selftest20_OmniPro_v74_pdd.txt": "5ba9cfd5b06929573849355bf0a7e8c906a7078b3878bc4f52ffe7ad28cd6933",
            "output/selftest22_fanline.txt": "a957f515a8478ca863f4497407a82e4207e7c8c4671ec09ca49ba64dbf414fe5",
            "output/selftest25_OmniPro_v6_mm.txt": "2c9ca17e65d9a2826d3628657428fcc226c20ea66acac26339ab31265a14a913",
            "output/selftest26_w2CAD.asc": "71db3ec6b383d177ed6247852d52314501ebf446b5e8f463293f025191222421",
            "output/selftest28_FFF.mcc": "b3a1859b32b1051af3ba8a6836f6761c5c05df99af744aeb9489a1a9fb1d292c",
            "output/selftest29_FFF.mcc": "1ba566b4e50b5962a55768ad9d4650099d484a3f9dd2dee239a60b3b22c215ef",
            "output/selftest33_FFF_p1.mcc": "40e809d4332b9155da229901bef19527d845bb64d1a6c43dfc4fb5b18cc2fa73",
        }),
    "beamscheme": (
        "alanphys/BeamScheme", "cab9a2f7a1c35048e0ab8eb184f782b370b700ad",
        "none stated", "test files of the BeamScheme program: PTW arrays, MapCHECK", {
            "TestFiles/PTWTest20x20.mcc": "791d272592d0cf0850c25fe748fff346dc4eb7df324c71e2cc6eebc2f5cfdacc",
            "TestFiles/SNCTest10x10.txt": "274b79763fed190dd5ae931340f1c15f866f7b0081ae2326e2c252c60ec4a1fa",
            "TestFiles/X06 NONE 20X20 CR 00 BEA 140724 12'23.mcc":
                "1c0801a2faea7fa41b20b0a2cf272e374abf772090a359b7065070c2b6bfebf5",
        }),
    "mppg": (
        "djjacqmin/MPPG", "79ebb652892006aa78e81c4e134b5358bf760bd3",
        "none stated", "6 MV commissioning data in w2CAD format", {
            "P06_Open_OPD_2.ASC": "1c23e4f76737c945912b18d332b945f27c9ed0de9dde6da2611139f7cea58365",
            "P06_Open_OPP.ASC": "3f4495179e31cac2e1090dc91978ff4c5357df0bd52fa3455acc614418ac82ee",
        }),
    "goldenbeam": (
        "joecastelo/ProfileAnalysisW2CAD", "67e4bd907568a442bdfc583ebc5b4e3431bc8f7f",
        "MIT for the repository; the data are Varian's", "Halcyon 6 MV FFF golden beam data in w2CAD format", {
            "MeasuredGB.txt": "0352c99330c66947819d482d0971fe25983620949cefa19095e7e6ef5dc0b9c6",
        }),
    "dta1d": (
        "oustling/dta1d", "79c677e15e568cda3bd37f7b2347d5281a557bdb",
        "none stated", "IBA scan tables (CSV), 15 MV", {
            "data/1D/10x10/measurements/PRF x15 MV 10x10 ssd=90 d=5cm.csv":
                "c0b9d92f2007aba6d50aabdf951d0a4103d729dc5d1faad4b22bae177f9fb782",
        }),
    "beameclipse": (
        "michaelca365/BeamEclipseData", "16882d387e6525a4c4a9355b034aa73e06c2b076",
        "none stated", "electron depth doses, OmniPro-Accept text export", {
            "todosLosPDD.txt": "5bf8c72a5211c8e2b7add8e30cbb5c7f6c0127bee48912ccee3896514fa4fe8b",
        }),
    "truebeam": (
        "fanzy-code/TB_representative_data_W2CAD_to_RFA", "70152f2e7445600fce5df1cbf4e577a5fa893280",
        "Varian's terms: not to be redistributed",
        "Varian's representative TrueBeam data (w2CAD) and an RFA-300 copy", {
            "references/TB_RepresentativeData_Eclipse/W2CAD/6FFF/6X FFFOpen_PDD_sorted.ASC":
                "9d4b747fcb45f085562631535d41af89248d68bebab37e8f647ec247d5abd922",
            "references/TB_RepresentativeData_Eclipse/W2CAD/6FFF/6X FFFOpen_PRF_sorted.ASC":
                "8fd724da6d3583e54a97689691d8dfaba72b48346e854ec6202ca63c8d768264",
            "references/TB_RepresentativeData_Eclipse/W2CAD/6FFF/6X_FFF_OF.txt":
                "1adf2e15a08026aa54d22c8c10fc06cf8eb7a1e295c9a504b9a3b4403dd389a9",
            "references/TB_RepresentativeData_Eclipse/W2CAD/10FFF/10X FFF_Open_PDD_sorted.ASC":
                "ff07b4cc44c50579c52647993368c7b215367cb1861f157609dd802ebd9bd3f1",
            "references/TB_RepresentativeData_Eclipse/W2CAD/10FFF/10X FFF_Open_PRF_sorted.ASC":
                "fe2a93c7b351891d4a515f21640c833dd826654f23dc31e8ecb60b62071d3aa7",
            "references/TB_RepresentativeData_Eclipse/W2CAD/6MV/6 MV_Open_PDD_sorted.ASC":
                "167e59695e6a4a7c413fd2d2cd5fb4e361dc09c7ef09d2253098d5747306b65c",
            "references/TB_RepresentativeData_Eclipse/W2CAD/6MV/6 MV_Open_PRF_sorted.ASC":
                "62c8fb6d58f99cf00c6e51eefe62808b9d894741c1e726551e2d7ee1cd10d377",
            "references/TB_RepresentativeData_Eclipse/W2CAD/6MV/60/6 MV_W60U_LNG_sorted.ASC":
                "f15576c7086032976879afa3c879ab43b9b063dd1d6075d183bd4f220d8b47d5",
            "references/TB_RepresentativeData_Eclipse/W2CAD/15MV/15MV_Open_PRF_sorted.ASC":
                "e7e6f32e23ea2c6d55b1d4b5bb8849be8929a47d2c4ad4103c449909b05506b7",
            "references/TB_RepresentativeData_Eclipse/W2CAD/GGPB/06MeV_15x15.ASC":
                "719f32241624c7da33057602808ea929b120dc618528604fff4883686c2854cb",
            "references/TB_RepresentativeData_Eclipse/W2CAD/GGPB/09MeV_15x15.ASC":
                "1b6be66e5f77be44272e01890663f84c173b334a3cfea480744bcfd1aa398e4b",
            "references/TB_RepresentativeData_Eclipse/W2CAD/GGPB/22MeV_15x15.ASC":
                "f4593e36595e76b9c710f9bec130c739b618f1a33531bf78b0b6fd0ee4039197",
            "rfa_W2CAD/6FFF/6X FFFOpen_PRF_sorted_rfa.ASC":
                "16dd4d7a361cbcd4445f312dba34be8d847208d3c152ac52d6aaf760173516d6",
        }),
}


def fetch(name: str, path: str, root: Path) -> str:
    """Download one file unless it is there already; returns what was done."""
    repo, commit, _, _, files = SOURCES[name]
    target = root / name / path
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == files[path]:
        return "present"
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != files[path]:
        raise ValueError(f"{name}/{path}: the checksum does not match, file not saved")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return "downloaded"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT, help="target folder (default: tests/data/public)")
    parser.add_argument("--varian", action="store_true", help="also download Varian's own beam data (read Varian's terms first)")
    parser.add_argument("--list", action="store_true", help="show the sources without downloading")
    args = parser.parse_args(argv)
    if args.list:
        for name, (repo, commit, licence, what, files) in SOURCES.items():
            print(f"{name}: {what}, {len(files)} files\n    https://github.com/{repo} at {commit[:10]}, licence: {licence}")
        return 0
    names = [name for name, source in SOURCES.items() if args.varian or "Varian" not in source[2]]
    jobs = [(name, path) for name in names for path in SOURCES[name][4]]
    done, failed = [], 0
    with ThreadPoolExecutor(8) as pool:
        for (name, path), task in [(job, pool.submit(fetch, *job, args.out)) for job in jobs]:
            try:
                done.append(task.result())
            except (OSError, ValueError) as exc:
                failed += 1
                print(f"error: {name}/{path}: {exc}", file=sys.stderr)
    print(f"{done.count('downloaded')} files downloaded, {done.count('present')} already present, {failed} failed: "
          f"{args.out}")
    if len(names) < len(SOURCES):
        print(f"left out: {', '.join(n for n in SOURCES if n not in names)} (Varian's own beam data, --varian)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
