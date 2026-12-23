"""The command line: listing, analysis, comparison, exit codes and output files."""

import json

import pytest
from synthetic import ElectronPDD, PhotonPDD, cut, depth_scan, fff_model, flat_model, profile_scan, write_mcc

from gamma_analyzer import __version__
from gamma_analyzer.cli import main
from gamma_analyzer.model import Curve, Modality


@pytest.fixture
def files(tmp_path):
    base = [profile_scan(fff_model(), step=1.0, curve=Curve.INPLANE),
            profile_scan(fff_model(), step=1.0, curve=Curve.CROSSPLANE), depth_scan(PhotonPDD(), fff=True)]
    same = [profile_scan(fff_model(e=100.3), step=1.0, curve=Curve.INPLANE)]
    wide = [profile_scan(fff_model(e=102.0), step=1.0, curve=Curve.INPLANE)]
    return {
        "baseline": write_mcc(tmp_path / "baseline.mcc", base, "05-Jan-2026 08:30:00"),
        "same": write_mcc(tmp_path / "same.mcc", same, "05-Feb-2026 08:30:00"),
        "wide": write_mcc(tmp_path / "wide.mcc", wide, "05-Mar-2026 08:30:00"),
    }


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0 and __version__ in capsys.readouterr().out


def test_scans(files, capsys):
    assert main(["scans", str(files["baseline"])]) == 0
    out = capsys.readouterr().out
    assert "in-plane profile" in out and "depth dose" in out and out.count("baseline.mcc#") == 3


def test_analyze_with_outputs(files, tmp_path, capsys):
    js, cs = tmp_path / "a.json", tmp_path / "a.csv"
    assert main(["analyze", str(files["baseline"]), "--json", str(js), "--csv", str(cs)]) == 0
    out = capsys.readouterr().out
    assert "Separation of IPL and IPR" in out and "Not a medical device" in out
    doc = json.loads(js.read_text(encoding="utf-8"))
    assert doc["version"] == __version__ and len(doc["items"]) == 3
    assert {v["key"] for v in doc["items"][0]["values"]} >= {"ip_separation", "x60_width", "symmetry"}
    assert "ip_separation" in cs.read_text(encoding="utf-8")


def test_analyze_selected_scan_and_edge_method(files, capsys):
    assert main(["analyze", str(files["baseline"]), "--scan", "2", "--edge", "derivative"]) == 0
    out = capsys.readouterr().out
    assert "cross-plane" in out and "maximum gradient" in out and "in-plane" not in out
    with pytest.raises(SystemExit):
        main(["analyze", str(files["baseline"]), "--scan", "9"])


def test_compare_pass_and_fail(files, tmp_path, capsys):
    assert main(["compare", "-r", str(files["baseline"]), "-m", str(files["same"]), "--strict"]) == 0
    assert "VERDICT: PASS" in capsys.readouterr().out
    curves = tmp_path / "curves"
    js = tmp_path / "c.json"
    code = main(["compare", "-r", str(files["baseline"]), "-m", str(files["wide"]), "--strict", "--json", str(js),
                 "--curves", str(curves)])
    out = capsys.readouterr().out
    assert code == 1 and "VERDICT: FAIL" in out and "FAIL" in out
    doc = json.loads(js.read_text(encoding="utf-8"))
    assert doc["items"][0]["verdict"] == "fail"
    assert len(list(curves.glob("*.csv"))) == 1
    assert main(["compare", "-r", str(files["baseline"]), "-m", str(files["wide"])]) == 0  # not --strict


def test_compare_a_scan_that_ends_in_the_field(files, tmp_path, capsys):
    short = write_mcc(tmp_path / "short.mcc", [cut(profile_scan(fff_model(), step=1.0), hi=60.0)], "05-Apr-2026 08:30:00")
    js = tmp_path / "c.json"
    args = ["compare", "-r", str(files["baseline"]), "-m", str(short), "--json", str(js)]
    assert main(args) == 0 and main([*args, "--strict"]) == 1  # not a pass
    out = capsys.readouterr().out
    assert "VERDICT: INCOMPLETE" in out and "1 compared, 0 failed, 1 incomplete, 0 not compared" in out
    assert "! no value in the measurement for: Separation of IPL and IPR" in out
    item = json.loads(js.read_text(encoding="utf-8"))["items"][0]
    assert item["verdict"] == "incomplete" and "ip_separation" in item["not_evaluated"]


def test_compare_chosen_pair_needs_force(files, capsys):
    args = ["compare", "-r", str(files["baseline"]), "-m", str(files["same"]), "--ref-scan", "2", "--scan", "1"]
    assert main(args) == 2  # in-plane against cross-plane: refused
    assert "do not match" in capsys.readouterr().out
    assert main(args + ["--force"]) == 0
    assert "pairing rule overridden" in capsys.readouterr().out


def test_compare_with_left_and_right_exchanged(tmp_path, capsys):
    ref = profile_scan(fff_model(tilt=3e-4), step=1.0)
    files = [write_mcc(tmp_path / "a.mcc", [ref]), write_mcc(tmp_path / "b.mcc", [ref.mirrored()])]
    args = ["compare", "-r", str(files[0]), "-m", str(files[1])]
    assert main(args) == 0 and "fits the reference better" in capsys.readouterr().out
    assert main([*args, "--mirror"]) == 0
    out = capsys.readouterr().out
    assert "left and right exchanged on the command line" in out and "fits the reference better" not in out


def test_unreadable_file_is_named(files, tmp_path, capsys):
    bad = tmp_path / "book.xlsx"
    bad.write_bytes(b"PK\x03\x04")
    assert main(["scans", str(files["baseline"]), str(bad)]) == 2
    assert "book.xlsx: this is an Excel workbook" in capsys.readouterr().err


def test_unpaired_measurement_exit_code(files, tmp_path, capsys):
    other = write_mcc(tmp_path / "other.mcc", [profile_scan(fff_model(), step=1.0).with_meta(energy=10.0)])
    assert main(["compare", "-r", str(files["baseline"]), "-m", str(other)]) == 2
    assert "no matching reference" in capsys.readouterr().out


def test_set_values_for_bare_files(tmp_path, capsys):
    csv = tmp_path / "p.csv"
    m = fff_model()
    lines = ["x,dose"] + [f"{x:.1f},{m(x):.6f}" for x in range(-140, 141)]
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert main(["analyze", str(csv), "--curve", "inplane", "--set", "fff=yes", "--set", "field=200",
                 "--set", "energy=6"]) == 0
    out = capsys.readouterr().out
    assert "Separation of IPL and IPR" in out and "set on the command line" in out
    with pytest.raises(SystemExit):
        main(["analyze", str(csv), "--set", "colour=blue"])


def test_the_beam_type_is_used_only_where_a_file_is_silent(tmp_path, capsys):
    """--beam fff for a set of files with electrons: the electron curve was analysed as photons and lost R50."""
    electrons = depth_scan(ElectronPDD(), step=1.0, depth=110.0, modality=Modality.ELECTRON, energy=6.0)
    write_mcc(tmp_path / "e.mcc", [electrons], "05-Jan-2026 08:30:00")
    small = profile_scan(flat_model(e=15.0), step=1.0, field=30.0)
    (tmp_path / "bare.csv").write_text("position,dose\n" + "\n".join(f"{x:.3f},{v:.5f}" for x, v in zip(
        small.positions, small.values, strict=True)), encoding="utf-8")
    out = tmp_path / "out.json"
    files = [str(tmp_path / "e.mcc"), str(tmp_path / "bare.csv")]
    for extra in (["--beam", "fff"], ["--set", "fff=yes"]):
        assert main(["analyze", *files, *extra, "--curve", "crossplane", "--set", "field=30", "--json", str(out), "-q"]) == 0
        e, bare = json.loads(out.read_text(encoding="utf-8"))["items"]
        assert e["beam"] == "electron" and "FFF" not in e["scan"]["description"]
        assert any(v["key"] == "r50" and v["value"] for v in e["values"])
        assert bare["beam"].startswith("fff") and any("set on the command line" in w for w in bare["warnings"])


def test_missing_file(capsys):
    assert main(["scans", "no-such-file.mcc"]) == 2
    assert "error" in capsys.readouterr().err
