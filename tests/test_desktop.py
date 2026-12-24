"""The app on a user's computer: the Windows program (desktop.py) and ``gamma-analyzer app``. Only this computer may reach
it, nothing is sent, a second start finds its own port, and Streamlit's options are passed on. The built program itself is
tested by ``tools/check_exe.py``."""

import socket
import sys
import threading
import urllib.request

import pytest

pytest.importorskip("streamlit")

from streamlit.web import bootstrap  # noqa: E402

from gamma_analyzer import cli, desktop  # noqa: E402


@pytest.fixture
def started(monkeypatch):
    """What Streamlit would be started with, and the pages that would be opened."""
    seen = {"opened": []}
    monkeypatch.setattr(bootstrap, "load_config_options", lambda options: seen.update(loaded=options))
    monkeypatch.setattr(bootstrap, "run", lambda path, is_hello, args, options: seen.update(path=path, options=options))
    monkeypatch.setattr(desktop, "_open_when_ready", lambda port, url: seen["opened"].append(url))
    return seen


def test_a_double_click_starts_the_app_for_this_computer_only(started, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gamma-analyzer.exe"])
    assert desktop.main() == 0
    options = started["options"]
    assert options["server.address"] == "127.0.0.1" and options["browser.gatherUsageStats"] is False
    assert options["client.toolbarMode"] == "viewer"  # no "Deploy" button
    assert started["loaded"] == options and started["path"].endswith("app.py")
    url = f"http://127.0.0.1:{options['server.port']}"
    text = capsys.readouterr().out
    assert url in text and "Close it to stop" in text and "Not a medical device" in text
    assert started["opened"] == [url]


def test_with_arguments_it_is_the_command_line(started, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gamma-analyzer.exe", "--version"])
    with pytest.raises(SystemExit) as exc:
        desktop.main()
    assert exc.value.code == 0 and "options" not in started
    assert capsys.readouterr().out.strip().endswith(desktop.__version__)


@pytest.mark.parametrize("address", ["127.0.0.1", "0.0.0.0"])
def test_a_second_start_takes_the_next_port(address):
    with socket.socket() as other:
        other.bind((address, 0))
        other.listen()
        used = other.getsockname()[1]
        assert desktop.free_port(used) > used


@pytest.mark.parametrize("args", [["--server.port", "8765", "--server.headless", "true"],
                                  ["--server.port=8765", "--server.headless=true"]])
def test_streamlit_options_in_the_program(started, monkeypatch, args):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert cli.main(["app", *args]) == 0
    assert started["options"]["server.port"] == 8765 and started["options"]["server.address"] == "127.0.0.1"
    assert started["opened"] == []


@pytest.mark.parametrize("args", [["--server.port"], ["8765"]])
def test_an_incomplete_option_is_explained(started, monkeypatch, capsys, args):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert cli.main(["app", *args]) == 2
    assert "such as --server.port 8600" in capsys.readouterr().err


def test_the_app_command_passes_streamlit_options_on(monkeypatch):
    called = []
    monkeypatch.setattr(cli.subprocess, "call", lambda command: called.append(command) or 0)
    assert cli.main(["app", "--server.port", "8600"]) == 0
    command = called[0]
    assert command[1:4] == ["-m", "streamlit", "run"] and command[-2:] == ["--server.port", "8600"]
    assert command[command.index("--server.address") + 1] == "127.0.0.1"
    assert command[command.index("--browser.gatherUsageStats") + 1] == "false"
    assert command[command.index("--client.toolbarMode") + 1] == "viewer"


def test_a_failed_start_shows_the_reason(monkeypatch, capsys):
    def fails(*args):
        raise RuntimeError("no free port between 8501 and 8600")

    monkeypatch.setattr(desktop, "free_port", fails)
    monkeypatch.setattr(sys, "argv", ["gamma-analyzer.exe"])
    assert desktop.main() == 1
    shown = capsys.readouterr()
    assert "no free port" in shown.err and "/issues" in shown.out


def test_the_server_starts_and_the_browser_opens_when_it_answers(monkeypatch):
    """The real server, in this process: it answers on 127.0.0.1 and stops again."""
    pages = []

    def opened(url: str) -> None:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url + "/_stcore/health", timeout=5) as r:
            pages.append((url, r.read()))
        server[0].stop()

    server = []
    real = bootstrap.Server

    def remember(*args, **kwargs):
        server.append(real(*args, **kwargs))
        return server[0]

    with socket.socket() as s:  # a port of its own: several test runs may go on at the same time
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setattr(desktop, "free_port", lambda: port)
    monkeypatch.setattr(bootstrap, "Server", remember)
    monkeypatch.setattr(desktop.webbrowser, "open", opened)
    monkeypatch.setattr(sys, "argv", ["gamma-analyzer.exe"])
    monkeypatch.setattr(sys, "path", list(sys.path))  # Streamlit adds the folder of the app
    give_up = threading.Timer(60, lambda: server[0].stop())
    give_up.start()
    try:
        assert desktop.main() == 0
    finally:
        give_up.cancel()
    assert pages == [(f"http://127.0.0.1:{port}", b"ok")]
