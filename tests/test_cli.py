"""The `popidd-spot` command: arguments, where paths go, the live server's command line, and a full report run."""

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from popidd_spot import __version__, cli
from popidd_spot.cli import INPUT_ENV, OUTPUT_DIR_ENV


@pytest.fixture
def clean_env(monkeypatch):
    """Start without the variables the CLI sets, and restore them afterwards (cli.configure sets and clears them)."""
    monkeypatch.delenv(INPUT_ENV, raising=False)
    monkeypatch.delenv(OUTPUT_DIR_ENV, raising=False)


@pytest.fixture
def calls(monkeypatch, clean_env):
    """Replace the live app and the report with stubs that record their arguments."""
    recorded = []
    monkeypatch.setattr(cli, "run_live", lambda args: recorded.append(("live", args)) or 0)
    monkeypatch.setattr(cli, "run_report", lambda args: recorded.append(("report", args)) or 0)
    return recorded


@pytest.fixture
def csv(tmp_path) -> Path:
    path = tmp_path / "data" / "export.csv"
    path.parent.mkdir()
    path.write_text("fov,nCount_RNA\n1,10\n")
    return path


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(["--version"])
    assert exit_.value.code == 0
    assert capsys.readouterr().out.strip() == f"SPOT {__version__}"


def test_help_points_to_the_report_command(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "popidd-spot report" in capsys.readouterr().out


@pytest.mark.parametrize("command", [[], ["report"]])
def test_missing_csv_is_an_error(command, tmp_path, capsys, calls):
    with pytest.raises(SystemExit) as exit_:
        cli.main([*command, str(tmp_path / "missing.csv")])
    assert exit_.value.code == 2
    assert "does not exist" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main([*command, str(tmp_path)])
    assert "is not a file" in capsys.readouterr().err
    assert calls == []


def test_report_with_a_csv(csv, calls):
    assert cli.main(["report", str(csv), "--with-analysis", "--export-csv"]) == 0
    [(command, args)] = calls
    assert command == "report" and args.with_analysis and args.export_csv
    assert os.environ[INPUT_ENV] == str(csv.resolve())
    assert OUTPUT_DIR_ENV not in os.environ  # the app saves next to the CSV


def test_live_with_a_csv_and_output_dir(csv, tmp_path, calls, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main([str(csv.relative_to(tmp_path)), "--output-dir", "out"]) == 0
    [(command, _)] = calls
    assert command == "live"
    assert os.environ[INPUT_ENV] == str(csv.resolve())
    assert os.environ[OUTPUT_DIR_ENV] == str((tmp_path / "out").resolve())


def test_no_csv_clears_earlier_settings(calls, monkeypatch):
    monkeypatch.setenv(INPUT_ENV, "earlier.csv")
    monkeypatch.setenv(OUTPUT_DIR_ENV, "earlier")
    assert cli.main(["report"]) == 0
    assert INPUT_ENV not in os.environ and OUTPUT_DIR_ENV not in os.environ


def test_free_port_skips_a_busy_port():
    port = cli.free_port(start=cli.DEFAULT_PORT + 200)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("localhost", port))
        busy.listen()
        assert cli.free_port(start=port) > port


@pytest.mark.parametrize("browser", [True, False])
def test_live_serves_the_app_with_panel(browser, monkeypatch, capsys):
    import panel.command

    served = []
    monkeypatch.setattr(sys, "argv", sys.argv)  # run_live replaces sys.argv; restore it afterwards
    monkeypatch.setattr(panel.command, "main", lambda: served.append(list(sys.argv)))
    args = cli.live_parser().parse_args(["--port", "5999", *([] if browser else ["--no-browser"])])
    assert cli.run_live(args) == 0

    [argv] = served
    app_file = Path(cli.__file__).with_name("app.py")
    assert argv[:5] == ["panel", "serve", str(app_file), "--port", "5999"]
    assert ("--show" in argv) == browser
    assert app_file.is_file()
    assert "http://localhost:5999/app" in capsys.readouterr().out


@pytest.mark.slow
def test_report_command_end_to_end(sample_csv, tmp_path):
    """`popidd-spot report CSV --export-csv`, run as users run it, saves both files in a report/ folder by the CSV."""
    csv = tmp_path / "data" / "my_export.csv"
    csv.parent.mkdir()
    shutil.copy(sample_csv, csv)
    env = {k: v for k, v in os.environ.items() if k not in (INPUT_ENV, OUTPUT_DIR_ENV)}
    run = subprocess.run(
        [sys.executable, "-m", "popidd_spot", "report", str(csv), "--export-csv"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    report = csv.parent / "report"
    assert sorted(p.name for p in report.iterdir()) == [
        "SPOTqc-data_Training_Tonsil.csv", "SPOTqc-report_Training_Tonsil.html"
    ]
    assert f"Saved {report / 'SPOTqc-report_Training_Tonsil.html'}" in run.stdout
    assert not (tmp_path / "report").exists()  # nothing where it was started
