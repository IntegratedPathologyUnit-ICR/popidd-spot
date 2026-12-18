"""Smoke test of an installed SPOT wheel, run by CI on Linux, Windows and macOS.

    uv run --isolated --no-project --with dist/<wheel> python -P .github/scripts/smoke_test.py VERSION SAMPLE_CSV

Checks, as a user would meet them after `uvx popidd-spot`: the wheel holds every module of the source tree and they
import, the versions agree, `popidd-spot report` saves its files in a report/ folder next to the CSV, and the live
app answers. -P keeps the source tree off sys.path, so the installed package is the one tested.
"""

import importlib
import importlib.metadata
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

NAME, PACKAGE = "popidd-spot", "popidd_spot"
SOURCE = pathlib.Path(__file__).resolve().parents[2]


def check_package(version: str) -> None:
    module = importlib.import_module(PACKAGE)
    path = pathlib.Path(module.__file__).resolve()
    assert not path.is_relative_to(SOURCE), f"{PACKAGE} was imported from the source tree: {path}"
    installed = importlib.metadata.version(NAME)
    assert module.__version__ == installed == version, (module.__version__, installed, version)
    in_wheel = sorted(
        ".".join(f.with_suffix("").parts).removesuffix(".__init__")
        for f in importlib.metadata.files(NAME) or []
        if f.suffix == ".py" and f.parts[0] == PACKAGE
    )
    in_source = sorted(
        ".".join(f.relative_to(SOURCE).with_suffix("").parts).removesuffix(".__init__")
        for f in (SOURCE / PACKAGE).rglob("*.py")
    )
    assert in_wheel == in_source, f"modules missing from the wheel: {sorted(set(in_source) - set(in_wheel))}"
    assert (path.parent / "assets" / "spot-mark.svg").is_file(), "logo missing from the wheel"
    for name in in_wheel:
        if name != f"{PACKAGE}.__main__":  # runs the command on import
            importlib.import_module(name)
    print(f"{NAME} {installed} imports from {path.parent}: {', '.join(in_wheel)}")


def run(*args: str, cwd: pathlib.Path) -> str:
    result = subprocess.run([COMMAND, *args], cwd=cwd, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, f"popidd-spot {' '.join(args)} failed:\n{result.stdout}\n{result.stderr}"
    return result.stdout


def check_report(version: str, sample: pathlib.Path, work: pathlib.Path) -> None:
    assert run("--version", cwd=work).strip() == f"SPOT {version}"
    csv = work / "data" / "my export.csv"  # a space in the path, as in many users' folders
    csv.parent.mkdir()
    shutil.copy(sample, csv)
    out = run("report", str(csv), "--export-csv", cwd=work)
    saved = sorted(p.name for p in (csv.parent / "report").iterdir())
    assert saved == ["SPOTqc-data_Training_Tonsil.csv", "SPOTqc-report_Training_Tonsil.html"], saved
    html = (csv.parent / "report" / "SPOTqc-report_Training_Tonsil.html").read_text(encoding="utf-8")
    assert f"with SPOT {version}" in html
    print(out.strip())


def check_live(sample: pathlib.Path, work: pathlib.Path, timeout: float = 180) -> None:
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    url = f"http://localhost:{port}/app"
    server = subprocess.Popen(
        [COMMAND, str(sample), "--no-browser", "--port", str(port)],
        cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        deadline = time.monotonic() + timeout
        while True:
            assert server.poll() is None, f"the live app exited:\n{server.communicate()[0]}"
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    page = response.read().decode("utf-8")
                break
            except OSError:
                assert time.monotonic() < deadline, f"no answer from {url} after {timeout:.0f} s"
                time.sleep(2)
        assert "Spatial Profiling Overview Tool" in page, page[:500]
        print(f"live app answered at {url}")
    finally:
        server.kill()
        server.communicate()


if __name__ == "__main__":
    version, sample = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
    COMMAND = shutil.which("popidd-spot")
    assert COMMAND, "the popidd-spot command is not on PATH"
    check_package(version)
    with tempfile.TemporaryDirectory() as work:
        check_report(version, sample, pathlib.Path(work))
        check_live(sample, pathlib.Path(work))
