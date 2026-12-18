"""Build SPOT's in-browser site: a static folder that runs SPOT in the visitor's browser with Pyodide.

    uv run python web/build.py [--out _site]

The site is index.html, made by `panel convert` from web/spot.py, and spot.resources.zip, which holds the
popidd-spot wheel built from this checkout. The page loads Pyodide, installs the wheel and its dependencies
(Pyodide's builds of numpy, pandas, scipy, scikit-learn, ...) and runs SPOT; datasets are uploaded
from the visitor's disk into the page and never leave their browser. Serve the folder over HTTP (GitHub Pages, or
`python -m http.server -d _site` to try it locally): opening index.html as a file does not work.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TITLE = "SPOT: Spatial Profiling Overview Tool"


def run(*cmd: str, **kwargs) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "_site", help="folder to write the site to (replaced)")
    out = parser.parse_args().out.resolve()

    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        empty = tmp / "no-input"
        empty.mkdir()
        run("uv", "build", "--wheel", "--out-dir", str(tmp), cwd=ROOT)
        wheel = next(tmp.glob("popidd_spot-*.whl"))
        # panel convert runs the app once to pre-render the page shown while Pyodide loads. Point SPOT at an
        # empty folder so that it does not load (and embed) a dataset from input/.
        env = {**os.environ, "POPIDD_SPOT_INPUT": str(empty)}
        run(
            sys.executable, "-m", "panel", "convert", str(ROOT / "web" / "spot.py"),
            "--to", "pyodide", "--out", str(out), "--title", TITLE,
            # A local wheel (found from cwd) is packed into spot.resources.zip, which the page installs it from.
            "--requirements", f"./{wheel.name}",
            cwd=tmp, env=env,
        )
    (out / "spot.html").rename(out / "index.html")
    (out / ".nojekyll").touch()  # serve the files as they are, without GitHub's Jekyll step
    print(f"Site written to {out}")


if __name__ == "__main__":
    main()
