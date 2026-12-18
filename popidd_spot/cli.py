"""The `popidd-spot` command.

    popidd-spot [CSV]            open SPOT in the web browser, with CSV loaded if given
    popidd-spot report [CSV]     save a static HTML report of CSV

Exports go to a report/ folder next to CSV. Without a CSV, SPOT uses the first CSV in an input/ folder where it
is started and saves exports to report/ there. This module imports only the standard library, so that `--help`
is instant: the app (popidd_spot.app) is imported, or served, only once the arguments are checked.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from collections.abc import Sequence
from pathlib import Path

from popidd_spot import __version__

# How the options reach popidd_spot.app, which `panel serve` runs in a fresh namespace for every browser session.
INPUT_ENV = "POPIDD_SPOT_INPUT"
OUTPUT_DIR_ENV = "POPIDD_SPOT_OUTPUT_DIR"

DEFAULT_PORT = 5006

CSV_HELP = (
    "cell metadata CSV exported from AtoMx. If left out, SPOT uses the first CSV in the 'input' folder where it "
    "is started"
)
OUTPUT_DIR_HELP = (
    "folder to save exports to. Default: a 'report' folder next to the CSV, or in the folder SPOT is started "
    "from if no CSV is given"
)


def live_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="popidd-spot",
        description="SPOT, the Spatial Profiling Overview Tool: open it in your web browser to explore an AtoMx "
        "export. Press Ctrl+C here to stop it.",
        epilog="To save a static HTML report instead, run: popidd-spot report CSV (see popidd-spot report --help).",
    )
    parser.add_argument("csv", nargs="?", type=Path, metavar="CSV",
                        help=CSV_HELP + ". You can also load a file from the app's sidebar.")
    parser.add_argument("--output-dir", type=Path, metavar="DIR", help=OUTPUT_DIR_HELP)
    parser.add_argument("--port", type=int,
                        help=f"port to serve SPOT on. Default: {DEFAULT_PORT}, or the next free port after it")
    parser.add_argument("--no-browser", action="store_true", help="don't open the web browser")
    parser.add_argument("--version", action="version", version=f"SPOT {__version__}")
    return parser


def report_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="popidd-spot report",
        description="Save a static HTML QC report (SPOTqc-report_<run name>.html) of an AtoMx export.",
    )
    parser.add_argument("csv", nargs="?", type=Path, metavar="CSV", help=CSV_HELP + ".")
    parser.add_argument("--with-analysis", action="store_true",
                        help="also run the exploratory clustering of IF marker intensities and add the "
                        "IF Phenotypes tab to the report")
    parser.add_argument("--export-csv", action="store_true",
                        help="also save the data with the QC flag columns added (and the cluster and PC columns, "
                        "with --with-analysis) as SPOTqc-data_<run name>.csv")
    parser.add_argument("--output-dir", type=Path, metavar="DIR", help=OUTPUT_DIR_HELP)
    return parser


def configure(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Check the CSV and pass the paths on to popidd_spot.app."""
    if args.csv is not None:
        if not args.csv.is_file():
            parser.error(f"{args.csv} is not a file" if args.csv.exists() else f"{args.csv} does not exist")
        os.environ[INPUT_ENV] = str(args.csv.resolve())
    else:
        os.environ.pop(INPUT_ENV, None)
    if args.output_dir is not None:
        os.environ[OUTPUT_DIR_ENV] = str(args.output_dir.resolve())
    else:
        os.environ.pop(OUTPUT_DIR_ENV, None)


def free_port(start: int = DEFAULT_PORT, attempts: int = 100) -> int:
    """The first port from start on that nothing is listening on, so that a second SPOT can run alongside."""
    for port in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("localhost", port))
            except OSError:
                continue
            return port
    raise SystemExit(f"popidd-spot: no free port between {start} and {start + attempts - 1}; choose one with --port")


def run_live(args: argparse.Namespace) -> int:
    from panel.command import main as panel_main

    port = args.port or free_port()
    app = Path(__file__).with_name("app.py")
    # `panel serve` reads its arguments from sys.argv.
    sys.argv = ["panel", "serve", str(app), "--port", str(port), *([] if args.no_browser else ["--show"])]
    print(f"SPOT {__version__} is starting at http://localhost:{port}/app (press Ctrl+C to stop it)", flush=True)
    try:
        panel_main()
    except KeyboardInterrupt:
        pass
    return 0


def run_report(args: argparse.Namespace) -> int:
    from popidd_spot import app  # loads the CSV

    for path in app.generate_report(with_analysis=args.with_analysis, export_csv=args.export_csv):
        print(f"Saved {path.resolve()}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["report"]:
        parser, run = report_parser(), run_report
        argv = argv[1:]
    else:
        parser, run = live_parser(), run_live
    args = parser.parse_args(argv)
    configure(parser, args)
    return run(args)
