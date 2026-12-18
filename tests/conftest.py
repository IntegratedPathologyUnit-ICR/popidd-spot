import importlib
import os
from pathlib import Path

import pytest

from popidd_spot.cli import INPUT_ENV, OUTPUT_DIR_ENV

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "input" / "sample_input_data.csv"


@pytest.fixture(scope="session")
def sample_csv() -> Path:
    assert SAMPLE_CSV.is_file(), f"sample data missing: {SAMPLE_CSV}"
    return SAMPLE_CSV


@pytest.fixture(scope="session")
def app(sample_csv, tmp_path_factory):
    """popidd_spot.app, imported the way `popidd-spot report` imports it: with the sample CSV loaded at import.

    The module holds the app's state, so this is imported once per test session. Exports default to a temporary
    folder; tests that check where exports go set OUTPUT_DIR_ENV themselves (with monkeypatch).
    """
    saved = {key: os.environ.get(key) for key in (INPUT_ENV, OUTPUT_DIR_ENV)}
    os.environ[INPUT_ENV] = str(sample_csv)
    os.environ[OUTPUT_DIR_ENV] = str(tmp_path_factory.mktemp("exports"))
    try:
        yield importlib.import_module("popidd_spot.app")
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
