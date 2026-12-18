"""POPIDD's SPOT: Spatial Profiling Overview Tool, quality control for spatial transcriptomics exports from AtoMx."""

from importlib.metadata import PackageNotFoundError, version

# The version lives in pyproject.toml (bump it with `uv version --bump ...`); this reads it from the installed package.
try:
    __version__ = version("popidd-spot")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"
