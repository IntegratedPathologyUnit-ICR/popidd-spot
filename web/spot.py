"""Entry point of the in-browser build of SPOT (see build.py): the page installs the popidd-spot wheel and runs this.

Importing the app module builds the dashboard and marks it servable, exactly as `popidd-spot` does on a desktop.
"""

import popidd_spot.app  # noqa: F401
