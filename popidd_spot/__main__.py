"""`python -m popidd_spot` runs the same as the `popidd-spot` command."""

import sys

from popidd_spot.cli import main

sys.exit(main())
