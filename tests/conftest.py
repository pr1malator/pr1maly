"""No test may touch the data of the person running it.

The suite posts to /api/factory-reset, which deletes the database. Each file
used to protect itself by setting DB_PATH before importing the app, and that
only works if it is the first to import it: src/database.py reads the variable
once, at import. Run a different selection of files and the order changes, the
real path is what gets bound, and the reset deletes a real match history. That
happened on 2026-12-22.

pytest imports this file before any test module, so what is set here is set
first, whichever files were asked for.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

# Assigned, not setdefault: a DB_PATH already in the environment is exactly the
# one that must not be used.
os.environ["DB_PATH"] = ":memory:"

from src.config import store as store_module  # noqa: E402

# The JSON files as well: accounts, Steam tokens, API keys, backups. Tests that
# want a populated directory still point this at their own tmp_path.
_SANDBOX = Path(tempfile.mkdtemp(prefix="pr1maly-tests-"))
atexit.register(shutil.rmtree, _SANDBOX, ignore_errors=True)
store_module.DATA_DIR = _SANDBOX
