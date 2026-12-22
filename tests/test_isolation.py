"""The guard in conftest.py, checked where it matters: in the app's own names."""

from __future__ import annotations

import subprocess
import sys

from src import database
from src.config import store as store_module
from src.config.settings import DATA_DIR, PROJECT_ROOT


def test_the_database_under_test_is_not_a_file():
    assert str(database._DEFAULT_DB_PATH) == ":memory:"


def test_config_files_are_not_the_real_ones():
    assert DATA_DIR not in (store_module.DATA_DIR, *store_module.DATA_DIR.parents)


def test_a_file_that_imports_the_app_unprotected_is_still_safe(tmp_path):
    """The case that deleted a real database: a test module that imports
    src.database without setting DB_PATH first, run before the ones that do."""
    probe = PROJECT_ROOT / "tests" / "test_db_schema.py"
    assert "DB_PATH" not in probe.read_text(encoding="utf-8"), "pick another unprotected file"

    plugin = tmp_path / "report_path.py"
    plugin.write_text(
        "def pytest_collection_finish(session):\n"
        "    from src import database\n"
        "    print('BOUND', database._DEFAULT_DB_PATH)\n",
        encoding="utf-8",
    )
    import os

    env = {k: v for k, v in os.environ.items() if k != "DB_PATH"}
    env["PYTHONPATH"] = str(tmp_path)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-s", "-p", "report_path",
         str(probe), "tests/test_factory_reset.py"],
        cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=False,
    )
    assert "BOUND :memory:" in done.stdout, done.stdout + done.stderr
