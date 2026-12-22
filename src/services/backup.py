"""Copies of everything the user cannot download again.

A backup is one zip in data/backups/: the database, plus the small files beside
it — accounts, friends, settings, assessments, Steam sign-ins and API keys. Not
the demos, which are large, and which the database is made from.

Three things make one:

  - The user, from Settings -> Backups.
  - A new version, the first time it starts. The app never installs an update
    itself, so there is no moment before one that it could catch. What it can
    do is act before the new code opens the database, which is the first point
    at which an update can change anything. "New" means the code differs, not
    only the version number: a local rebuild is an update too.
  - A restore, of what it is about to replace.

The database is copied with SQLite's own backup call rather than as a file.
Copying the file while an import is writing to it produces something that opens
and is wrong.

It holds credentials, so it is readable by its owner only where the filesystem
can express that, and nothing here sends one anywhere.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import zipfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import store as store_module
from src.config.settings import PROJECT_ROOT
from src.config.store import JsonStore
from src.version import APP_VERSION

MANUAL, UPDATE, RESTORE = "manual", "update", "restore"

# How many of each kind to keep. Manual ones are never removed: someone asked
# for those.
KEEP = {UPDATE: 5, RESTORE: 3}

FORMAT = 1
MANIFEST = "backup.json"
DATABASE = "database.db"
FILES = "files/"

# How long a restore waits for whatever is using the database.
LOCK_SECONDS = 30.0

_NAME = re.compile(r"^pr1maly-(\d{8}-\d{6})(?:-\d+)?-(manual|update|restore)\.zip$")

# What the last start was running. Describes the installation rather than the
# user, so it is neither backed up nor restored.
_last_run_store = JsonStore("last_run.json")

_lock = threading.RLock()

# Why the copy before an update could not be made, until one succeeds.
_update_problem: str | None = None


class BackupFailed(Exception):
    """No backup was made, or the one asked for cannot be used."""


class DatabaseDamaged(BackupFailed):
    """The file is there and is not a database this app can read."""


class BackupNotFound(Exception):
    """There is no backup by that name."""


def backup_dir() -> Path:
    return store_module.DATA_DIR / "backups"


def update_problem() -> str | None:
    return _update_problem


# ---------------------------------------------------------------------------
# What goes in
# ---------------------------------------------------------------------------


def _is_user_file(name: str) -> bool:
    """Whether a file directly under data/ belongs in a backup."""
    if name == "steamID":
        return True
    return name.endswith(".json") and not name.startswith(".") and name != _last_run_store.name


def _user_files() -> list[Path]:
    root = store_module.DATA_DIR
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if _is_user_file(p.name) and p.is_file())


def _has_database(db_path: Path) -> bool:
    return db_path.is_file() and db_path.stat().st_size > 0


def _source_state(db_path: Path) -> dict[str, list[int]]:
    """Size and time of everything a backup reads, to tell whether it changed."""
    state = {}
    for path in (db_path, *_user_files()):
        info = path.stat()
        state[path.name] = [info.st_size, info.st_mtime_ns]
    return state


def _check_database(path: Path) -> int:
    """The number of matches in a database file. Raises if it is damaged."""
    try:
        with closing(sqlite3.connect(path)) as conn:
            result = conn.execute("PRAGMA quick_check(1)").fetchone()[0]
            if result != "ok":
                raise DatabaseDamaged(f"The database is damaged: {result}")
            return int(conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0])
    except sqlite3.DatabaseError as exc:
        raise DatabaseDamaged(f"The database is damaged: {exc}") from exc


def _copy_database(source: Path, target: Path) -> None:
    """Copy one database over another, as a single transaction on both.

    sqlite3's backup retries for ever when a file is locked, so this gives up
    after a while rather than leaving the request hanging.
    """
    deadline = time.monotonic() + LOCK_SECONDS

    def give_up(status: int, _remaining: int, _total: int) -> None:
        busy = status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
        if busy and time.monotonic() > deadline:
            raise BackupFailed("The database is in use. Try again when the import has finished.")

    with closing(sqlite3.connect(source, timeout=1)) as src, \
            closing(sqlite3.connect(target, timeout=1)) as dst:
        try:
            src.backup(dst, progress=give_up)
        except sqlite3.OperationalError:
            raise  # locked, or no space: the file itself is fine
        except sqlite3.DatabaseError as exc:
            raise DatabaseDamaged(f"The database is damaged: {exc}") from exc


# ---------------------------------------------------------------------------
# Making and listing
# ---------------------------------------------------------------------------


def create(reason: str, db_path: Path) -> dict[str, Any]:
    """Make a backup and return its description. Raises BackupFailed."""
    with _lock:
        if not _has_database(db_path):
            raise BackupFailed("There is nothing to back up yet: no matches have been imported.")
        try:
            return _create(reason, db_path)
        except (OSError, sqlite3.Error, zipfile.BadZipFile) as exc:
            raise BackupFailed(f"The backup could not be written: {exc}") from exc


def _create(reason: str, db_path: Path) -> dict[str, Any]:
    folder = backup_dir()
    folder.mkdir(parents=True, exist_ok=True)

    state = _source_state(db_path)
    now = datetime.now(UTC)

    # In the same folder, so the finished file is renamed into place rather than
    # copied, and a half-written one never carries a backup's name.
    with tempfile.TemporaryDirectory(prefix=".partial-", dir=folder) as work:
        snapshot = Path(work) / DATABASE
        _copy_database(db_path, snapshot)
        manifest = {
            "format": FORMAT,
            "created_at": now.isoformat(),
            "reason": reason,
            "app_version": APP_VERSION,
            "matches": _check_database(snapshot),
            "source": state,
        }

        archive = Path(work) / "backup.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
            zf.writestr(MANIFEST, json.dumps(manifest, indent=2))
            zf.write(snapshot, DATABASE)
            for path in _user_files():
                zf.write(path, FILES + path.name)

        # Read it back. A backup is only worth having if it opens, and the
        # moment to find out is while the original still exists.
        with zipfile.ZipFile(archive) as zf:
            damaged = zf.testzip()
        if damaged:
            raise BackupFailed(f"The backup did not read back correctly ({damaged}).")

        try:
            os.chmod(archive, 0o600)
        except OSError:
            pass  # filesystem does not support it

        target = _free_name(folder, now, reason)
        os.replace(archive, target)

    _prune(reason)
    return _describe(target)


def _free_name(folder: Path, when: datetime, reason: str) -> Path:
    stamp = when.strftime("%Y%m%d-%H%M%S")
    target = folder / f"pr1maly-{stamp}-{reason}.zip"
    counter = 2
    while target.exists():
        target = folder / f"pr1maly-{stamp}-{counter}-{reason}.zip"
        counter += 1
    return target


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(path) as zf:
            manifest = json.loads(zf.read(MANIFEST))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return {}
    return manifest if isinstance(manifest, dict) else {}


def _describe(path: Path) -> dict[str, Any]:
    manifest = _read_manifest(path)
    match = _NAME.match(path.name)
    return {
        "name": path.name,
        "created_at": manifest.get("created_at"),
        "reason": match.group(2) if match else manifest.get("reason"),
        "app_version": manifest.get("app_version"),
        "matches": manifest.get("matches"),
        "size_bytes": path.stat().st_size,
        "usable": manifest.get("format") == FORMAT,
    }


def _paths() -> list[Path]:
    """Every backup, newest first."""
    folder = backup_dir()
    if not folder.is_dir():
        return []
    found = [p for p in folder.iterdir() if _NAME.match(p.name) and p.is_file()]
    return sorted(found, key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)


def list_backups() -> list[dict[str, Any]]:
    return [_describe(path) for path in _paths()]


def _prune(reason: str) -> None:
    """Drop the oldest automatic backups beyond the limit for their kind.

    Never the one holding the most matches. If a history is lost and nobody
    notices, a few updates later every recent copy is of the empty database,
    and the one being removed is the only one that matters.
    """
    limit = KEEP.get(reason)
    if limit is None:
        return
    entries = list_backups()
    fullest = max((e["matches"] or 0 for e in entries), default=0)
    fullest_name = next((e["name"] for e in entries if (e["matches"] or 0) == fullest), None)
    for entry in [e for e in entries if e["reason"] == reason][limit:]:
        if entry["name"] != fullest_name:
            (backup_dir() / entry["name"]).unlink(missing_ok=True)


def _find(name: str) -> Path:
    # The name comes from a URL. The pattern admits no separator, so what
    # matches it cannot be outside the folder.
    path = backup_dir() / name
    if not _NAME.match(name) or not path.is_file():
        raise BackupNotFound(name)
    return path


def delete(name: str) -> None:
    with _lock:
        _find(name).unlink()


def delete_all() -> None:
    with _lock:
        for path in [*_paths(), *backup_dir().glob("damaged-*.db*")]:
            path.unlink()


# ---------------------------------------------------------------------------
# Before an update
# ---------------------------------------------------------------------------


def running_build() -> str:
    """A fingerprint of the code that reads and writes the user's data.

    The pinned requirements count: a new demo parser changes what is stored
    without a line of this application changing.
    """
    digest = hashlib.sha256(APP_VERSION.encode())
    top = [p for p in (PROJECT_ROOT / "api.py", PROJECT_ROOT / "requirements.txt") if p.is_file()]
    for path in sorted([*top, *(PROJECT_ROOT / "src").rglob("*.py")]):
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode())
        # Line endings differ between a Windows checkout and the image built
        # from it, and that is not an update.
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def before_update(db_path: Path) -> dict[str, Any] | None:
    """Back up if this is the first start of different code. Call before
    anything opens the database.

    A failure does not stop the app. It is reported, and because the new build
    is not recorded as seen, the next start tries again.
    """
    global _update_problem
    _update_problem = None

    build = running_build()
    if _last_run_store.read().get("build") == build:
        return None

    made = None
    if _has_database(db_path) and not _already_saved(db_path):
        try:
            made = create(UPDATE, db_path)
        except BackupFailed as exc:
            _update_problem = str(exc)
            return None
    _last_run_store.write({"build": build, "version": APP_VERSION})
    return made


def _already_saved(db_path: Path) -> bool:
    """Whether the newest backup is of exactly what is there now.

    Without this, developing with --reload would make a copy for every save.
    """
    newest = next(iter(_paths()), None)
    return newest is not None and _read_manifest(newest).get("source") == _source_state(db_path)


# ---------------------------------------------------------------------------
# Going back
# ---------------------------------------------------------------------------


def restore(name: str, db_path: Path) -> dict[str, Any]:
    """Put a backup back, first saving what it replaces.

    Everything is unpacked and checked before anything is overwritten. Files
    that exist now and did not then are left alone.
    """
    with _lock:
        path = _find(name)
        try:
            return _restore(path, db_path)
        except (OSError, KeyError, sqlite3.Error, zipfile.BadZipFile) as exc:
            raise BackupFailed(f"The backup could not be restored: {exc}") from exc


def _restore(path: Path, db_path: Path) -> dict[str, Any]:
    if _read_manifest(path).get("format") != FORMAT:
        raise BackupFailed("This file is not a backup this version can read.")

    with tempfile.TemporaryDirectory(prefix=".partial-", dir=backup_dir()) as work:
        database = Path(work) / DATABASE
        files: dict[str, tuple[bytes, int]] = {}
        with zipfile.ZipFile(path) as zf:
            with zf.open(DATABASE) as packed, database.open("wb") as unpacked:
                shutil.copyfileobj(packed, unpacked)
            for info in zf.infolist():
                file_name = info.filename.removeprefix(FILES)
                if info.filename.startswith(FILES) and _is_user_file(file_name) \
                        and Path(file_name).name == file_name and "\\" not in file_name:
                    files[file_name] = (zf.read(info), info.external_attr >> 16 & 0o777)
        matches = _check_database(database)

        saved = None
        if _has_database(db_path):
            try:
                saved = _create(RESTORE, db_path)["name"]
            except DatabaseDamaged:
                # The one case where a restore is most needed and a backup of
                # the present state is impossible. Keep the file as it is.
                saved = _set_aside(db_path)

        db_path.parent.mkdir(parents=True, exist_ok=True)
        _copy_database(database, db_path)
        for file_name, (content, mode) in files.items():
            _replace_file(store_module.DATA_DIR / file_name, content, mode)

    return {"restored": path.name, "matches": matches, "saved": saved}


def _set_aside(db_path: Path) -> str:
    """Move an unreadable database out of the way, with its journal."""
    name = f"damaged-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}.db"
    for suffix in ("", "-journal", "-wal", "-shm"):
        part = db_path.with_name(db_path.name + suffix)
        if part.is_file():
            os.replace(part, backup_dir() / (name + suffix))
    return name


def _replace_file(target: Path, content: bytes, mode: int) -> None:
    tmp = target.with_name(f".{target.name}.tmp")
    try:
        tmp.write_bytes(content)
        try:
            os.chmod(tmp, mode or 0o600)
        except OSError:
            pass  # filesystem does not support it
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
