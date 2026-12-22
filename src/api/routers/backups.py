"""Making, listing, restoring and deleting backups. See src/services/backup.py."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.deps import _data_replaced
from src.config.settings import PROJECT_ROOT
from src.database import _DEFAULT_DB_PATH
from src.services import backup

router = APIRouter()


def _folder() -> str:
    """Relative to the installation: in Docker the full path is the container's,
    and the person reading it has no /app."""
    folder = backup.backup_dir()
    if folder.is_relative_to(PROJECT_ROOT):
        return folder.relative_to(PROJECT_ROOT).as_posix()
    return str(folder)


@router.get("/api/backups")
def list_backups():
    return {
        "backups": backup.list_backups(),
        "folder": _folder(),
        "update_problem": backup.update_problem(),
    }


@router.post("/api/backups", status_code=201)
def create_backup():
    try:
        return backup.create(backup.MANUAL, _DEFAULT_DB_PATH)
    except backup.BackupFailed as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/backups/{name}/restore")
def restore_backup(name: str):
    try:
        with _data_replaced():
            return backup.restore(name, _DEFAULT_DB_PATH)
    except backup.BackupNotFound as exc:
        raise HTTPException(status_code=404, detail="That backup does not exist.") from exc
    except backup.BackupFailed as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/api/backups/{name}")
def delete_backup(name: str):
    try:
        backup.delete(name)
    except backup.BackupNotFound as exc:
        raise HTTPException(status_code=404, detail="That backup does not exist.") from exc
    return {"deleted": name}
