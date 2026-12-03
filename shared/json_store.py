"""Atomic JSON files with an explicit failure boundary; never auto-restore balances."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


class JsonStoreError(RuntimeError):
    """The requested data could not be read or committed safely."""


def read_json(path, default_factory=dict, *, validate=None):
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
        if validate is not None and not validate(value):
            raise ValueError("invalid data structure")
        return value
    except FileNotFoundError:
        return default_factory()
    except (OSError, ValueError, TypeError) as exc:
        # Do not move/overwrite the source or restore .bak: game rewards could replay.
        raise JsonStoreError(f"{path.name}: read refused ({type(exc).__name__})") from exc


def _stage(path: Path, write):
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        return Path(name)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def atomic_write_json(path, value, *, validate=None):
    path = Path(path)
    staged = None
    backup_stage = None
    try:
        if validate is not None and not validate(value):
            raise ValueError("invalid data structure")
        encoded = json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Validate the current file before replacing it or its last valid backup.
        previous = None
        if path.exists():
            read_json(path, validate=validate)
            previous = path.read_bytes()
        staged = _stage(path, lambda handle: handle.write(encoded))
        if previous is not None:
            backup = path.with_name(path.name + ".bak")
            backup_stage = _stage(backup, lambda handle: handle.write(previous))
            os.replace(backup_stage, backup)
        os.replace(staged, path)
    except (OSError, ValueError, TypeError) as exc:
        raise JsonStoreError(f"{path.name}: commit refused ({type(exc).__name__})") from exc
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
        if backup_stage is not None:
            backup_stage.unlink(missing_ok=True)
