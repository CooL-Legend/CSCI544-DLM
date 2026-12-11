"""Write experiment metadata and ledgers atomically."""

import json
import os
from pathlib import Path
import tempfile


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_text(path: Path | str, text: str, *, encoding: str = "utf-8") -> Path:
    """Write text atomically via same-directory temp file, fsync, and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        _fsync_directory(target.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(path: Path | str, value, *, allow_nan: bool = False) -> Path:
    """Atomically serialize JSON with fsync + os.replace."""
    return atomic_write_text(path, json.dumps(value, indent=2, allow_nan=allow_nan) + "\n")


def atomic_write_jsonl(path: Path | str, rows, *, allow_nan: bool = False) -> Path:
    """Atomically write JSONL records with fsync + os.replace."""
    payload = "".join(json.dumps(row, allow_nan=allow_nan) + "\n" for row in rows)
    return atomic_write_text(path, payload)


def save_json(path, value):
    return atomic_write_json(path, value, allow_nan=True)
