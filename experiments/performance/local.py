"""Cross-platform path and atomic JSON utilities for performance model modules."""
from pathlib import Path
import contextlib
import datetime as dt
import json
import os
import time
import uuid

try:
    import msvcrt
except ImportError:  # Linux / macOS
    msvcrt = None

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / "outputs" / "taea_gcn"


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def read(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def replace(tmp, path):
    for attempt in range(12):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.08)


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex[:8] + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        if isinstance(data, str):
            f.write(data)
        else:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    replace(tmp, path)


@contextlib.contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a+b") as f:
        if msvcrt is not None:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        yield
