"""Settings (all from environment variables) and path safety.

Every setting is optional. See docs/CONFIGURATION.md for the full list.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def ffmpeg_bin() -> str:
    return env("EARS_FFMPEG", "ffmpeg")


def ffprobe_bin() -> str:
    return env("EARS_FFPROBE", "ffprobe")


def worker_python() -> str:
    """Python used for the heavy jobs (Whisper, Demucs). Defaults to this interpreter. Point it at another
    venv that already has faster-whisper / demucs installed to reuse those packages and cached models."""
    return env("EARS_WORKER_PYTHON", sys.executable)


def listen_python() -> str:
    """Python used to name sounds (needs torch and transformers). Defaults to the worker Python."""
    return env("EARS_LISTEN_PYTHON", worker_python())


def whisper_model() -> str:
    return env("EARS_WHISPER_MODEL", "medium")


def whisper_device() -> str:
    return env("EARS_WHISPER_DEVICE", "cpu")


def whisper_compute_type() -> str:
    return env("EARS_WHISPER_COMPUTE_TYPE", "int8")


def tool_available(name: str) -> bool:
    return shutil.which(name) is not None


# ---------------------------------------------------------------- path safety
class PathNotAllowed(ValueError):
    pass


def allowed_roots() -> list[Path] | None:
    """EARS_ALLOWED_DIRS: folders (separated by os.pathsep, ';' on Windows, ':' elsewhere) that the server
    may read from and write to. Unset means any path the current user can access."""
    raw = env("EARS_ALLOWED_DIRS")
    if not raw:
        return None
    return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]


def _inside(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


def safe_path(p: str | os.PathLike, *, must_exist: bool = True, kind: str = "file") -> Path:
    """Resolve a user-supplied path and enforce EARS_ALLOWED_DIRS."""
    if p is None or str(p).strip() == "":
        raise ValueError("A path is required.")
    path = Path(str(p).strip().strip('"')).expanduser().resolve()
    roots = allowed_roots()
    if roots is not None and not any(_inside(path, r) for r in roots):
        raise PathNotAllowed(f"{path} is outside EARS_ALLOWED_DIRS ({os.pathsep.join(map(str, roots))}).")
    if must_exist:
        if kind == "file" and not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        if kind == "dir" and not path.is_dir():
            raise FileNotFoundError(f"Folder not found: {path}")
        if kind == "any" and not path.exists():
            raise FileNotFoundError(f"Not found: {path}")
    return path
