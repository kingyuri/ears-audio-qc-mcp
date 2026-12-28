"""Environment check: which parts of EARS can run on this machine."""
from __future__ import annotations

import platform
import shutil
import sys

from . import ENGINE_VERSION, __version__, ai_review, config, listen
from .media import run
from .speech import probe_worker


def _version(cmd) -> str | None:
    if not shutil.which(cmd):
        return None
    try:
        r = run([cmd, "-version"], timeout=20)
        return (r.stdout or r.stderr).splitlines()[0][:120]
    except Exception:
        return None


def check() -> dict:
    ff, fp = _version(config.ffmpeg_bin()), _version(config.ffprobe_bin())
    w = probe_worker()
    ear = listen.probe()
    ai = ai_review.configured()
    gpu = ai_review.gpu_mem()
    caps = {
        "measurements (loudness, peaks, clipping, silence, ending)": bool(ff and fp),
        "speech checks (Whisper: script, captions, unclear speech)": bool(ff and w.get("faster_whisper")),
        "voice/music balance and voice character (Demucs)": bool(ff and w.get("demucs")),
        "SFX cue sync and AV cut sync": bool(ff and fp),
        "listening: name the sounds and voices": bool(ff and ear.get("torch") and ear.get("transformers")),
        "listening: find any sound you describe": bool(ff and ear.get("torch") and ear.get("finder")),
        "listening under the talking (Demucs)": bool(ff and w.get("demucs") and ear.get("torch")),
        "AI listening review (experimental)": ai["mode"] is not None,
    }
    tips = []
    if not ff or not fp:
        tips.append("Install ffmpeg (includes ffprobe) and put it on PATH, or set EARS_FFMPEG / EARS_FFPROBE.")
    if not w.get("faster_whisper"):
        tips.append('For speech checks: pip install "ears-audio-qc-mcp[whisper]" (or set EARS_WORKER_PYTHON).')
    if not w.get("demucs"):
        tips.append('For music balance and voice character: pip install "ears-audio-qc-mcp[stems]".')
    if not (ear.get("torch") and ear.get("transformers")):
        tips.append('For listening: pip install "ears-audio-qc-mcp[listen]" (or set EARS_LISTEN_PYTHON).')
    return {
        "ears_version": __version__, "engine_version": ENGINE_VERSION,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "ffmpeg": ff, "ffprobe": fp, "worker_python": config.worker_python(), "worker": w,
        "listen_python": config.listen_python(), "listener": ear,
        "whisper_model": config.whisper_model(), "whisper_device": config.whisper_device(),
        "ai_review": ai, "nvidia_gpu": None if gpu is None else {"used_mb": gpu[0], "free_mb": gpu[1]},
        "allowed_dirs": [str(p) for p in config.allowed_roots()] if config.allowed_roots() else "any",
        "can_run": caps, "tips": tips,
    }
