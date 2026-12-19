"""MEASURED checks with ffmpeg and numpy: loudness, true peak, clipping, silences, level jumps, ending."""
from __future__ import annotations

import re

import numpy as np
import soundfile as sf

from . import config
from .media import run


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def ebur128(path) -> dict:
    r = run([config.ffmpeg_bin(), "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=peak=true",
             "-f", "null", "-"])
    txt = r.stderr

    def grab(pat):
        m = re.findall(pat, txt)
        return float(m[-1]) if m else None

    return {"integrated_lufs": grab(r"I:\s+(-?[\d.]+) LUFS"), "lra_lu": grab(r"LRA:\s+(-?[\d.]+) LU"),
            "true_peak_dbtp": grab(r"Peak:\s+(-?[\d.]+) dBFS")}


def silencedetect(path, noise_db: float = -50, min_s: float = 0.7) -> list[dict]:
    r = run([config.ffmpeg_bin(), "-hide_banner", "-nostats", "-i", path, "-af",
             f"silencedetect=noise={noise_db}dB:d={min_s}", "-f", "null", "-"])
    st = [float(v) for v in re.findall(r"silence_start: (-?[\d.]+)", r.stderr)]
    en = [(float(a), float(b)) for a, b in re.findall(r"silence_end: ([\d.]+) \| silence_duration: ([\d.]+)", r.stderr)]
    out = []
    for i, s in enumerate(st):
        if i < len(en):
            out.append({"start": round(max(0, s), 2), "end": round(en[i][0], 2), "dur": round(en[i][1], 2)})
        else:
            out.append({"start": round(max(0, s), 2), "end": None, "dur": None})
    return out


def clipping(x, sr, thr: float = 0.995, min_run: int = 3) -> dict:
    """Runs of >= min_run consecutive samples at/near full scale (|x| >= thr) on any channel."""
    events = []
    for ch in range(x.shape[1]):
        hot = np.abs(x[:, ch]) >= thr
        if not hot.any():
            continue
        d = np.diff(np.concatenate([[0], hot.astype(np.int8), [0]]))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        for s, e in zip(starts, ends):
            if e - s >= min_run:
                events.append((s / sr, e - s))
    events.sort()
    regions = []  # group into 0.5 s regions
    for t, n in events:
        if regions and t - regions[-1]["end"] < 0.5:
            regions[-1]["end"] = round(t, 3)
            regions[-1]["runs"] += 1
            regions[-1]["samples"] += int(n)
        else:
            regions.append({"start": round(t, 3), "end": round(t, 3), "runs": 1, "samples": int(n)})
    total = sum(n for _, n in events)
    return {"clipped_runs": len(events), "clipped_samples": int(total),
            "clipped_pct": round(100 * total / max(1, x.shape[0]), 4), "regions": regions}


def rms_curve(mono, sr, win: float = 0.1):
    n = int(sr * win)
    k = len(mono) // n if n else 0
    if k == 0:
        return np.array([])
    r = np.sqrt(np.mean(mono[:k * n].reshape(k, n) ** 2, axis=1))
    return db(r)


def level_jumps(curve_db, win: float = 0.1, jump_db: float = 12.0, floor_db: float = -45.0) -> list[dict]:
    """Sudden level jumps: 300 ms mean level changes by >= jump_db versus the previous 300 ms,
    both sides above the floor (onsets from silence are not jumps, they are starts)."""
    out = []
    k = 3
    for i in range(k, len(curve_db) - k):
        a = np.mean(curve_db[i - k:i])
        b = np.mean(curve_db[i:i + k])
        if a > floor_db and b > floor_db and abs(b - a) >= jump_db:
            t = round(i * win, 2)
            if not out or t - out[-1]["t"] > 1.0:
                out.append({"t": t, "from_db": round(float(a), 1), "to_db": round(float(b), 1),
                            "delta_db": round(float(b - a), 1)})
    return out


def ending(mono, sr) -> dict:
    """Abrupt ending: the last 50 ms is still loud and the last 500 ms shows no decay.
    Loop seam: an abrupt end at about the same level as the start (a Short built to loop)."""
    last50 = float(db(np.sqrt(np.mean(mono[-int(0.05 * sr):] ** 2))))
    prev = mono[-int(0.55 * sr):-int(0.05 * sr)]
    prev_db = float(db(np.sqrt(np.mean(prev ** 2)))) if len(prev) else -120.0
    abrupt = last50 > -35.0 and (last50 - prev_db) > -6.0
    first = mono[:int(0.5 * sr)]
    first_db = float(db(np.sqrt(np.mean(first ** 2)))) if len(first) else -120.0
    last500 = float(db(np.sqrt(np.mean(mono[-int(0.5 * sr):] ** 2))))
    loop_seam = bool(abrupt and first_db > -30 and abs(last500 - first_db) <= 6.0 and (last50 - prev_db) < 6.0)
    return {"last_50ms_db": round(last50, 1), "prev_500ms_db": round(prev_db, 1), "first_500ms_db": round(first_db, 1),
            "last_500ms_db": round(last500, 1), "abrupt": bool(abrupt), "loop_seam": loop_seam}


def measure_audio(wav48, silence_db: float = -50, silence_min_s: float = 0.7) -> dict:
    x, sr = sf.read(wav48, dtype="float32", always_2d=True)
    if len(x) == 0:
        raise ValueError("The audio stream is empty.")
    mono = x.mean(axis=1)
    curve = rms_curve(mono, sr)
    e = ebur128(wav48)
    return {
        "duration_s": round(len(x) / sr, 3), "sample_rate": sr,
        "integrated_lufs": e["integrated_lufs"], "lra_lu": e["lra_lu"], "true_peak_dbtp": e["true_peak_dbtp"],
        "sample_peak_dbfs": round(float(db(np.max(np.abs(x)))), 2),
        "clipping": clipping(x, sr),
        "silences": silencedetect(wav48, silence_db, silence_min_s),
        "silence_threshold": {"noise_db": silence_db, "min_s": silence_min_s},
        "level_jumps": level_jumps(curve),
        "ending": ending(mono, sr),
        "rms_curve_100ms_db": [round(float(v), 1) for v in curve],
    }
