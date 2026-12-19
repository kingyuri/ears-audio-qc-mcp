"""MEASURED timing checks: SFX against a cue sheet, and audio transients against visual cuts."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config
from .media import run


def scene_cuts(video, thr: float = 0.3) -> list[float]:
    r = run([config.ffmpeg_bin(), "-hide_banner", "-nostats", "-i", video, "-vf",
             f"scale=320:-2,select='gt(scene,{thr})',showinfo", "-an", "-f", "null", "-"])
    return [float(t) for t in re.findall(r"pts_time:([\d.]+)", r.stderr)]


def onsets(mono, sr, hop: float = 0.01) -> list[float]:
    """Spectral-flux onset times (s) for transients such as hits and impacts."""
    n = int(sr * hop)
    win = 2048
    frames = (len(mono) - win) // n
    if frames <= 2:
        return []
    w = np.hanning(win)
    prev = None
    flux = np.zeros(frames)
    for i in range(frames):
        spec = np.abs(np.fft.rfft(mono[i * n:i * n + win] * w))
        if prev is not None:
            flux[i] = np.sum(np.maximum(spec - prev, 0))
        prev = spec
    flux = flux / (flux.max() + 1e-9)
    thr = np.median(flux) + 2.5 * np.std(flux)
    out, last = [], -1
    for i in range(1, frames - 1):
        if flux[i] > thr and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1] and (i - last) * hop > 0.08:
            out.append(round(i * hop + 0.5 * win / sr, 3))  # frame centre
            last = i
    return out


def load_cues(cues_path) -> list[dict]:
    """Cue sheet: {"cues": [{"t": seconds, "name": "..."}]} or a bare list of the same objects."""
    d = json.loads(Path(cues_path).read_text(encoding="utf-8"))
    cues = d["cues"] if isinstance(d, dict) else d
    return [{"t": float(c["t"]), "name": str(c.get("name", ""))} for c in cues]


def cue_sync(wav, cues_path, window: float = 0.3) -> dict:
    """SFX timing against the build's cue sheet: for each expected impact time, the nearest audio onset
    within +/- window. Returns per-cue offsets, the best global shift and cues with no onset."""
    cues = load_cues(cues_path)
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    mono = x.mean(axis=1)
    if sr > 24000:
        mono, sr = mono[::2], sr // 2
    ons = np.array(onsets(mono, sr, hop=0.005))
    rows = []
    dur = len(mono) / sr
    for c in cues:
        t = c["t"]
        if t > dur - 0.1:
            continue
        near = ons[np.abs(ons - t) <= window] if len(ons) else np.array([])
        if len(near):
            o = float(near[np.argmin(np.abs(near - t))])
            rows.append({"name": c["name"], "cue_t": t, "onset_t": round(o, 3), "offset_s": round(o - t, 3)})
        else:
            rows.append({"name": c["name"], "cue_t": t, "onset_t": None, "offset_s": None})
    ts = np.array([r["cue_t"] for r in rows])
    best = (0, 0.0)  # the single shift that lines up the most cues with an onset (within +/- 25 ms)
    if len(ons) and len(ts):
        for lag in np.arange(-0.35, 0.3501, 0.005):
            hits = int(sum(np.min(np.abs(ons - (t + lag))) <= 0.025 for t in ts))
            if hits > best[0] or (hits == best[0] and abs(lag) < abs(best[1])):
                best = (hits, float(lag))
    zero_hits = int(sum(np.min(np.abs(ons - t)) <= 0.025 for t in ts)) if len(ons) and len(ts) else 0
    if best[0] > zero_hits:  # re-match each cue around the global lag
        for r in rows:
            t = r["cue_t"] + best[1]
            near = ons[np.abs(ons - t) <= 0.06]
            if len(near):
                o = float(near[np.argmin(np.abs(near - t))])
                r["onset_t"], r["offset_s"] = round(o, 3), round(o - r["cue_t"], 3)
            else:
                r["onset_t"], r["offset_s"] = None, None
    offs = [r["offset_s"] for r in rows if r["offset_s"] is not None]
    res = {"cues": len(rows), "matched": len(offs), "rows": rows, "global_lag_s": round(best[1], 3),
           "cues_aligned_at_global_lag": best[0], "cues_aligned_at_zero": zero_hits,
           "missing": [r for r in rows if r["offset_s"] is None]}
    if offs:
        res["median_offset_s"] = round(float(np.median(offs)), 3)
        res["iqr_s"] = round(float(np.percentile(offs, 75) - np.percentile(offs, 25)), 3)
        res["late_or_early"] = [r for r in rows if r["offset_s"] is not None
                                and abs(r["offset_s"] - res["median_offset_s"]) > 0.08]
    return res


def av_sync(video, music_or_mix_wav, max_lag: float = 0.25) -> dict:
    """Compare hard visual cuts with the nearest audio transients. Many editors cut on hits; a consistent
    signed lag across cuts suggests the SFX/music track is offset."""
    cuts = scene_cuts(video)
    x, sr = sf.read(music_or_mix_wav, dtype="float32", always_2d=True)
    mono = x.mean(axis=1)
    if sr > 22050:
        mono = mono[::2]
        sr //= 2
    ons = np.array(onsets(mono, sr))
    lags = []
    for c in cuts:
        if len(ons) == 0:
            break
        j = int(np.argmin(np.abs(ons - c)))
        lag = float(ons[j] - c)
        if abs(lag) <= max_lag:
            lags.append(round(lag, 3))
    res = {"cuts": len(cuts), "onsets": int(len(ons)), "cuts_near_onset": len(lags),
           "onset_density_per_10s": round(10 * len(ons) / max(1e-6, len(mono) / sr), 1)}
    if len(lags) >= 4:
        res["median_lag_s"] = round(float(np.median(lags)), 3)
        res["lag_iqr_s"] = round(float(np.percentile(lags, 75) - np.percentile(lags, 25)), 3)
    return res
