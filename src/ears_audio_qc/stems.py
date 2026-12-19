"""Voice / music separation (Demucs htdemucs, in a worker process) and dialogue-over-music balance."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .measure import rms_curve
from .speech import speech_regions, worker


def demucs(wav44, outdir) -> dict:
    r = worker("demucs", wav44, outdir, timeout=7200)
    stem = Path(outdir) / "htdemucs" / Path(wav44).stem
    if r.returncode != 0 or not (stem / "vocals.wav").exists():
        tail = r.stderr.strip()[-800:]
        if "No module named 'demucs'" in tail:
            raise RuntimeError("Demucs is not installed. Run: pip install \"ears-audio-qc-mcp[stems]\".")
        raise RuntimeError("Demucs failed: " + tail)
    return {"vocals": str(stem / "vocals.wav"), "music": str(stem / "no_vocals.wav")}


def balance(stems, transcript, win: float = 0.5) -> dict:
    """Dialogue vs music: per 0.5 s window inside speech, voice level minus music level (dB).
    Speech on Shorts generally wants the voice about 8 to 10 dB over the bed."""
    v, sr = sf.read(stems["vocals"], dtype="float32", always_2d=True)
    m, _ = sf.read(stems["music"], dtype="float32", always_2d=True)
    v, m = v.mean(axis=1), m.mean(axis=1)
    vc, mc = rms_curve(v, sr, win), rms_curve(m, sr, win)
    regs = speech_regions(transcript)
    rows = []
    for a, b in regs:
        for i in range(int(a / win), min(len(vc), int(np.ceil(b / win)))):
            if vc[i] > -45:
                rows.append((i * win, float(vc[i]), float(mc[i])))
    if not rows:
        return {"speech_windows": 0, "music_present": bool(np.median(mc) > -45) if len(mc) else False}
    diffs = np.array([r[1] - r[2] for r in rows])
    music_present = float(np.percentile(mc, 75)) > -45
    bad = [r for r in rows if r[1] - r[2] < 4.0 and r[2] > -40]
    regions = []
    for t, vv, mm in bad:
        if regions and t - regions[-1]["end"] <= win * 2:
            regions[-1]["end"] = round(t + win, 2)
            regions[-1]["min_margin_db"] = round(min(regions[-1]["min_margin_db"], vv - mm), 1)
        else:
            regions.append({"start": round(t, 2), "end": round(t + win, 2), "min_margin_db": round(vv - mm, 1)})
    return {"speech_windows": len(rows), "music_present": music_present,
            "median_voice_over_music_db": round(float(np.median(diffs)), 1),
            "p10_voice_over_music_db": round(float(np.percentile(diffs, 10)), 1),
            "pct_windows_under_4db": round(100 * len(bad) / len(rows), 1),
            "music_level_p75_db": round(float(np.percentile(mc, 75)), 1),
            "masked_regions": [r for r in regions if r["end"] - r["start"] >= 1.0]}
