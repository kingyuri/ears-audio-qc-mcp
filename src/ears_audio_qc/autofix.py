"""EARS auto-fix. Works on COPIES only: every run writes a new numbered folder (fixes/v1, v2, ...) inside the
report folder and never overwrites the input media or an earlier version. Narration is never regenerated:
fixes only re-mix, re-time, trim silence or fade.

Fixes: fix_silence, duck_music, retime_audio, smooth_ending, normalize_loudness, shift_captions, retime_cues.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config, media, speech
from .media import run

FIX_NAMES = ("fix_silence", "duck_music", "retime_audio", "smooth_ending", "normalize_loudness",
             "shift_captions", "retime_cues")


def _ramp_gain(n, sr, regions, gain_db, ramp_s=0.15):
    """Per-sample gain curve: gain_db inside regions, 0 dB outside, linear ramps (in dB) at edges."""
    g = np.zeros(n, dtype=np.float32)
    r = int(ramp_s * sr)
    for a, b in regions:
        i0, i1 = int(a * sr), int(b * sr)
        lo, hi = max(0, i0 - r), min(n, i1 + r)
        idx = np.arange(lo, hi)
        w = np.ones(len(idx), dtype=np.float32)
        w[idx < i0] = (idx[idx < i0] - (i0 - r)) / max(1, r)
        w[idx > i1] = ((i1 + r) - idx[idx > i1]) / max(1, r)
        g[lo:hi] = np.minimum(g[lo:hi], gain_db * np.clip(w, 0, 1))
    return (10 ** (g / 20)).astype(np.float32)


def _ffmpeg(cmd, what):
    """Run ffmpeg and say so when it fails, instead of carrying on with a file that was never written."""
    r = run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg {what} failed: " + r.stderr.strip()[-300:])
    return r


def duck_music(vocals_wav, music_wav, speech_regions, out_wav, duck_db=8.0):
    """Re-mix Demucs stems with the music lowered by duck_db under speech (150 ms ramps)."""
    v, sr = sf.read(vocals_wav, dtype="float32", always_2d=True)
    m, sr2 = sf.read(music_wav, dtype="float32", always_2d=True)
    if sr != sr2:
        raise ValueError("Stem sample rates differ.")
    n = min(len(v), len(m))
    g = _ramp_gain(n, sr, speech_regions, -abs(duck_db))
    mix = v[:n] + m[:n] * g[:, None]
    peak = float(np.max(np.abs(mix))) if n else 0.0
    if peak > 0.98:
        mix *= 0.98 / peak
    sf.write(out_wav, mix, sr, subtype="FLOAT")
    return {"fn": "duck_music", "duck_db": duck_db, "regions": len(speech_regions), "out": str(out_wav)}


def smooth_ending(in_wav, out_wav, fade_s=0.35):
    x, sr = sf.read(in_wav, dtype="float32", always_2d=True)
    k = min(len(x), int(fade_s * sr))
    x[-k:] *= np.linspace(1, 0, k, dtype=np.float32)[:, None] ** 2
    sf.write(out_wav, x, sr, subtype="FLOAT")
    return {"fn": "smooth_ending", "fade_s": fade_s, "out": str(out_wav)}


def normalize_loudness(in_wav, out_wav, target_lufs=-14.0, tp=-1.5):
    """Two-pass ffmpeg loudnorm (linear when possible)."""
    ff = config.ffmpeg_bin()
    r = _ffmpeg([ff, "-hide_banner", "-nostats", "-i", in_wav, "-af",
                 f"loudnorm=I={target_lufs}:TP={tp}:LRA=11:print_format=json", "-f", "null", "-"], "loudness reading")
    js = json.loads(r.stderr[r.stderr.rfind("{"):r.stderr.rfind("}") + 1])
    af = (f"loudnorm=I={target_lufs}:TP={tp}:LRA=11:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
          f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
    _ffmpeg([ff, "-v", "error", "-y", "-i", in_wav, "-af", af, "-ar", "48000", "-c:a", "pcm_f32le", out_wav],
            "loudness fix")
    return {"fn": "normalize_loudness", "target_lufs": target_lufs, "input_lufs": float(js["input_i"]),
            "out": str(out_wav)}


def _srt_ts(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    mi, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{mi:02d}:{s:02d},{ms:03d}"


def shift_captions(in_caps, out_caps, offset_s):
    """Shift every caption start/end by offset_s (SRT, VTT or JSON in; SRT or JSON out). Positive = later."""
    p = Path(in_caps)
    caps = speech.parse_captions(in_caps)
    for c in caps:
        c["start"] = max(0.0, c["start"] + offset_s)
        c["end"] = max(c["start"] + 0.05, c["end"] + offset_s)
    if p.suffix.lower() == ".json":
        Path(out_caps).write_text(json.dumps(caps, indent=1, ensure_ascii=False), encoding="utf-8")
    else:
        lines = []
        for i, c in enumerate(caps, 1):
            lines += [str(i), f"{_srt_ts(c['start'])} --> {_srt_ts(c['end'])}", c["text"], ""]
        Path(out_caps).write_text("\n".join(lines), encoding="utf-8")
    return {"fn": "shift_captions", "offset_s": round(offset_s, 3), "captions": len(caps), "out": str(out_caps)}


def retime_audio(in_wav, out_wav, offset_s):
    """Move the whole audio track by offset_s against the picture (positive = later), keeping its length."""
    x, sr = sf.read(in_wav, dtype="float32", always_2d=True)
    k = min(len(x), int(round(abs(offset_s) * sr)))
    y = np.zeros_like(x)
    if offset_s >= 0:
        y[k:] = x[:len(x) - k]
    else:
        y[:len(x) - k] = x[k:]
    sf.write(out_wav, y, sr, subtype="FLOAT")
    return {"fn": "retime_audio", "offset_s": round(offset_s, 3), "out": str(out_wav)}


def fix_silence(src, out, start, end, keep_s=0.25, video=True):
    """Remove an accidental silence from picture AND sound together (keeps keep_s of it), so sync holds."""
    a, b = start + keep_s / 2, end - keep_s / 2
    if b <= a:
        shutil.copy2(src, out)
        return {"fn": "fix_silence", "skipped": True, "out": str(out)}
    sel = f"not(between(t,{a:.3f},{b:.3f}))"
    ff = config.ffmpeg_bin()
    if video:
        _ffmpeg([ff, "-v", "error", "-y", "-i", src, "-vf", f"select='{sel}',setpts=N/FRAME_RATE/TB",
                 "-af", f"aselect='{sel}',asetpts=N/SR/TB",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", "-b:a", "256k", out],
                "silence cut")
    else:
        _ffmpeg([ff, "-v", "error", "-y", "-i", src, "-af", f"aselect='{sel}',asetpts=N/SR/TB",
                 "-ac", "2", "-ar", "48000", "-c:a", "pcm_f32le", out], "silence cut")
    return {"fn": "fix_silence", "removed_s": round(b - a, 3), "at": round(a, 3), "out": str(out)}


def retime_cues(cue_sync_result, cues_in, cues_out):
    """Write a corrected cue sheet: every outlier cue moved by its measured offset (relative to the median), so
    the next build places each SFX on its picture hit. The render itself is untouched."""
    src = json.loads(Path(cues_in).read_text(encoding="utf-8"))
    cues = src["cues"] if isinstance(src, dict) else src
    meas = {(r["cue_t"], r["name"]): r for r in cue_sync_result["rows"]}
    med = cue_sync_result.get("median_offset_s", 0.0)
    changed = 0
    for c in cues:
        r = meas.get((float(c["t"]), str(c.get("name", ""))))
        if r and r["offset_s"] is not None and abs(r["offset_s"] - med) > 0.08:
            c["t_measured_offset_s"] = round(r["offset_s"] - med, 3)
            c["t"] = round(float(c["t"]) - (r["offset_s"] - med), 3)
            changed += 1
    Path(cues_out).write_text(json.dumps({"cues": cues, "note": "EARS retime_cues"}, indent=1), encoding="utf-8")
    return {"fn": "retime_cues", "cues_changed": changed, "out": str(cues_out)}


def mux(video, wav, out_video):
    r = run([config.ffmpeg_bin(), "-v", "error", "-y", "-i", video, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", out_video])
    if r.returncode != 0:
        raise RuntimeError("ffmpeg mux failed: " + r.stderr.strip()[-300:])
    return str(out_video)


def next_version(fix_root: Path) -> Path:
    fix_root.mkdir(parents=True, exist_ok=True)
    n = 1
    while (fix_root / f"v{n}").exists():
        n += 1
    d = fix_root / f"v{n}"
    d.mkdir()
    return d


def available_fixes(rep: dict) -> list[dict]:
    return [{"fn": f["auto_fix"]["fn"], "category": f["category"], "detail": f["detail"]}
            for f in rep.get("findings", []) if f.get("auto_fix")]


def apply(report_path, only=None) -> dict:
    rp = config.safe_path(report_path, kind="any")
    if rp.is_dir():
        rp = rp / "audio_qc.json"
    rep = json.loads(rp.read_text(encoding="utf-8"))
    if only:
        bad = set(only) - set(FIX_NAMES)
        if bad:
            raise ValueError(f"Unknown fix names {sorted(bad)}. Known: {', '.join(FIX_NAMES)}")
    src = str(config.safe_path(rep["media"]))
    is_video = media.has_video(media.ffprobe(src))
    ears_dir = rp.parent
    target = (rep.get("profile_settings") or {}).get("lufs_target", -14.0)

    fixes = {}
    for f in rep["findings"]:
        fx = f.get("auto_fix")
        if fx and (not only or fx["fn"] in only):
            fixes.setdefault(fx["fn"], []).append(fx)
    if not fixes:
        return {"version": None, "steps": [], "note": "Nothing to fix: the report has no matching auto-fix items."}

    vdir = next_version(ears_dir / "fixes")
    log = {"source_media": src, "report": str(rp), "version": vdir.name,
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": [], "not_applied": []}
    cur_media, wav, step = src, rep["files"]["wav48"], 0

    def nxt(ext):
        nonlocal step
        step += 1
        return str(vdir / f"step{step}{ext}")

    # 1 silence removal edits picture + sound together, so it runs first, latest gap first (keeps times valid)
    if "fix_silence" in fixes:
        for fx in sorted(fixes["fix_silence"], key=lambda z: -z["start"]):
            o = nxt(".mp4" if is_video else ".wav")
            log["steps"].append(fix_silence(cur_media, o, fx["start"], fx["end"], fx.get("keep_s", 0.25), is_video))
            cur_media = o
        w = nxt(".wav")
        _ffmpeg([config.ffmpeg_bin(), "-v", "error", "-y", "-i", cur_media, "-vn", "-ac", "2", "-ar", "48000",
                 "-c:a", "pcm_f32le", w], "audio copy")
        wav = w
    # 2 ducking re-mixes from the Demucs stems (only valid when the timeline was not cut)
    if "duck_music" in fixes:
        st = (rep.get("files") or {}).get("stems")
        tr_path = ears_dir / "transcript.json"
        if "fix_silence" in fixes:
            log["not_applied"].append({"fn": "duck_music", "why": "the timeline was cut by fix_silence; re-run "
                                       "the analysis on the fixed copy, then duck"})
        elif not st or not Path(st["vocals"]).exists() or not tr_path.exists():
            log["not_applied"].append({"fn": "duck_music", "why": "stems or transcript missing from the report folder"})
        else:
            tr = json.loads(tr_path.read_text(encoding="utf-8"))
            o = nxt(".wav")
            log["steps"].append(duck_music(st["vocals"], st["music"], speech.speech_regions(tr), o,
                                           fixes["duck_music"][0].get("duck_db", 8)))
            wav = o
            # ducking lowers overall loudness (tested: -15.8 to -19.1 LUFS), so always re-normalize afterwards
            fixes.setdefault("normalize_loudness", [{"fn": "normalize_loudness", "target_lufs": target}])
    if "retime_audio" in fixes:
        o = nxt(".wav")
        log["steps"].append(retime_audio(wav, o, fixes["retime_audio"][0]["offset_s"]))
        wav = o
    if "smooth_ending" in fixes:
        o = nxt(".wav")
        log["steps"].append(smooth_ending(wav, o, fixes["smooth_ending"][0].get("fade_s", 0.35)))
        wav = o
    if "normalize_loudness" in fixes:
        o = nxt(".wav")
        log["steps"].append(normalize_loudness(wav, o, fixes["normalize_loudness"][0].get("target_lufs", target)))
        wav = o
    if "shift_captions" in fixes:
        if rep.get("captions"):
            cp = Path(rep["captions"])
            o = vdir / (cp.stem + "_fixed" + (".json" if cp.suffix.lower() == ".json" else ".srt"))
            log["steps"].append(shift_captions(cp, o, fixes["shift_captions"][0]["offset_s"]))
        else:
            log["not_applied"].append({"fn": "shift_captions", "why": "no captions file in the report"})
    if "retime_cues" in fixes:
        if rep.get("cues") and rep.get("cue_sync"):
            log["steps"].append(retime_cues(rep["cue_sync"], rep["cues"], vdir / "cues_retimed.json"))
        else:
            log["not_applied"].append({"fn": "retime_cues", "why": "no cue sheet in the report"})

    audio_steps = [s for s in log["steps"] if s["fn"] not in ("shift_captions", "retime_cues")]
    if audio_steps:
        stem = Path(src).stem + f"_earsfix_{vdir.name}"
        if is_video:
            log["output_media"] = mux(cur_media, wav, vdir / f"{stem}.mp4")
        else:
            out = vdir / f"{stem}.wav"
            shutil.copy2(wav, out)
            log["output_media"] = str(out)
    log["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    log["next_step"] = "Check the fixed copy again (analyze it) and listen before it replaces the original."
    (vdir / "fix_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    log["fix_log"] = str(vdir / "fix_log.json")
    return log
