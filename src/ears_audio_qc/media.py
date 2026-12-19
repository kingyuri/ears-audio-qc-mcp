"""ffmpeg / ffprobe helpers: probing, audio extraction, model-ready copies and analysis windows."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import soundfile as sf

from . import config


def run(cmd, **kw) -> subprocess.CompletedProcess:
    """Run a command, capturing output (never writes to our stdout, which the MCP stdio transport owns)."""
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", stdin=subprocess.DEVNULL, **kw)


def ffprobe(path) -> dict:
    r = run([config.ffprobe_bin(), "-v", "error", "-show_entries",
             "format=duration:stream=index,codec_type,codec_name,sample_rate,channels,r_frame_rate",
             "-of", "json", path])
    if r.returncode != 0:
        raise ValueError(f"ffprobe could not read {path}: {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout or "{}")


def has_video(info: dict) -> bool:
    return any(s.get("codec_type") == "video" for s in info.get("streams", []))


def extract_audio(media, workdir):
    """1) keep the original audio stream bit-exact, 2) 48 kHz float WAV for measuring,
    3) 16 kHz mono WAV, the model-ready copy for Whisper and the AI review, 4) 44.1 kHz stereo for Demucs.
    Returns (files, info); files is None when there is no audio stream."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    info = ffprobe(media)
    a = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not a:
        return None, info
    ff = config.ffmpeg_bin()
    codec = a[0].get("codec_name", "unknown")
    ext = {"aac": "m4a", "mp3": "mp3", "opus": "ogg", "vorbis": "ogg", "flac": "flac",
           "pcm_s16le": "wav", "pcm_s24le": "wav", "pcm_f32le": "wav"}.get(codec, "mka")
    orig = workdir / f"original_audio.{ext}"
    run([ff, "-v", "error", "-y", "-i", media, "-map", "0:a:0", "-vn", "-c:a", "copy", orig])
    full = workdir / "audio_48k.wav"
    r = run([ff, "-v", "error", "-y", "-i", media, "-map", "0:a:0", "-ac", "2", "-ar", "48000",
             "-c:a", "pcm_f32le", full])
    if r.returncode != 0 or not full.exists():
        raise RuntimeError(f"ffmpeg could not decode the audio: {r.stderr.strip()[-300:]}")
    m16 = workdir / "audio_16k_mono.wav"
    run([ff, "-v", "error", "-y", "-i", media, "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", m16])
    d44 = workdir / "audio_44k.wav"
    run([ff, "-v", "error", "-y", "-i", media, "-map", "0:a:0", "-ac", "2", "-ar", "44100", d44])
    return {"original": str(orig), "codec": codec, "wav48": str(full), "wav16": str(m16), "wav44": str(d44)}, info


def split_segments(wav16, outdir, seg_s: float = 22.0, overlap_s: float = 5.0):
    """Overlapping windows (22 s long, 5 s overlap -> hop 17 s); the last one is end-aligned."""
    x, sr = sf.read(wav16, dtype="int16")
    dur = len(x) / sr
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    starts, t, hop = [], 0.0, seg_s - overlap_s
    while True:
        starts.append(t)
        if t + seg_s >= dur:
            break
        t += hop
    if len(starts) > 1 and starts[-1] + seg_s > dur:
        starts[-1] = max(0.0, dur - seg_s)
    segs = []
    for i, s in enumerate(starts):
        e = min(dur, s + seg_s)
        p = outdir / f"seg_{i:02d}.wav"
        sf.write(p, x[int(s * sr):int(e * sr)], sr, subtype="PCM_16")
        segs.append({"i": i, "start": round(s, 2), "end": round(e, 2), "path": str(p)})
    return segs, dur
