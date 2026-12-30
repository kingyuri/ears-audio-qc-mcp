"""Voice prints: is this the same voice? Compares spoken lines, or whole recordings, with voices you know.

Uses WeSpeaker's ResNet34 (CC-BY-4.0, 27 MB) through onnxruntime, so it needs neither torch nor a GPU. A voice print
says how alike two recordings sound. It does not say who the person is, and it cannot judge whether a voice is good.
"""
from __future__ import annotations

import functools
import re
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config, media

REPO, FILE = "Wespeaker/wespeaker-voxceleb-resnet34-LM", "voxceleb_resnet34_LM.onnx"
SAME, UNSURE = 0.60, 0.50  # recordings of 5 s or more: same voice / cannot tell / different below that
LINE_OK = 0.35             # single short lines score lower: under this the name is only a guess
STRANGER = 0.25           # a line this far from every known voice belongs to someone else
MIN_S = 0.8               # shorter lines give an unreliable print


@functools.lru_cache(maxsize=1)
def _session():
    try:
        import onnxruntime as ort
    except ImportError:
        raise RuntimeError('Voice prints need onnxruntime: pip install "ears-audio-qc-mcp[listen]"') from None
    path = config.env("EARS_SPEAKER_MODEL")
    if not path:
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(REPO, FILE, local_files_only=True)
        except Exception:
            path = hf_hub_download(REPO, FILE)
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


@functools.lru_cache(maxsize=1)
def _mel() -> np.ndarray:
    """80 Kaldi-style mel filters from 20 Hz to 8 kHz over a 512-point FFT at 16 kHz."""
    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)
    edges = np.linspace(mel(20.0), mel(8000.0), 82)
    m = mel(np.arange(257) * 16000 / 512)
    up = (m[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - m[None]) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down))


def fbank(x: np.ndarray) -> np.ndarray:
    """Log-mel features the way Kaldi makes them (25 ms Hamming window, 10 ms hop), mean removed."""
    x = np.asarray(x, np.float64) * 32768
    n = 1 + max(0, (len(x) - 400) // 160)
    f = np.stack([np.pad(x[i * 160:i * 160 + 400], (0, max(0, 400 - len(x[i * 160:i * 160 + 400])))) for i in range(n)])
    f = f - f.mean(1, keepdims=True)
    f = np.concatenate([f[:, :1] * 0.03, f[:, 1:] - 0.97 * f[:, :-1]], 1) * np.hamming(400)
    e = np.log(np.maximum((np.abs(np.fft.rfft(f, 512)) ** 2) @ _mel().T, 1.2e-7))
    return (e - e.mean(0)).astype(np.float32)


def voiceprint(x: np.ndarray) -> np.ndarray:
    """Unit-length voice print of a 16 kHz mono recording."""
    if len(x) < 16000:  # repeat very short lines so the network has a full second to look at
        x = np.tile(x, int(np.ceil(16000 / max(1, len(x)))))
    s = _session()
    v = s.run(None, {s.get_inputs()[0].name: fbank(x)[None]})[0][0]
    return v / (np.linalg.norm(v) + 1e-9)


def verdict(score: float) -> str:
    return "same" if score >= SAME else "unsure" if score >= UNSURE else "different"


def load16(path) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="ears_voice_") as t:
        w = Path(t) / "v.wav"
        r = media.run([config.ffmpeg_bin(), "-v", "error", "-y", "-i", config.safe_path(path), "-map", "0:a:0",
                       "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", w])
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg could not decode {path}: {r.stderr.strip()[-200:]}")
        return sf.read(w, dtype="float32")[0]


def enroll(known: dict[str, str]) -> dict[str, np.ndarray]:
    """{name: recording} -> {name: voice print}. Use 5 seconds or more of one person talking alone."""
    return {clean_name(n): voiceprint(load16(f)) for n, f in known.items()}


def label_lines(lines: list[dict], x: np.ndarray, known: dict[str, np.ndarray]) -> list[dict]:
    """Name the closest known voice for every line (in place), and return one row per voice with its odd lines."""
    names, ref = list(known), np.stack(list(known.values()))
    for l in lines:
        s = ref @ voiceprint(x[int(l["start"] * 16000):int(l["end"] * 16000)])
        k = int(s.argmax())
        second = float(np.sort(s)[-2]) if len(s) > 1 else -1.0
        l["speaker"] = names[k] if s[k] >= STRANGER else "someone else"
        l["match"] = round(float(s[k]), 2)
        l["match_lead"] = round(float(s[k] - second), 2) if len(s) > 1 else None
        short = l["end"] - l["start"] < MIN_S
        l["speaker_sure"] = "guess" if short or s[k] < LINE_OK or s[k] - second < 0.1 else "likely"
    rows = []
    for name in dict.fromkeys(l["speaker"] for l in lines):
        mine = [l for l in lines if l["speaker"] == name]
        usual = float(np.median([l["match"] for l in mine]))
        rows.append({"speaker": name, "lines": len(mine), "usual_match": round(usual, 2),
                     "check_by_ear": [{"start": l["start"], "text": l.get("text", ""), "match": l["match"]} for l in mine
                                      if l["match"] < usual - 0.2 and l["end"] - l["start"] >= MIN_S]})
    return rows


def steadiness(x: np.ndarray, piece_s: float = 5.0) -> dict:
    """Does one voice stay itself through a recording? Compares 5-second pieces with each other."""
    n = int(piece_s * 16000)
    pieces = [x[i:i + n] for i in range(0, len(x) - n + 1, n)]
    pieces = [p for p in pieces if np.sqrt((p ** 2).mean()) > 0.003][:120]
    if len(pieces) < 2:
        return {"score": None, "verdict": "too short to tell (needs 10 seconds or more of talking)"}
    e = np.stack([voiceprint(p) for p in pieces])
    v = float(np.median((e @ e.T)[np.triu_indices(len(e), 1)]))
    return {"score": round(v, 2), "verdict": "steady" if v >= 0.70 else "drifts a little" if v >= 0.55 else "drifts"}


def compare(files: list[str]) -> dict:
    """Recordings of one voice each: does each stay steady, and are they all the same voice?"""
    if not files:
        raise ValueError("Give at least one recording.")
    x = [load16(f) for f in files]
    v = np.stack([voiceprint(a[:60 * 16000]) for a in x])
    s = v @ v.T
    pairs = [{"a": files[i], "b": files[j], "score": round(float(s[i, j]), 2), "verdict": verdict(float(s[i, j]))}
             for i in range(len(files)) for j in range(i + 1, len(files))]
    return {"steadiness": [{"file": f, **steadiness(a)} for f, a in zip(files, x)], "pairs": pairs,
            "all_same": all(p["verdict"] == "same" for p in pairs) if pairs else None}


def clean_name(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()[:60] or "voice"
