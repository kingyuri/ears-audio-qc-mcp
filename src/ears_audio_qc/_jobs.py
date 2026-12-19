"""Heavy jobs (Whisper, Demucs) run in a separate process so their memory is freed after every run.

This file is deliberately standalone (no imports from the ears_audio_qc package): it can run under any Python
that has faster-whisper and/or demucs installed, set with EARS_WORKER_PYTHON.

    python _jobs.py whisper <wav16k_mono> <out.json> [--lang xx] [--model medium] [--device cpu] [--compute int8]
    python _jobs.py demucs  <wav> <outdir>
    python _jobs.py probe
"""
import json
import os
import sys
import time


def whisper(wav, out, lang=None, model="medium", device="cpu", compute="int8"):
    import wave

    import numpy as np
    from faster_whisper import WhisperModel

    t0 = time.time()
    m = WhisperModel(model, device=device, compute_type=compute, cpu_threads=os.cpu_count() or 4)
    t_load = time.time() - t0
    # Decode the 16 kHz mono PCM WAV here and hand Whisper the samples (avoids PyAV version mismatches).
    with wave.open(wav, "rb") as w:
        if not (w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2):
            raise SystemExit("whisper job needs a 16 kHz mono 16-bit WAV")
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    segs, info = m.transcribe(audio, language=lang, word_timestamps=True, vad_filter=False,
                              beam_size=5, condition_on_previous_text=False)
    res = {"language": info.language, "language_probability": round(info.language_probability, 3),
           "duration": info.duration, "model": model, "segments": []}
    for s in segs:
        res["segments"].append({
            "start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(),
            "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3),
            "words": [{"w": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3),
                       "p": round(w.probability, 3)} for w in (s.words or [])]})
    res["load_s"] = round(t_load, 1)
    res["total_s"] = round(time.time() - t0, 1)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def demucs(wav, outdir):
    import random

    random.seed(0)
    from demucs.separate import main

    main(["--two-stems=vocals", "-n", "htdemucs", "-o", outdir, wav])


def probe():
    out = {"python": sys.version.split()[0]}
    for mod in ("faster_whisper", "demucs", "torch"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "installed")
        except Exception:
            out[mod] = None
    print(json.dumps(out))


def _opt(a, flag, default=None):
    return a[a.index(flag) + 1] if flag in a else default


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "whisper":
        whisper(a[1], a[2], _opt(a, "--lang"), _opt(a, "--model", "medium"), _opt(a, "--device", "cpu"),
                _opt(a, "--compute", "int8"))
    elif a[0] == "demucs":
        demucs(a[1], a[2])
    elif a[0] == "probe":
        probe()
    else:
        raise SystemExit(f"unknown job {a[0]}")
