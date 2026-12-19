"""Optional, experimental AI listening review (AI_INFERRED findings) through any local OpenAI-compatible chat
endpoint that accepts ``input_audio`` content, for example llama.cpp's ``llama-server`` with an audio-capable
model and its ``--mmproj`` projector (validated with Gemma 4 E4B Q4_0).

Two ways to use it:
- EARS_AI_URL: an already-running server (e.g. http://127.0.0.1:8080). EARS only sends requests.
- EARS_LLAMA_SERVER + EARS_AI_MODEL + EARS_AI_MMPROJ: EARS starts llama-server for the batch and stops it
  afterwards, freeing the GPU memory.

Honest note: in the original 50-sample validation this review produced zero usable findings (it rated robotic
voices "natural" and invented sounds for tones and silence). It is off by default and can never raise HOLD.
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from . import config


def configured() -> dict:
    url = config.env("EARS_AI_URL")
    server = config.env("EARS_LLAMA_SERVER")
    model, mmproj = config.env("EARS_AI_MODEL"), config.env("EARS_AI_MMPROJ")
    if url:
        return {"mode": "url", "url": url.rstrip("/")}
    if server and model and mmproj:
        return {"mode": "spawn", "server": server, "model": model, "mmproj": mmproj,
                "port": int(config.env("EARS_AI_PORT", "8737"))}
    return {"mode": None}


def prompt_for(profile: dict, start: float, end: float) -> str:
    if not profile["expects_narration"]:
        ask = ('{"speech_present": true/false, "music_present": true/false, "sfx_present": true/false, '
               '"impacts_feel_synced": true/false/null, "sfx_too_sparse": true/false, "sfx_excessive": true/false, '
               '"distortion_or_crackle": true/false, "notes": "one short sentence", "confidence": 0.0-1.0}')
    else:
        ask = ('{"speech_present": true/false, "language": "english|tagalog|taglish|other|none", '
               '"voice_quality": "natural|robotic|distorted|muffled|none", "voice_quality_confidence": 0.0-1.0, '
               '"clipping_or_crackle": true/false, "music_too_loud_over_voice": true/false, '
               '"mispronounced_words": ["word", ...], "delivery": "one short sentence on pacing and timing", '
               '"words_heard": "the first 8 words you hear", "confidence": 0.0-1.0}')
    return (f"You are the audio QC reviewer for a short-form video. This clip is {start:.1f}s to {end:.1f}s of "
            f"it. Listen carefully and judge only what you actually hear. Focus: {profile['ai_focus']}. "
            f"If unsure, set false and lower the confidence. Reply with ONLY this JSON:\n{ask}")


# ---------------------------------------------------------------- GPU helpers (optional, NVIDIA only)
def gpu_mem():
    """(used_mb, free_mb) of GPU 0 from nvidia-smi, or None when unavailable."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout.strip().splitlines()[0]
        u, f = [int(x) for x in out.split(",")]
        return u, f
    except Exception:
        return None


def wait_for_vram(log, need_mb=None, step_s=60, max_wait_s=None) -> bool:
    need_mb = need_mb or int(config.env("EARS_AI_MIN_FREE_VRAM_MB", "8192"))
    max_wait_s = int(config.env("EARS_AI_VRAM_WAIT_S", "0")) if max_wait_s is None else max_wait_s
    waited = 0
    while True:
        g = gpu_mem()
        if g is None:
            log("GPU check: nvidia-smi not available, starting the AI server anyway")
            return True
        if g[1] >= need_mb:
            log(f"GPU check: {g[1]} MB free (need {need_mb}) -> OK")
            return True
        if waited >= max_wait_s:
            log(f"GPU check: only {g[1]} MB free (need {need_mb}) -> skipping the AI review")
            return False
        time.sleep(step_s)
        waited += step_s


class VramSampler(threading.Thread):
    """Samples GPU memory every 0.5 s to record the peak while a model runs."""

    def __init__(self):
        super().__init__(daemon=True)
        g = gpu_mem()
        self.base = g[0] if g else None
        self.peak = self.base
        self.stop_flag = False

    def run(self):
        while not self.stop_flag and self.base is not None:
            g = gpu_mem()
            if g:
                self.peak = max(self.peak, g[0])
            time.sleep(0.5)

    def stop(self):
        self.stop_flag = True
        self.join(2)
        if self.base is None:
            return None
        return {"baseline_mb": self.base, "peak_mb": self.peak, "model_mb": self.peak - self.base}


class AIServer:
    """Context manager: connects to EARS_AI_URL, or starts and later stops llama-server."""

    def __init__(self, log=print, logdir=None, ctx=8192):
        self.cfg = configured()
        self.log, self.ctx, self.logdir = log, ctx, logdir
        self.proc = None
        self.load_s = None
        self.sampler = None
        self.vram = None
        self.url = self.cfg.get("url")

    def __enter__(self):
        if self.cfg["mode"] is None:
            raise RuntimeError("AI review is not configured: set EARS_AI_URL, or EARS_LLAMA_SERVER + "
                               "EARS_AI_MODEL + EARS_AI_MMPROJ (see docs/CONFIGURATION.md).")
        if self.cfg["mode"] == "spawn":
            self._start()
        return self

    def __exit__(self, *a):
        self._stop()

    def _start(self):
        c = self.cfg
        for k in ("server", "model", "mmproj"):
            if not Path(c[k]).exists():
                raise FileNotFoundError(f"AI review: {k} not found at {c[k]}")
        self.url = f"http://127.0.0.1:{c['port']}"
        self.sampler = VramSampler()
        self.sampler.start()
        t0 = time.time()
        logf = None
        if self.logdir:
            logf = open(Path(self.logdir) / "ai_server.log", "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            [c["server"], "-m", c["model"], "--mmproj", c["mmproj"], "-ngl", "99", "-c", str(self.ctx),
             "--port", str(c["port"]), "--host", "127.0.0.1", "--no-webui", "-np", "1", "--temp", "0.1",
             "--reasoning", "off"],
            stdout=logf or subprocess.DEVNULL, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            cwd=str(Path(c["server"]).parent))
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (code {self.proc.returncode}); see ai_server.log")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as r:
                    if json.load(r).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            self._stop()
            raise RuntimeError("llama-server did not become ready in 5 min")
        self.load_s = round(time.time() - t0, 1)
        self.log(f"AI server loaded in {self.load_s}s")

    def _stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        if self.sampler:
            self.vram = self.sampler.stop()
            self.sampler = None

    def ask(self, wav_path, prompt, max_tokens=500):
        """Send one WAV + text prompt; returns (text, seconds)."""
        b64 = base64.b64encode(Path(wav_path).read_bytes()).decode()
        msgs = [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
            {"type": "text", "text": prompt}]}]
        body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.1}
        if config.env("EARS_AI_MODEL_NAME"):
            body["model"] = config.env("EARS_AI_MODEL_NAME")
        req = urllib.request.Request(f"{self.url}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.load(r)
        msg = out["choices"][0]["message"]
        text = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()
        return text, round(time.time() - t0, 2)


def parse_json(text):
    """Pull the first JSON object out of a model reply (tolerates ```json fences and chatter)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    s = m.group(0)
    for cand in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def review(segments, profile, log, logdir=None) -> dict:
    cfg = configured()
    if cfg["mode"] is None:
        return {"ran": False, "error": "not configured"}
    if cfg["mode"] == "spawn" and not wait_for_vram(log):
        return {"ran": False, "error": "not enough free GPU memory"}
    try:
        with AIServer(log=log, logdir=logdir) as s:
            rows = []
            for seg in segments:
                txt, secs = s.ask(seg["path"], prompt_for(profile, seg["start"], seg["end"]))
                rows.append({**{k: seg[k] for k in ("i", "start", "end")}, "seconds": secs, "raw": txt,
                             "parsed": parse_json(txt)})
        return {"ran": True, "mode": cfg["mode"], "load_s": s.load_s, "segments": rows, "vram": s.vram}
    except Exception as e:
        return {"ran": False, "error": str(e)}
