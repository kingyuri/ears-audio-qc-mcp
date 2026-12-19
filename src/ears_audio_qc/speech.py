"""Whisper transcription (in a worker process), script comparison and caption sync. All MEASURED."""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from . import config
from .media import run

JOBS = Path(__file__).resolve().parent / "_jobs.py"


def worker(*args, timeout=7200):
    return run([config.worker_python(), "-I", JOBS, *args], timeout=timeout)


def probe_worker() -> dict:
    r = worker("probe", timeout=120)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": (r.stderr or r.stdout).strip()[-300:]}


def whisper(wav16, out_json, lang=None, model=None) -> dict:
    cmd = ["whisper", wav16, out_json, "--model", model or config.whisper_model(),
           "--device", config.whisper_device(), "--compute", config.whisper_compute_type()]
    if lang:
        cmd += ["--lang", lang]
    r = worker(*cmd, timeout=3600)
    if r.returncode != 0:
        tail = r.stderr.strip()[-800:]
        if "No module named 'faster_whisper'" in tail:
            raise RuntimeError("faster-whisper is not installed. Run: pip install \"ears-audio-qc-mcp[whisper]\" "
                               "(or set EARS_WORKER_PYTHON to a Python that has it).")
        raise RuntimeError("Whisper failed: " + tail)
    return json.loads(Path(out_json).read_text(encoding="utf-8"))


def empty_transcript() -> dict:
    return {"language": None, "language_probability": None, "segments": [], "skipped": True}


def speech_regions(transcript, pad: float = 0.15, join_gap: float = 0.6):
    words = [w for s in transcript["segments"] for w in s["words"]]
    reg = []
    for w in words:
        a, b = w["start"] - pad, w["end"] + pad
        if reg and a - reg[-1][1] < join_gap:
            reg[-1][1] = max(reg[-1][1], b)
        else:
            reg.append([max(0, a), b])
    return reg


# ---------------------------------------------------------------- word normalisation
def norm_word(w: str) -> str:
    w = w.lower().replace("\u2019", "'")
    stripped = "".join(c for c in unicodedata.normalize("NFKD", w) if not unicodedata.combining(c))
    # Latin text: fold accents (cafe == café). Other scripts keep their marks, which carry meaning.
    if all(ord(c) < 0x250 for c in stripped):
        w = stripped
    else:
        w = unicodedata.normalize("NFC", w)
    return re.sub(r"[^\w']", "", w).replace("_", "").strip("'")


NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
       "7": "seven", "8": "eight", "9": "nine", "10": "ten"}


def words_of(text: str) -> list[str]:
    out = []
    for t in re.split(r"[\s\u2014\u2013/-]+", text):
        n = norm_word(t)
        if n:
            out.append(NUM.get(n, n))
    return out


# ---------------------------------------------------------------- script comparison
def script_text(script_path) -> tuple[str, str]:
    """Spoken lines from a script: quoted lines ("...") if present (skipping on-screen/caption text), else the
    whole text minus Markdown headings. Plain .txt files of the exact narration work best."""
    txt = Path(script_path).read_text(encoding="utf-8")
    quoted = re.findall(r"[\"\u201c]([^\"\u201d]{3,})[\"\u201d]", txt)
    spoken = []
    for m in re.finditer(r"[\"\u201c]([^\"\u201d]{3,})[\"\u201d]", txt):
        before = txt[max(0, m.start() - 40):m.start()].lower()
        if any(k in before for k in ("caption", "screen", "flashes", "text:", "title")):
            continue
        spoken.append(m.group(1))
    if spoken:
        return " ".join(spoken), "quoted lines"
    if quoted:
        return " ".join(quoted), "quoted lines"
    lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    return " ".join(lines), "full text"


def compare_script(transcript, script_path) -> dict:
    ref_text, mode = script_text(script_path)
    ref = words_of(ref_text)
    hyp_items = []
    for s in transcript["segments"]:
        for w in s["words"]:
            for n in words_of(w["w"]):
                hyp_items.append((n, w))
    hyp = [h[0] for h in hyp_items]
    sm = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    issues, matched = [], 0

    def t_at(j, side="start"):
        if not hyp_items:
            return 0.0
        j = min(max(j, 0), len(hyp_items) - 1)
        return hyp_items[j][1][side]

    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            matched += i2 - i1
            continue
        if op == "delete":
            t0 = t_at(j1 - 1, "end") if j1 > 0 else 0.0
            t1 = t_at(j1, "start") if j1 < len(hyp_items) else t0 + 0.5
            issues.append({"type": "missing", "script_words": " ".join(ref[i1:i2]), "heard": "",
                           "start": round(t0, 2), "end": round(t1, 2)})
        elif op == "insert":
            issues.append({"type": "extra", "script_words": "", "heard": " ".join(hyp[j1:j2]),
                           "start": round(t_at(j1), 2), "end": round(t_at(j2 - 1, "end"), 2),
                           "min_p": round(min(hyp_items[j][1]["p"] for j in range(j1, j2)), 2)})
        else:
            issues.append({"type": "wrong", "script_words": " ".join(ref[i1:i2]), "heard": " ".join(hyp[j1:j2]),
                           "start": round(t_at(j1), 2), "end": round(t_at(j2 - 1, "end"), 2),
                           "min_p": round(min(hyp_items[j][1]["p"] for j in range(j1, j2)), 2)})
    wer = sum(max(i["script_words"].count(" ") + 1 if i["script_words"] else 0,
                  i["heard"].count(" ") + 1 if i["heard"] else 0) for i in issues) / max(1, len(ref))
    return {"script_mode": mode, "script_words": len(ref), "heard_words": len(hyp), "matched": matched,
            "word_error_rate": round(wer, 3), "issues": issues}


# ---------------------------------------------------------------- captions
def parse_captions(path) -> list[dict]:
    """SRT, VTT, or JSON (a list of {start, end, text} or {"captions": [...]})."""
    p = Path(path)
    txt = p.read_text(encoding="utf-8-sig")
    if p.suffix.lower() == ".json":
        d = json.loads(txt)
        items = d if isinstance(d, list) else d.get("captions", [])
        return [{"start": float(c["start"]), "end": float(c["end"]), "text": c["text"]} for c in items]

    def ts(s):
        parts = [float(x) for x in s.replace(",", ".").split(":")]
        while len(parts) < 3:
            parts.insert(0, 0.0)
        return parts[0] * 3600 + parts[1] * 60 + parts[2]

    caps = []
    txt = txt.replace("\r\n", "\n")
    for m in re.finditer(r"([\d:.,]+)\s*-->\s*([\d:.,]+)[^\n]*\n(.+?)(?:\n\s*\n|\Z)", txt, re.S):
        caps.append({"start": ts(m.group(1)), "end": ts(m.group(2)), "text": " ".join(m.group(3).split())})
    return caps


def caption_sync(transcript, captions_path, tol: float = 0.2) -> dict:
    """For each caption, find its first words in the Whisper word list (in order) and measure
    caption start minus spoken start. A constant offset = shift; scattered offsets = drift."""
    caps = parse_captions(captions_path)
    words = [(n, w) for s in transcript["segments"] for w in s["words"] for n in words_of(w["w"])]
    seq = [n for n, _ in words]
    rows, cursor = [], 0
    for c in caps:
        cw = words_of(c["text"])
        if not cw:
            continue
        best = None
        probe = cw[:3]
        for j in range(max(0, cursor - 5), min(len(seq), cursor + 60)):
            score = sum(1 for k, x in enumerate(probe) if j + k < len(seq) and seq[j + k] == x)
            if score >= max(1, len(probe) - 1) and (best is None or score > best[1]):
                best = (j, score)
                if score == len(probe):
                    break
        if best is None:
            rows.append({"caption": c["text"][:60], "cap_start": round(c["start"], 3), "spoken_start": None,
                         "offset_s": None})
            continue
        j = best[0]
        cursor = j + len(cw)
        sp = words[j][1]["start"]
        rows.append({"caption": c["text"][:60], "cap_start": round(c["start"], 3), "spoken_start": round(sp, 3),
                     "offset_s": round(c["start"] - sp, 3)})
    offs = [r["offset_s"] for r in rows if r["offset_s"] is not None]
    if not offs:
        return {"captions": len(caps), "matched": 0, "rows": rows, "tolerance_s": tol}
    med = float(np.median(offs))
    return {"captions": len(caps), "matched": len(offs), "median_offset_s": round(med, 3),
            "spread_s": round(float(np.percentile(offs, 90) - np.percentile(offs, 10)), 3),
            "out_of_tolerance": [r for r in rows if r["offset_s"] is not None and abs(r["offset_s"]) > tol],
            "tolerance_s": tol, "rows": rows}
