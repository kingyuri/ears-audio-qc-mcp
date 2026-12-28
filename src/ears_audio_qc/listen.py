"""Listening: what is heard, when, and who is talking.

Two ears and a trick:
  * the finder (PE-A-Frame) scores any phrase, "a knock on a wooden door", against every 40 ms of the sound;
  * the tagger (AST) names 527 everyday sounds on its own and confirms or doubts what the finder heard;
  * on request, Demucs takes the talking out first, which uncovers some of the sounds hidden under a voice.
Every score is read against the rest of the same video: a sound must stand out from what that video always sounds like.

It recognises sounds. It cannot judge whether a voice is good, spooky or right for a character. That stays with a
human ear.
"""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config, media, speech, stems, voices

FINDER = "facebook/pe-a-frame-small"
JOB = Path(__file__).resolve().parent / "_listen.py"
CLEAR, LIKELY = 0.40, 0.20  # tagger scores: clear / likely; anything lower is not reported on its own
FPS = 25.0
ON, STANDOUT = 1.5, 2.5     # finder: the phrase fits (logit), and stands out from this video (robust z)
SHORT_CLIP_S = 15
SURE, FAIR = 5.0, 2.5       # finder peak that is clear on its own / likely on its own

# What the finder listens for when nobody asks for anything. Several wordings per sound are averaged, because one
# wording alone is fooled more easily.
PHRASES = {
    "knocking": ["a person knocking on a door", "knocking", "a knock on a wooden door", "wood knock"],
    "door": ["a door opening", "a door closing", "a door slamming", "a creaking door"],
    "footsteps": ["footsteps", "a person walking on a wooden floor", "a footstep"],
    "rain": ["rain", "rain falling on a roof"], "thunder": ["thunder", "a thunderclap"],
    "wind": ["wind blowing", "howling wind"], "water": ["water pouring", "a stream of water", "splashing water"],
    "fire": ["a crackling fire", "a match being struck"],
    "paper or pages": ["a page turning", "paper rustling", "flipping the pages of a book"],
    "dishes": ["dishes clinking", "a plate being put on a table", "cutlery"],
    "chair or scraping": ["a chair scraping on the floor", "something scraping"],
    "breaking or crashing": ["glass breaking", "something crashing to the floor"],
    "bang or explosion": ["an explosion", "a loud bang", "a gunshot"], "thud": ["a heavy thud", "something falling down"],
    "whoosh": ["a whoosh sound effect", "a fast swish"], "bell or chime": ["a bell ringing", "a chime"],
    "phone": ["a phone ringing", "a phone notification"], "alarm or siren": ["an alarm", "a siren"],
    "laughter": ["laughter", "a person laughing"], "crying": ["a person crying", "a baby crying"],
    "screaming or shouting": ["a person screaming", "a person shouting"],
    "gasp or breath": ["a person gasping", "heavy breathing", "a sigh"], "whispering": ["a person whispering"],
    "singing": ["a person singing"], "coughing or sneezing": ["a person coughing", "a person sneezing"],
    "crowd or applause": ["applause", "a crowd cheering", "a crowd talking"],
    "dog": ["a dog barking", "a dog growling"], "cat": ["a cat meowing"], "bird": ["a bird chirping", "birds singing"],
    "goat or sheep": ["a goat bleating", "a sheep"], "horse or hooves": ["horse hooves", "a horse neighing"],
    "insects": ["crickets chirping", "a buzzing insect"], "rooster or chicken": ["a rooster crowing", "a chicken clucking"],
    "vehicle": ["a car driving by", "a motorcycle", "a truck engine"], "car horn": ["a car horn honking"],
    "keyboard or clicking": ["typing on a keyboard", "a mouse click"], "camera shutter": ["a camera shutter"],
    "clock": ["a clock ticking"], "drum or percussion": ["a drum hit", "percussion"],
    "eating or drinking": ["a person chewing", "a person slurping"],
    "spraying": ["an aerosol spray", "a spray bottle"], "tape or packaging": ["peeling tape", "plastic packaging crinkling"],
    "music": ["music", "background music"],
}
VOICES = {"a child talking": ["a child speaking"], "a woman talking": ["a woman speaking"],
          "a man talking": ["a man speaking"]}  # only used as rivals: a child's line is not "a baby crying"

# AudioSet has many near-synonyms. One plain name each, so "Door", "Slam" and "Creak" add up instead of competing.
GROUPS = {
    "rain": ["Rain", "Raindrop", "Rain on surface"], "thunder": ["Thunder", "Thunderstorm"],
    "wind": ["Wind", "Rustling leaves", "Wind noise (microphone)"],
    "water": ["Water", "Stream", "Waterfall", "Ocean", "Waves, surf", "Pour", "Splash, splatter", "Drip", "Gurgling",
              "Water tap, faucet", "Trickle, dribble"],
    "fire": ["Fire", "Crackle"], "door": ["Door", "Slam", "Sliding door", "Creak", "Squeak", "Cupboard open or close"],
    "knocking": ["Knock", "Tap"], "footsteps": ["Walk, footsteps", "Run", "Shuffle"],
    "dishes": ["Dishes, pots, and pans", "Cutlery, silverware", "Chink, clink", "Glass"],
    "breaking or crashing": ["Breaking", "Smash, crash", "Shatter", "Crack"],
    "bang or explosion": ["Explosion", "Bang", "Burst, pop", "Boom", "Gunshot, gunfire", "Eruption"],
    "paper or pages": ["Tearing"], "tape or packaging": ["Crumpling, crinkling"], "thud": ["Thump, thud", "Thunk"],
    "chair or scraping": ["Scrape", "Scratch", "Rub"], "coughing or sneezing": ["Cough", "Sneeze", "Throat clearing"],
    "eating or drinking": ["Chewing, mastication", "Biting"], "spraying": ["Spray"], "music": ["Music"],
    "whoosh": ["Whoosh, swoosh, swish", "Whip"], "bell or chime": ["Bell", "Chime", "Ding", "Ding-dong", "Doorbell",
                                                                 "Church bell", "Jingle bell", "Bicycle bell"],
    "phone": ["Telephone", "Telephone bell ringing", "Ringtone"], "alarm or siren": ["Alarm", "Siren", "Buzzer", "Alarm clock"],
    "laughter": ["Laughter", "Giggle", "Chuckle, chortle", "Belly laugh", "Baby laughter", "Snicker"],
    "crying": ["Crying, sobbing", "Baby cry, infant cry", "Whimper", "Wail, moan"],
    "screaming or shouting": ["Screaming", "Shout", "Yell", "Children shouting", "Bellow"],
    "gasp or breath": ["Gasp", "Breathing", "Sigh", "Pant", "Snoring", "Wheeze"], "whispering": ["Whispering"],
    "singing": ["Singing", "Choir", "Child singing", "Male singing", "Female singing", "Chant"],
    "crowd or applause": ["Crowd", "Applause", "Clapping", "Cheering", "Hubbub, speech noise, speech babble", "Chatter"],
    "dog": ["Dog", "Bark", "Bow-wow", "Growling", "Yip", "Howl"], "cat": ["Cat", "Meow", "Purr", "Hiss"],
    "bird": ["Bird", "Bird vocalization, bird call, bird song", "Chirp, tweet", "Pigeon, dove", "Crow", "Owl", "Hoot"],
    "goat or sheep": ["Goat", "Sheep", "Bleat"], "horse or hooves": ["Horse", "Clip-clop", "Neigh, whinny"],
    "insects": ["Insect", "Cricket", "Mosquito", "Bee, wasp, etc.", "Fly, housefly"], "rooster or chicken":
        ["Chicken, rooster", "Crowing, cock-a-doodle-doo", "Cluck", "Fowl"],
    "vehicle": ["Vehicle", "Car", "Truck", "Motorcycle", "Bus", "Engine", "Car passing by", "Motor vehicle (road)",
                "Traffic noise, roadway noise", "Accelerating, revving, vroom"],
    "car horn": ["Vehicle horn, car horn, honking", "Toot", "Air horn, truck horn"],
    "keyboard or clicking": ["Typing", "Computer keyboard", "Clicking"],
    "camera shutter": ["Camera", "Single-lens reflex camera"], "clock": ["Clock", "Tick", "Tick-tock"],
    "drum or percussion": ["Drum", "Percussion", "Drum kit", "Bass drum", "Snare drum", "Timpani", "Cymbal"],
}
OF = {t: g for g, ts in GROUPS.items() for t in ts}
VOICE = {"Child speech, kid speaking": "child", "Children shouting": "child", "Child singing": "child",
         "Female speech, woman speaking": "woman", "Male speech, man speaking": "man"}
SPEECH = {"Speech", "Narration, monologue", "Conversation", "Speech synthesizer", *list(VOICE)[::3], *list(VOICE)[3:]}
VAGUE = {"Sound effect", "Silence", "Inside, small room", "Inside, large room or hall", "Inside, public space",
         "Outside, urban or manmade", "Outside, rural or natural", "Noise", "Static", "White noise", "Animal",
         "Domestic animals, pets", "Musical instrument", "Mechanisms", "Livestock, farm animals, working animals"}


def named(tags: dict) -> dict:
    """{raw tag: score} -> {plain name: score}. Near-synonyms combine as 1 - prod(1 - p)."""
    miss: dict[str, float] = {}
    for t, p in tags.items():
        if t in VAGUE:
            continue
        g = "speech" if t in SPEECH else OF.get(t, t.lower())
        miss[g] = miss.get(g, 1.0) * (1 - p)
    return {g: round(1 - m, 3) for g, m in miss.items()}


def timeline(windows: list[dict], floor: float = LIKELY, silent_db: float = -60.0) -> list[dict]:
    """Join neighbouring windows that hear the same thing into events: start, end, sound, score, sure."""
    live: dict[str, dict] = {}
    done: list[dict] = []
    for w in windows:
        if w["db"] < silent_db:
            continue
        for name, p in named(w["tags"]).items():
            if p < floor:
                continue
            e = live.get(name)
            if e and w["start"] <= e["end"] + 0.01:
                e["end"] = max(e["end"], w["end"])
                if p > e["score"]:
                    e.update(score=p, peak_at=round((w["start"] + w["end"]) / 2, 1))
            else:
                if e:
                    done.append(e)
                live[name] = {"start": w["start"], "end": w["end"], "sound": name, "score": p,
                              "peak_at": round((w["start"] + w["end"]) / 2, 1)}
    done += live.values()
    for e in done:
        e["sure"] = "clear" if e["score"] >= CLEAR else "likely"
    return sorted(done, key=lambda e: (e["start"], -e["score"]))


def pitch(x: np.ndarray, sr: int) -> int | None:
    """Median voice pitch in Hz over the voiced frames, or None. Window-corrected autocorrelation."""
    n = int(0.04 * sr)
    if len(x) < n or np.abs(x).max() < 1e-3:
        return None
    win = np.hanning(n)
    ref = np.fft.irfft(np.abs(np.fft.rfft(win, 4 * n)) ** 2)[:n]
    lo, hi, pk, out = sr // 600, sr // 70, np.abs(x).max(), []
    for i in range(0, len(x) - n, n // 4):
        w = x[i:i + n] - x[i:i + n].mean()
        if np.sqrt((w ** 2).mean()) < 0.07 * pk:
            continue
        c = np.fft.irfft(np.abs(np.fft.rfft(w * win, 4 * n)) ** 2)[:n]
        c = c / (c[0] + 1e-12) / (ref / ref[0] + 1e-9)
        m = c[lo:hi].max()
        if m < 0.6:
            continue
        k = next((j for j in range(lo + 1, hi - 1) if c[j] > 0.85 * m and c[j - 1] <= c[j] >= c[j + 1]), None)
        if k:
            out.append(sr / k)
    return int(np.median(out)) if len(out) > 3 else None


def speaker(tags: dict, hz: int | None) -> dict:
    """child / woman / man for one spoken line. The tagger confuses children with women, so pitch decides there."""
    s = {"child": 0.0, "woman": 0.0, "man": 0.0}
    for t, p in tags.items():
        if t in VOICE:
            s[VOICE[t]] = max(s[VOICE[t]], p)
    if hz is None:
        best = max(s, key=s.get)
        return {"voice": best if s[best] >= 0.1 else "unknown", "sure": "guess"}
    by_pitch = "man" if hz < 165 else "woman" if hz < 270 else "child"
    high = s["child"] + s["woman"]
    if by_pitch == "man":
        return {"voice": "man", "sure": "likely" if s["man"] >= high else "guess"}
    if s["man"] > max(0.05, 1.5 * high):  # a man speaking high or shouting
        return {"voice": "man", "sure": "guess"}
    if by_pitch == "child":
        return {"voice": "child", "sure": "likely" if s["child"] >= 0.03 else "guess"}
    return {"voice": "child" if s["child"] > 1.5 * s["woman"] and s["child"] >= 0.05 else "woman", "sure": "guess"}


def lines_of(transcript: dict, gap: float = 0.45) -> list[dict]:
    """Whisper words -> lines, split where the speaker pauses or a sentence ends."""
    out: list[dict] = []
    for w in (w for s in transcript["segments"] for w in s["words"]):
        last = out[-1] if out else None
        if last and w["start"] - last["end"] < gap and not re.search(r"[.!?]$", last["text"]):
            last["end"], last["text"] = w["end"], f"{last['text']} {w['w']}"
        else:
            out.append({"start": w["start"], "end": w["end"], "text": w["w"]})
    return out


def run_job(*args, timeout=3600):
    return media.run([config.listen_python(), "-I", JOB, *args], timeout=timeout)


def probe() -> dict:
    try:
        return json.loads(run_job("probe", timeout=120).stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"error": str(e)[-200:]}


def _job(*cmd):
    r = run_job(*cmd, "--device", config.env("EARS_LISTEN_DEVICE", "auto"))
    if r.returncode != 0:
        tail = r.stderr.strip()[-500:]
        if "No module named" in tail or "cannot import name" in tail:
            raise RuntimeError('The listener needs torch and transformers 5 or newer: pip install '
                               '"ears-audio-qc-mcp[listen]" (or set EARS_LISTEN_PYTHON to a Python that has them).')
        raise RuntimeError("Listening failed: " + tail)


def _wav(src, dst, rate, start=None, end=None, channels=1):
    cut = (["-ss", start] if start else []) + (["-t", float(end) - float(start or 0)] if end else [])
    r = media.run([config.ffmpeg_bin(), "-v", "error", "-y", *cut, "-i", src, "-map", "0:a:0", "-ac", channels,
                   "-ar", rate, "-c:a", "pcm_s16le", dst])
    if r.returncode != 0 or not Path(dst).exists():
        raise RuntimeError(f"ffmpeg could not decode the audio: {r.stderr.strip()[-300:]}")
    return dst


def _open(media_path, start, end) -> tuple[Path, float]:
    src = config.safe_path(media_path)
    if start and start < 0 or (end is not None and end <= (start or 0)):
        raise ValueError("start must be 0 or more, and end must come after start.")
    if not any(s.get("codec_type") == "audio" for s in media.ffprobe(src).get("streams", [])):
        raise ValueError(f"There is no sound in {src.name}.")
    return src, float(start or 0)


def _without_voice(src, t: Path, start, end) -> Path:
    """The same stretch with the talking taken out (Demucs)."""
    st = stems.demucs(_wav(src, t / "a44.wav", 44100, start, end, 2), t / "stems")
    return _wav(st["music"], t / "novoice48.wav", 48000)


def finder_scores(wav48, phrases: list[str], t: Path) -> np.ndarray:
    """[phrase, frame] logits at 25 frames a second."""
    (t / "phrases.json").write_text(json.dumps(phrases), encoding="utf-8")
    _job("find", wav48, t / "found.npz", t / "phrases.json", "--model", config.env("EARS_SOUND_MODEL", FINDER))
    return np.load(t / "found.npz")["logits"]


def standout(x: np.ndarray) -> np.ndarray:
    """How far each frame rises over what this phrase normally scores in this video (robust z)."""
    if len(x) < SHORT_CLIP_S * FPS:  # one sound can fill a short clip: compare with what phrases usually score
        return (x + 2.5) / 1.5
    med = np.median(x)
    return (x - med) / max(0.5, 1.4826 * float(np.median(np.abs(x - med))))


def moments(x: np.ndarray, on: float = ON, z: float = STANDOUT, join_s: float = 0.35) -> list[dict]:
    """Frames where a phrase fits and stands out, joined into moments with start, end and the peak."""
    keep = np.where((x > on) & (standout(x) > z))[0]
    out: list[list[int]] = []
    for i in keep:
        if out and i - out[-1][1] <= join_s * FPS:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return [{"start": round(a / FPS, 2), "end": round((b + 1) / FPS, 2), "peak": round(float(x[a:b + 1].max()), 1),
             "at": round((a + int(x[a:b + 1].argmax())) / FPS, 2)} for a, b in out]


def how_sure(peak: float, agree: float) -> str:
    """Both ears: clear or likely. The finder alone names wrong things too easily, so it needs a very strong score."""
    if agree >= LIKELY or (agree >= 0.1 and peak >= SURE):
        return "clear"
    return "likely" if agree >= 0.1 or peak >= SURE + 1 else "maybe"


def second_ear(windows: list[dict], sound: str, a: float, b: float) -> float:
    """The tagger's best score for the same sound around a moment."""
    return max([named(w["tags"]).get(sound, 0.0) for w in windows if w["start"] < b + 0.3 and a - 0.3 < w["end"]] or [0.0])


def pick(events: list[dict]) -> list[dict]:
    """One bang often looks like a knock, a door and a thud. Keep the best name per moment, and list the others."""
    left = sorted(events, key=lambda e: (e["agree"], e["peak"]), reverse=True)
    out: list[dict] = []
    for e in left:
        host = next((o for o in out if e["start"] < o["end"] and o["start"] < e["end"] and
                     min(e["end"], o["end"]) - max(e["start"], o["start"]) >= 0.5 * min(e["end"] - e["start"],
                                                                                       o["end"] - o["start"])), None)
        if host is None:
            out.append({**e, "or": []})
        elif e["sound"] != host["sound"] and e["sound"] not in host["or"] and len(host["or"]) < 3:
            host["or"].append(e["sound"])
    return sorted(out, key=lambda e: e["start"])


def find_sound(media_path, sounds: list[str], *, start=None, end=None, under_speech=False) -> dict:
    """When does each described sound happen?"""
    sounds = [voices.clean_name(q) for q in sounds if q and q.strip()]
    if not sounds or len(sounds) > 50:
        raise ValueError("Describe between 1 and 50 sounds, for example \"a knock on a wooden door\".")
    src, off = _open(media_path, start, end)
    with tempfile.TemporaryDirectory(prefix="ears_find_") as tmp:
        t = Path(tmp)
        wav = _without_voice(src, t, start, end) if under_speech else _wav(src, t / "a48.wav", 48000, start, end)
        rivals = {**PHRASES, **VOICES}
        flat = [p for ps in rivals.values() for p in ps]
        x = finder_scores(wav, sounds + flat, t)
    i, rows = len(sounds), {}
    for name, ps in rivals.items():
        row = x[i:i + len(ps)].mean(0)
        rows[name], i = (row, standout(row)), i + len(ps)
    res = []
    for q, row in zip(sounds, x):
        hits = moments(row)
        steady = float((row > 3).mean()) if len(row) >= SHORT_CLIP_S * FPS else 0.0
        for h in hits:
            k = slice(max(0, int(h["at"] * FPS) - 5), int(h["at"] * FPS) + 6)
            better = {n: float(r[k].max()) for n, (r, z) in rows.items() if z[k].max() > STANDOUT}
            better = {n: v for n, v in better.items() if v > h["peak"] + 1.0}
            level = (h["peak"] >= SURE) + (h["peak"] >= FAIR) - bool(better)
            h["sure"] = ("maybe", "likely", "clear")[max(0, level)]
            h["sounds_more_like"] = sorted(better, key=better.get, reverse=True)[:3]
            h.update({k: round(h[k] + off, 2) for k in ("start", "end", "at")})
        k = int(row.argmax())
        res.append({"sound": q, "found": steady >= 0.3 or any(h["sure"] != "maybe" for h in hits), "times": hits[:60],
                    "all_through": steady >= 0.3,
                    "best_moment": {"at": round(k / FPS + off, 2), "peak": round(float(row[k]), 1)}})
    return {"media": str(src), "talking_removed": bool(under_speech), "results": res, "label": "AI_INFERRED",
            "limits": LIMITS}


LIMITS = ("Names are a model's best guess: play the moment before you rely on it. Quiet sounds under talking or music can be "
          "missed, so a missing name does not prove the sound is absent. EARS cannot tell if a voice is good or spooky.")


def listen(media_path, *, start=None, end=None, use_whisper=True, under_speech=False, language=None, whisper_model=None,
           known_voices: dict[str, str] | None = None, transcript=None, progress=lambda a, b, m: None) -> dict:
    """Listen to a video or audio file (or the part from start to end). Writes nothing beside it."""
    src, off = _open(media_path, start, end)
    skipped: list[str] = []
    with tempfile.TemporaryDirectory(prefix="ears_listen_") as tmp:
        t = Path(tmp)
        wav = _wav(src, t / "a16.wav", 16000, start, end)
        x, sr = sf.read(wav, dtype="float32")
        lines: list[dict] = []
        if use_whisper or transcript:
            progress(1, 5, "Writing down what is said")
            try:
                lines = lines_of(transcript or speech.whisper(wav, t / "tr.json", language, whisper_model))
            except Exception as e:
                skipped.append(f"words and speakers: {e}")
        progress(2, 5, "Naming the sounds")
        extra = []
        if lines:
            (t / "spans.json").write_text(json.dumps([[l["start"], l["end"]] for l in lines]))
            extra = ["--spans", t / "spans.json"]
        _job("tag", wav, t / "tags.json", *extra)
        raw = json.loads((t / "tags.json").read_text(encoding="utf-8"))
        for l, s in zip(lines, raw.get("spans", [])):
            l["pitch_hz"] = pitch(x[int(l["start"] * sr):int(l["end"] * sr)], sr)
            l.update(speaker(s["tags"], l["pitch_hz"]))
        tagged = raw["short"]
        quiet = None
        if under_speech:
            progress(3, 5, "Taking the talking out to hear underneath")
            try:
                quiet = _without_voice(src, t, start, end)
                _job("tag", _wav(quiet, t / "nv16.wav", 16000), t / "tags2.json")
                tagged = tagged + json.loads((t / "tags2.json").read_text(encoding="utf-8"))["short"]
            except Exception as e:
                skipped.append(f"listening under the talking: {e}")
        progress(4, 5, "Finding when each sound happens")
        heard, all_through = [], []
        try:
            flat = [p for ps in PHRASES.values() for p in ps]
            score = finder_scores(quiet or _wav(src, t / "a48.wav", 48000, start, end), flat, t)
            i = 0
            for name, ps in PHRASES.items():
                row = score[i:i + len(ps)].mean(0)
                i += len(ps)
                share, ear2 = float((row > 3).mean()), max([named(w["tags"]).get(name, 0) for w in raw["long"]] or [0])
                if share >= 0.3 and ear2 >= 0.1 and len(row) >= SHORT_CLIP_S * FPS:
                    all_through.append({"sound": name, "share_of_time": round(share, 2),
                                        "sure": "clear" if ear2 >= LIKELY else "likely"})
                    continue
                for h in moments(row):
                    agree = second_ear(tagged, name, h["start"], h["end"])
                    if agree < 0.1 and h["peak"] < FAIR:
                        continue
                    h.update(sound=name, agree=round(agree, 2), sure=how_sure(h["peak"], agree))
                    heard.append(h)
            heard = pick(heard)
        except Exception as e:  # no finder: the tagger alone still gives a coarse answer
            skipped.append(f"exact times (finder): {e}")
            heard = [{"start": e["start"], "end": e["end"], "at": e["peak_at"], "sound": e["sound"], "agree": e["score"],
                      "sure": e["sure"], "or": []} for e in timeline(raw["short"]) if e["sound"] != "speech"]
        who = []
        if known_voices and lines:
            who = voices.label_lines(lines, x, voices.enroll(known_voices))
    for e in heard:
        e["under_speech"] = any(l["start"] < e["at"] < l["end"] for l in lines)
    for e in (*heard, *lines):
        e.update({k: round(e[k] + off, 2) for k in ("start", "end", "at") if k in e})
    progress(5, 5, "Done")
    return {"media": str(src), "from_s": off, "duration_s": raw["duration"], "summary": tell(heard, all_through, lines),
            "all_through": all_through, "heard": heard, "lines": lines, "speakers": who,
            "talking_removed": quiet is not None, "skipped": skipped, "device": raw["device"], "label": "AI_INFERRED",
            "limits": LIMITS}


def tell(heard, all_through, lines) -> str:
    """The answer in one plain paragraph."""
    said = []
    if all_through:
        said.append("All through: " + ", ".join(a["sound"] for a in all_through))
    count: dict[str, list] = {}
    for e in heard:
        if e["sure"] != "maybe":
            count.setdefault(e["sound"], []).append(e["at"])
    if count:
        said.append("Heard: " + ", ".join(
            f"{n} at " + ", ".join(f"{int(v // 60)}:{v % 60:04.1f}" for v in ts[:4])
            + (f" and {len(ts) - 4} more" if len(ts) > 4 else "")
            for n, ts in sorted(count.items(), key=lambda q: -len(q[1]))))
    elif heard:
        best = sorted(heard, key=lambda e: e["peak"] if "peak" in e else 0, reverse=True)[:3]
        said.append("Not sure, but maybe: " + ", ".join(dict.fromkeys(e["sound"] for e in best)))
    kinds: dict[str, int] = {}
    for l in lines:
        kinds[l.get("voice", "unknown")] = kinds.get(l.get("voice", "unknown"), 0) + 1
    if kinds:
        said.append("Talking: " + ", ".join(f"{k} ({n} lines)" for k, n in kinds.items()))
    return ". ".join(said) + "." if said else "Nothing was recognised."
