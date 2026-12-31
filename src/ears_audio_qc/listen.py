"""Listening: what is heard, when, and who is talking.

Two ears and a trick:
  * the finder (PE-A-Frame) scores any phrase, "a knock on a wooden door", against every 40 ms of the sound;
  * the tagger (AST) names 527 everyday sounds on its own and confirms or doubts what the finder heard;
  * on request, Demucs takes the talking out first, which uncovers some of the sounds hidden under a voice.
Every score is read against the rest of the same video: a sound must stand out from what that video always sounds like.

A name is given only when both ears agree. When they do not, the answer is "unknown sound" with what it could be.
The words are written down in fixed pieces of the file, so they do not change with the part you ask for, and every
spoken line is rated: clear, hard to hear or buried (see hearing.py).

It recognises sounds. It cannot judge whether a voice is good, spooky or right for a character. That stays with a
human ear.
"""
from __future__ import annotations

import difflib
import json
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config, hearing, media, speech, stems, voices

FINDER = "facebook/pe-a-frame-small"
JOB = Path(__file__).resolve().parent / "_listen.py"
CLEAR, LIKELY = 0.40, 0.20  # tagger scores: clear / likely; anything lower is not reported on its own
FPS = 25.0
ON, STANDOUT = 1.5, 2.5     # finder: the phrase fits (logit), and stands out from this video (robust z)
SHORT_CLIP_S = 15
SURE, FAIR = 5.0, 2.5       # finder peak that is clear on its own / likely on its own
FIND_Z, FIND_LIKELY = 2.0, 3.0  # asked sounds: how far a moment must stand out, and the peak that counts as found
ALONE_LIKELY = 4.0          # the same peak for one track heard alone: with nothing else playing, look-alikes score higher
FITS_WELL = 4.0             # a moment that fits this well is worth a listen, even when a look-alike fits better
SAME = 0.75                 # two wordings this alike (the finder's own text likeness) mean the same sound
AGREE = 0.15                # the tagger must confirm a name at least this much, or the sound stays unnamed
UNKNOWN, TOO_SHORT = "unknown sound", "too short to tell"
UNNAMED_PEAK = 4.0          # a moment nobody can name is only worth reporting when the finder heard it strongly
SHORT_LINE_S, SHORT_LINE_WORDS = 1.0, 3  # a line under 1 s or under 3 words is too short to tell a high voice apart
MAX_LINE_S = 6.0            # a longer "line" is several lines that ran together: it is cut at its longest pauses
LOW_VOICE_HZ, WILD_HZ = 165, 450         # under 165 Hz is a man even in a short line; over 450 Hz is not a voice pitch
KNOWN_MATCH, KNOWN_LEAD = 0.35, 0.15     # how well a short line must match a known voice to take its kind
VOICE_TRACK = ("voice", "voices", "vocals", "vocal", "dialogue", "dialog", "narration", "speech", "talking", "vo")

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
        if (last and w["start"] - last["end"] < gap and not re.search(r"[.!?]$", last["text"])
                and bool(w.get("second")) == bool(last["_w"][0].get("second"))):
            last["end"], last["text"] = w["end"], f"{last['text']} {w['w']}"
            last["_w"].append(w)
        else:
            out.append({"start": w["start"], "end": w["end"], "text": w["w"], "_w": [w]})
    return [piece for l in out for piece in _cut_long(l)]


def _cut_long(line: dict) -> list[dict]:
    """A "line" longer than 6 s is several lines that ran together (fast talking, written down without full stops).
    Cut it at its longest pause, again and again, so every line can be rated on its own."""
    ws = line["_w"]
    if line["end"] - line["start"] <= MAX_LINE_S or len(ws) < 6:
        return [line]
    pause, i = max((ws[i + 1]["start"] - ws[i]["end"], i) for i in range(1, len(ws) - 2))
    if pause < 0.1:
        return [line]
    halves = [ws[:i + 1], ws[i + 1:]]
    return [piece for h in halves for piece in _cut_long(
        {"start": h[0]["start"], "end": h[-1]["end"], "text": " ".join(w["w"] for w in h), "_w": h})]


def voice_kind(tags: dict, hz: int | None, seconds: float, words: int) -> dict:
    """speaker(), but honest about short lines. A low voice is a man even in one word. A high voice in a short line
    can be a child, a woman, or a man asking a question or shouting, so that is "too short to tell"."""
    steady_hz = None if hz is None or hz > WILD_HZ else hz  # over 450 Hz the pitch reading is a whisper or an effect
    if (seconds < SHORT_LINE_S or words < SHORT_LINE_WORDS) and (steady_hz is None or steady_hz >= LOW_VOICE_HZ):
        return {"voice": TOO_SHORT, "sure": "guess"}
    return speaker(tags, steady_hz)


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


def _split(src, t: Path, start, end) -> dict:
    """Demucs on the same stretch: {"vocals": the talking alone, "music": everything else}."""
    return stems.demucs(_wav(src, t / "a44.wav", 44100, start, end, 2), t / "stems")


def _without_voice(src, t: Path, start, end) -> Path:
    """The same stretch with the talking taken out (Demucs)."""
    return _wav(_split(src, t, start, end)["music"], t / "novoice48.wav", 48000)


def finder_scores(wav48, phrases: list[str], t: Path) -> np.ndarray:
    """[phrase, frame] logits at 25 frames a second."""
    (t / "phrases.json").write_text(json.dumps(phrases), encoding="utf-8")
    _job("find", wav48, t / "found.npz", t / "phrases.json", "--model", config.env("EARS_SOUND_MODEL", FINDER))
    return np.load(t / "found.npz")["logits"]


def _finder(wav48, phrases: list[str], t: Path):
    """finder_scores(), plus how alike the finder itself thinks the phrases are (unit vectors), or None."""
    x = finder_scores(wav48, phrases, t)
    try:
        text = np.load(t / "found.npz")["text"]
        return x, text if len(text) == len(phrases) else None
    except Exception:
        return x, None


FILLER = {"a", "an", "the", "of", "on", "in", "to", "and", "or", "with", "from", "by", "at", "is", "being", "person",
          "someone", "something", "sound", "noise", "effect", "loud", "quiet", "soft", "heavy", "big", "small", "fast",
          "slow", "far", "away", "sudden", "long", "short"}


def _roots(s: str) -> set[str]:
    return {r for r in (re.sub(r"(ing|es|s)$", "", w) for w in re.findall(r"[a-z]+", s.lower()) if w not in FILLER)
            if len(r) >= 3}


def same_meaning(asked: str, name: str, wordings: list[str], likeness: float | None = None) -> bool:
    """Is an asked sound the same thing as one of the built-in names? "a camera shutter click" and "camera shutter"
    are: one must not count against the other. The finder's own text likeness decides; without it, shared words do."""
    if likeness is not None:
        return likeness >= SAME
    return any(_roots(asked) & _roots(w) for w in (name, *wordings))


def clock(v: float) -> str:
    return f"{int(v // 60)}:{v % 60:04.1f}"


def read_scores(x: np.ndarray, sounds: list[str], text=None, off: float = 0.0, talking_removed: bool = False,
                live: np.ndarray | None = None) -> list[dict]:
    """Finder scores -> the answer for every asked sound. Rows of x: the asked sounds, then every built-in wording.

    A moment counts as found when the asked sound fits ("likely" from a peak of 3, "clear" from 5 and well ahead of
    everything else) and no other sound fits better. Names that mean the same as the asked sound, and sounds that are
    there all the time (a music bed), are not held against it. Weak or doubtful moments go to "maybe_times". Every
    moment says how far it is ahead of the best other name ("lead", negative when another name fits better).

    `live` is for one separate track heard alone: it marks the frames where the track is not silent. Only those
    frames are read, and the bar is higher (a peak of 4), because with nothing else playing look-alikes score higher."""
    rows, i = {}, len(sounds)
    for name, ps in {**PHRASES, **VOICES}.items():
        rows[name], i = (x[i:i + len(ps)].mean(0), i, ps), i + len(ps)
    ref = slice(None) if live is None else live
    long = (x.shape[1] if live is None else int(live.sum())) >= SHORT_CLIP_S * FPS
    bed = {n for n, (r, _, _) in rows.items() if long and float((r[ref] > 3).mean()) >= 0.3}
    need = FIND_LIKELY if live is None else ALONE_LIKELY
    res = []
    for k, (q, row) in enumerate(zip(sounds, x)):
        same = {n for n, (_, j, ps) in rows.items() if same_meaning(
            q, n, ps, None if text is None else float((text[j:j + len(ps)] @ text[k]).max()))}
        hits = moments(row, z=FIND_Z, live=live)
        steady = float((row[ref] > 3).mean()) if long else 0.0
        for h in hits:
            w = slice(max(0, int(h["at"] * FPS) - 5), int(h["at"] * FPS) + 6)
            other = {n: float(r[w].max()) for n, (r, _, _) in rows.items() if n not in same and n not in bed}
            more = sorted((n for n, v in other.items() if v > h["peak"]), key=other.get, reverse=True)[:3]
            ahead = h["peak"] - max(other.values(), default=-99.0)
            if more or h["peak"] < need:
                h["sure"] = "maybe"
            else:
                h["sure"] = "clear" if h["peak"] >= SURE and ahead >= 1.0 else "likely"
            h["sounds_more_like"] = more
            h["lead"] = round(min(ahead, 99.0), 1)
            h.update({key: round(h[key] + off, 2) for key in ("start", "end", "at")})
        real, weak = [h for h in hits if h["sure"] != "maybe"], [h for h in hits if h["sure"] == "maybe"]
        top = int(np.where(live, row, -np.inf).argmax()) if live is not None and live.any() else int(row.argmax())
        res.append({"sound": q, "found": steady >= 0.3 or bool(real), "times": real[:60], "maybe_times": weak[:20],
                    "all_through": steady >= 0.3,
                    "best_moment": {"at": round(top / FPS + off, 2), "peak": round(float(row[top]), 1)},
                    "answer": _answer(real, weak, steady >= 0.3, talking_removed)})
    return res


def _answer(real: list[dict], weak: list[dict], all_through: bool, talking_removed: bool) -> str:
    """One plain sentence, so that "found" and the times can never seem to disagree."""
    if all_through:
        return "Heard all through."
    if real:
        best = "clear" if any(h["sure"] == "clear" for h in real) else "likely"
        return (f"Found {len(real)} time{'s' if len(real) > 1 else ''} ({best}): at "
                + ", ".join(clock(h["at"]) for h in real[:6]) + (" and more." if len(real) > 6 else "."))
    if weak:
        strong = [h for h in weak if h["peak"] >= FITS_WELL and h["sounds_more_like"]]
        if strong:  # not a weak match: a look-alike. Running water fits "spraying" too, and EARS cannot tell which it is
            h = max(strong, key=lambda h: h["peak"])
            many = len(weak) > 1
            return (f"Not found for sure. At {clock(h['at'])} something fits it well, but fits {h['sounds_more_like'][0]} even "
                    "better: it may be your sound or a look-alike, so listen there. "
                    + (f"{len(weak)} moments are" if many else "It is") + " in maybe_times, not in times.")
        like = next((h["sounds_more_like"][0] for h in weak if h["sounds_more_like"]), None)
        return (f"Not found for sure. {len(weak)} moment{'s' if len(weak) > 1 else ''} sound{'' if len(weak) > 1 else 's'} "
                f"a little like it (at " + ", ".join(clock(h["at"]) for h in weak[:4]) + "), but "
                + (f"more like {like}." if like else "the match is weak.") + " These are in maybe_times, not in times.")
    return ("Not heard. That does not prove it is missing: short or quiet sounds under talking or music are often missed."
            + ("" if talking_removed else " Try under_speech, or give the separate tracks to the checklist check."))


def standout(x: np.ndarray, live: np.ndarray | None = None) -> np.ndarray:
    """How far each frame rises over what this phrase normally scores in this video (robust z).

    `live` marks the frames that count as "normally": a separate track is digital silence between its sounds, and
    silence must not set the normal level."""
    ref = x if live is None else x[live]
    if len(ref) < SHORT_CLIP_S * FPS:  # one sound can fill a short clip: compare with what phrases usually score
        return (x + 2.5) / 1.5
    med = np.median(ref)
    return (x - med) / max(0.5, 1.4826 * float(np.median(np.abs(ref - med))))


def moments(x: np.ndarray, on: float = ON, z: float = STANDOUT, join_s: float = 0.35,
            live: np.ndarray | None = None) -> list[dict]:
    """Frames where a phrase fits and stands out, joined into moments with start, end and the peak."""
    ok = (x > on) & (standout(x, live) > z)
    keep = np.where(ok if live is None else ok & live)[0]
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


def unnamed(events: list[dict]) -> list[dict]:
    """One ear alone names wrong things too easily (leaf footsteps came out as "spraying", low music as "dog").
    A name the tagger does not confirm is taken back: the sound becomes "unknown sound", and the finder's guesses move
    to "could_be". Weak unnamed moments are dropped, and unnamed moments that touch are joined into one."""
    out: list[dict] = []
    for e in sorted(events, key=lambda e: e["start"]):
        e = {**e, "could_be": []}
        if e["agree"] >= AGREE:
            out.append(e)
            continue
        if e["peak"] < UNNAMED_PEAK:
            continue
        e.update(could_be=[e["sound"], *e["or"]], sound=UNKNOWN, sure="maybe")
        last = next((o for o in reversed(out) if o["sound"] == UNKNOWN), None)
        if last and e["start"] <= last["end"] + 0.1:
            first, second = (last, e) if last["peak"] >= e["peak"] else (e, last)
            last.update(end=max(last["end"], e["end"]), at=first["at"], peak=first["peak"], agree=first["agree"],
                        could_be=list(dict.fromkeys(first["could_be"] + second["could_be"]))[:4],
                        **{"or": list(dict.fromkeys(first["or"] + second["or"]))[:3]})
        else:
            out.append(e)
    return out


def find_sound(media_path, sounds: list[str], *, start=None, end=None, under_speech=False) -> dict:
    """When does each described sound happen?"""
    sounds = [voices.clean_name(q) for q in sounds if q and q.strip()]
    if not sounds or len(sounds) > 50:
        raise ValueError("Describe between 1 and 50 sounds, for example \"a knock on a wooden door\".")
    src, off = _open(media_path, start, end)
    with tempfile.TemporaryDirectory(prefix="ears_find_") as tmp:
        t = Path(tmp)
        wav = _without_voice(src, t, start, end) if under_speech else _wav(src, t / "a48.wav", 48000, start, end)
        x, text = _finder(wav, sounds + [p for ps in {**PHRASES, **VOICES}.values() for p in ps], t)
    return {"media": str(src), "talking_removed": bool(under_speech),
            "results": read_scores(x, sounds, text, off, bool(under_speech)), "label": "AI_INFERRED", "limits": LIMITS}


LIMITS = ("Names are a model's best guess: play the moment before you rely on it. Quiet sounds under talking or music can be "
          "missed, so a missing name does not prove the sound is absent. child, woman or man is read from the pitch: a low "
          "or growling woman can read as a man, and music under a line bends it unless you give the separate tracks or "
          "ask to listen under the talking. EARS cannot tell if a voice is good or spooky, or if a scare is scary.")


def track_names(tracks: dict) -> tuple[dict, str]:
    """{plain lower-case name: path}, and which of them is the talking alone."""
    if not isinstance(tracks, dict):
        raise ValueError('tracks must look like {"voice": "path", "music": "path", "sfx": "path"}')
    named_ = {voices.clean_name(str(k)).lower(): v for k, v in tracks.items() if v}
    voice = next((k for k in named_ if k in VOICE_TRACK), None)
    if voice is None or len(named_) < 2:
        raise ValueError('give the talking alone as "voice" and at least one more track, such as "music" or "sfx"')
    return named_, voice


def load_tracks(tracks: dict, t: Path, mix: np.ndarray, n: int) -> tuple[dict, dict, str]:
    """Separate tracks at 16 kHz, checked against the file they should belong to.

    Returns what hearing.rate() needs, the samples by name, and the name of the voice track."""
    paths, voice = track_names(tracks)
    got = {}
    for i, (name, path) in enumerate(paths.items()):
        y = sf.read(_wav(config.safe_path(path), t / f"track16_{i}.wav", 16000), dtype="float32")[0]
        got[name] = np.pad(y[:n], (0, max(0, n - len(y))))
    under = {k: y for k, y in got.items() if k != voice}
    bed = np.sum(list(under.values()), axis=0)
    like = hearing.matches(hearing.band_power(got[voice] + bed), mix)
    if like < 0.7:
        raise ValueError(f"these tracks do not seem to belong to this file (they match it {like:.2f} of 1)")
    return ({"voice": hearing.band_power(got[voice]), "bed": hearing.band_power(bed), "exact": True,
             "parts": {k: hearing.band_power(y) for k, y in under.items()}}, got, voice)


def rate_lines(lines: list[dict], whole: np.ndarray, t: Path, *, tracks=None, split=None, off=0.0, skipped=None,
               powers=None) -> None:
    """Rate how well every line can be heard. Cover is exact with separate tracks, estimated with a Demucs split."""
    for l in lines:
        ps = [w["p"] for w in l["_w"] if "p" in w]
        l["word_confidence"] = round(float(np.mean(ps)), 2) if ps else None
        if any("nsp" in w for w in l["_w"]):
            l["heard_on"] = "second listen" if l["_w"][0].get("second") else "first listen"
    mix, kw = hearing.band_power(whole), powers or {}
    try:
        if powers:
            pass
        elif tracks:
            kw = load_tracks(tracks, t, mix, len(whole))[0]
        elif split:
            kw = {"voice": hearing.band_power(sf.read(_wav(split["vocals"], t / "v16.wav", 16000), dtype="float32")[0]),
                  "bed": hearing.band_power(sf.read(_wav(split["music"], t / "u16.wav", 16000), dtype="float32")[0]),
                  "shift": off}
    except Exception as e:
        if skipped is not None:
            skipped.append(f"how much covers each line: {e}")
    hearing.rate(lines, mix, **kw)


def alike(a: str, b: str) -> float:
    """How much two pieces of writing are the same words (0 to 1)."""
    x, y = speech.words_of(a), speech.words_of(b)
    return difflib.SequenceMatcher(None, "".join(x), "".join(y)).ratio() if x and y else 0.0


def voice_alone(samples: np.ndarray, t: Path, language=None, model=None) -> list[dict]:
    """The words of the voice track on its own, with nothing under it."""
    work = t / "voice"
    work.mkdir(exist_ok=True)
    sf.write(work / "voice16.wav", samples, 16000, subtype="PCM_16")
    return lines_of(speech.steady(work / "voice16.wav", samples, work, 0.0, None, language, model))


def only_unsure(l: dict) -> bool:
    """Is a line flagged for nothing but the word-writer's doubt, with the separate tracks showing it is free?"""
    over, q = l.get("over_bed_db"), l.get("quieter_than_others_db")
    return (l.get("hearing") == "hard to hear" and l.get("cover_from") == "separate tracks" and over is not None
            and over >= hearing.AIM and (q is None or q < hearing.QUIET))


def settle_doubts(lines: list[dict], alone: list[dict]) -> None:
    """A free, loud line that the word-writer doubts just as much on the voice track alone is not the mix's fault."""
    for l in lines:
        if not only_unsure(l):
            continue
        words = [w for v in alone for w in v.get("_w", []) if w["start"] < l["end"] and w["end"] > l["start"]]
        ps = [w["p"] for w in words if "p" in w]
        if ps and float(np.mean(ps)) < 0.6 and alike(" ".join(w["w"] for w in words), l["text"]) >= 0.75:
            l.update(hearing="clear", fix=None,
                     why="the writer is unsure of these words even on the voice track alone, so the mix does not "
                         "hide them")


def known_voice_kinds(lines: list[dict], refs: dict[str, str] | None = None) -> None:
    """With known voices, a voice has one kind: the one most of its well-matched longer lines show (or, with none, the
    pitch of the recording that was given). Every line that matches that voice takes it, so a narrator who asks a short
    question is not turned into a woman, and one word from a known voice is no longer "too short to tell"."""
    seen: dict[str, list[str]] = {}
    for l in lines:
        if l.get("speaker_sure") == "likely" and l.get("voice") in ("child", "woman", "man"):
            seen.setdefault(l["speaker"], []).append(l["voice"])
    usual = {n: max(sorted(set(v)), key=v.count) for n, v in seen.items()}
    for l in lines:
        name = l.get("speaker")
        lead = l.get("match_lead")
        if name in (None, "someone else") or not (l.get("speaker_sure") == "likely" or (
                l.get("match", 0) >= KNOWN_MATCH and (lead is None or lead >= KNOWN_LEAD))):
            continue
        if name not in usual and refs and name in refs:
            try:
                hz = pitch(voices.load16(refs[name])[:60 * 16000], 16000)
                usual[name] = speaker({}, hz)["voice"] if hz and hz <= WILD_HZ else None
            except Exception:
                usual[name] = None
        if usual.get(name) and usual[name] != "unknown":
            l.update(voice=usual[name], sure="likely", voice_from="known voice")


def listen(media_path, *, start=None, end=None, use_whisper=True, under_speech=False, language=None, whisper_model=None,
           known_voices: dict[str, str] | None = None, transcript=None, tracks: dict[str, str] | None = None,
           progress=lambda a, b, m: None) -> dict:
    """Listen to a video or audio file (or the part from start to end). Writes nothing beside it."""
    src, off = _open(media_path, start, end)
    skipped: list[str] = []
    with tempfile.TemporaryDirectory(prefix="ears_listen_") as tmp:
        t = Path(tmp)
        whole, sr = sf.read(_wav(src, t / "all16.wav", 16000), dtype="float32")  # the words need the whole file
        stop = min(len(whole) / sr, float(end)) if end else len(whole) / sr
        if off >= stop:
            raise ValueError(f"start ({off:g} s) is at or after the end of the sound ({len(whole) / sr:.1f} s).")
        wav = t / "a16.wav"
        sf.write(wav, whole[int(off * sr):int(stop * sr)], sr, subtype="PCM_16")

        def sounds() -> dict:  # runs beside the word-writing: this on the graphics card, that on the processor
            out = {"split": None, "quiet": None, "score": None, "error": None, "notes": []}
            if under_speech:
                try:
                    out["split"] = _split(src, t, start, end)
                    out["quiet"] = _wav(out["split"]["music"], t / "novoice48.wav", 48000)
                except Exception as e:
                    out["notes"].append(f"listening under the talking: {e}")
            try:
                flat = [p for ps in PHRASES.values() for p in ps]
                out["score"] = finder_scores(out["quiet"] or _wav(src, t / "a48.wav", 48000, start, end), flat, t)
            except Exception as e:  # no finder: the tagger alone still gives a coarse answer
                out["error"] = e
            return out

        with ThreadPoolExecutor(max_workers=1) as pool:
            later = pool.submit(sounds)
            every: list[dict] = []
            if use_whisper or transcript:
                progress(1, 5, "Writing down what is said")
                try:
                    if transcript:  # words somebody already wrote down, timed from the start of the part
                        every = lines_of(transcript)
                        for l in every:
                            l["_w"] = [{**w, "start": w["start"] + off, "end": w["end"] + off} for w in l["_w"]]
                            l["start"], l["end"] = l["start"] + off, l["end"] + off
                    else:
                        every = lines_of(speech.steady(t / "all16.wav", whole, t, off, stop, language, whisper_model))
                except Exception as e:
                    skipped.append(f"words and speakers: {e}")
            lines = [l for l in every if l["end"] > off and l["start"] < stop]
            progress(2, 5, "Naming the sounds")
            extra = []
            if lines:
                (t / "spans.json").write_text(json.dumps(
                    [[round(max(0.0, l["start"] - off), 3), round(max(max(0.0, l["start"] - off) + 0.05,
                                                                      min(stop, l["end"]) - off), 3)] for l in lines]))
                extra = ["--spans", t / "spans.json"]
            _job("tag", wav, t / "tags.json", *extra)
            raw = json.loads((t / "tags.json").read_text(encoding="utf-8"))
            got = later.result()
        skipped += got["notes"]
        # Music under a line bends the pitch reading (a 130 Hz voice can read 190 Hz over music), so the pitch is
        # taken from the talking alone when there is one: the voice track, or the voice Demucs pulled out.
        powers, clean, shift = None, None, 0.0
        if tracks:
            try:
                powers, by_name, voice_name = load_tracks(tracks, t, hearing.band_power(whole), len(whole))
                clean = by_name[voice_name]
            except Exception as e:
                skipped.append(f"the separate tracks were not used: {e}")
        if clean is None and got["split"]:
            try:
                clean, shift = sf.read(_wav(got["split"]["vocals"], t / "v16.wav", 16000), dtype="float32")[0], off
            except Exception as e:
                skipped.append(f"voice pitch from the talking alone: {e}")
        for l, sp in zip(lines, raw.get("spans", [])):
            hz = None
            if clean is not None:
                hz = pitch(clean[max(0, int((l["start"] - shift) * sr)):max(0, int((l["end"] - shift) * sr))], sr)
            if hz is None:
                hz = pitch(whole[int(l["start"] * sr):int(l["end"] * sr)], sr)
            l["pitch_hz"] = hz if hz is None or hz <= WILD_HZ else None
            l.update(voice_kind(sp["tags"], l["pitch_hz"], l["end"] - l["start"], len(l["text"].split())))
        tagged = raw["short"]
        quiet = got["quiet"]
        if quiet:
            progress(3, 5, "Listening under the talking")
            try:
                _job("tag", _wav(quiet, t / "nv16.wav", 16000), t / "tags2.json")
                tagged = tagged + json.loads((t / "tags2.json").read_text(encoding="utf-8"))["short"]
            except Exception as e:
                skipped.append(f"listening under the talking: {e}")
        progress(4, 5, "Finding when each sound happens")
        heard, all_through = [], []
        if got["error"] is None:
            i = 0
            for name, ps in PHRASES.items():
                row = got["score"][i:i + len(ps)].mean(0)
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
            heard = unnamed(pick(heard))
        else:
            skipped.append(f"exact times (finder): {got['error']}")
            heard = [{"start": e["start"], "end": e["end"], "at": e["peak_at"], "sound": e["sound"], "agree": e["score"],
                      "sure": e["sure"], "or": [], "could_be": []} for e in timeline(raw["short"]) if e["sound"] != "speech"]
        if every:
            rate_lines(every, whole, t, powers=powers, split=got["split"], off=off, skipped=skipped)
            if powers and any(only_unsure(l) for l in lines):
                try:
                    settle_doubts(lines, voice_alone(clean, t, language, whisper_model))
                except Exception as e:
                    skipped.append(f"checking doubtful lines on the voice track alone: {e}")
        who = []
        if known_voices and lines:
            who = voices.label_lines(lines, whole, voices.enroll(known_voices))
            known_voice_kinds(lines, {voices.clean_name(n): f for n, f in known_voices.items()})
    for e in heard:
        e.update({k: round(e[k] + off, 2) for k in ("start", "end", "at") if k in e})
        e["under_speech"] = any(l["start"] < e["at"] < l["end"] for l in lines)
    lines = [{k: (round(v, 2) if k in ("start", "end") else v) for k, v in l.items() if not k.startswith("_")}
             for l in lines]
    warnings = [{k: l.get(k) for k in ("start", "end", "text", "hearing", "why", "fix")}
                for l in lines if l.get("hearing", "clear") != "clear"]
    progress(5, 5, "Done")
    return {"media": str(src), "from_s": off, "duration_s": raw["duration"],
            "summary": tell(heard, all_through, lines), "warnings": warnings, "all_through": all_through, "heard": heard,
            "lines": lines, "speakers": who, "talking_removed": quiet is not None, "skipped": skipped,
            "device": raw["device"], "label": "AI_INFERRED", "limits": LIMITS}


def tell(heard, all_through, lines) -> str:
    """The answer in one plain paragraph. Lines that are hard to hear come first: that is what needs fixing."""
    said = []
    for l in lines:
        if l.get("hearing", "clear") != "clear":
            said.append(f"{l['hearing'].capitalize()}: \"{l['text']}\" at {clock(l['start'])} ({l.get('why') or 'see the line'}"
                        + (f"; {l['fix']}" if l.get("fix") else "") + ")")
    if all_through:
        said.append("All through: " + ", ".join(a["sound"] for a in all_through))
    count: dict[str, list] = {}
    for e in heard:
        if e["sure"] != "maybe":
            count.setdefault(e["sound"], []).append(e["at"])
    if count:
        said.append("Heard: " + ", ".join(
            f"{n} at " + ", ".join(clock(v) for v in ts[:4]) + (f" and {len(ts) - 4} more" if len(ts) > 4 else "")
            for n, ts in sorted(count.items(), key=lambda q: -len(q[1]))))
    unsure = [e for e in heard if e["sure"] == "maybe"]
    if unsure:
        guess = list(dict.fromkeys(g for e in sorted(unsure, key=lambda e: e.get("peak", 0), reverse=True)
                                   for g in (e.get("could_be") or [e["sound"]])[:1]))[:3]
        said.append(f"{len(unsure)} more sound{'s' if len(unsure) > 1 else ''} EARS could not name for sure"
                    + (f" (could be: {', '.join(guess)})" if guess else ""))
    kinds: dict[str, list[int]] = {}
    for l in lines:
        n = kinds.setdefault(l.get("voice", "unknown"), [0, 0])
        n[0] += 1
        n[1] += l.get("sure") == "guess" and l.get("voice") in ("child", "woman", "man")
    if kinds:
        said.append("Talking: " + ", ".join(
            f"{k} ({n} line{'s' if n > 1 else ''}"
            + (", a guess" if g == n else f", {g} of them a guess" if g else "") + ")" for k, (n, g) in kinds.items()))
    return ". ".join(said) + "." if said else "Nothing was recognised."
