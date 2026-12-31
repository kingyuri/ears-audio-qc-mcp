"""The checklist check, and the before and after check.

Checklist: you say which sounds and spoken lines a video needs, with the times if you know them. For each one the
answer is one of:

    heard clearly        EARS hears it in the film.
    there, loud enough   measured, not guessed: it is there and comes through. Either the separate tracks show it
                         (EARS's finder just could not pick it out of the full mix), or you gave the recording
                         itself and EARS found that file standing clear in the film (sounds only).
    there                you gave the recording and EARS found that file in the film, with other sounds about as
                         loud as it. The film alone cannot show how well it comes through; the tracks can.
    there but covered    something else is louder there: music, effects or talking.
    there but quiet      a spoken line that is much quieter than the other lines.
    there but unclear    something is there, but EARS cannot make out the words, or cannot tell if it is that sound
                         (it does not recognise it, or a look-alike fits even better).
    missing              the separate tracks show that nothing new sounds there, or nobody says the line.
    not heard            EARS did not hear it, and without the separate tracks it cannot tell missing from covered.

Only the separate tracks can prove that something is covered or missing, so give them when you have them. Every
answer comes with the reason and a plain fix.

A sound need can come with the recording you used: {"sound": "a hen clucks", "recording": "hen.wav", "at": 13.6}.
EARS then looks for that exact file in the film (see match.py) instead of asking a model what it hears. Give
"pitch" (semitones) if the recording went in higher or lower, and "part" ([from, to] in seconds of the file) if only
a piece of it went in.

Before and after: two versions of one video. What got better, what got worse.

Neither check can say whether a sound or a line is good. They say whether it can be heard.
"""
from __future__ import annotations

import difflib
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config, hearing, listen, match, measure, speech

STATUS = ("heard clearly", "there, loud enough", "there", "there but covered", "there but quiet", "there but unclear",
          "missing", "not heard")
RANK = {"heard clearly": 3, "there, loud enough": 3, "there": 2.5, "there but covered": 2, "there but quiet": 2,
        "there but unclear": 2, "not heard": 1, "missing": 0}
PROBLEM = 2         # a status ranked this or lower needs a fix; "there" is no problem, just less than "loud enough"
HEARING = {"clear": 2, "hard to hear": 1, "buried": 0}
NEAR_S = 3.0        # a line may start this many seconds before or after the time you gave
SOUND_PAD = 0.5     # a sound may be found this close to the time you gave
SOUND_LEN = 1.0     # how long a sound is taken to last when you give no end
MUSIC = ("music", "score", "song", "soundtrack")
ALONE_LEAD = -2.0   # in a track heard alone, at the time you gave, another name may fit up to this much better
SURE_LEAD = 1.0     # with no time given, the sound must be this far ahead of every other name
FAINT = -6.0        # dB: this far under everything else in its own pitch range, whatever sounds there cannot be heard
STEP = 60 * 1920    # the finder hears in windows that start every 2.4 s: tracks are lined up on that
NEEDS_TRACKS = "give the separate tracks so EARS can tell missing from covered, or check it by ear"


# ---------------------------------------------------------------- what is needed
def read_needs(needs) -> list[dict]:
    """[{"sound": "a door creak", "at": 12.5}, {"line": "Please close the door", "at": 20, "until": 22}, ...] -> one row
    per needed moment. "at" may be a list of times. A bare string is a sound. A sound may come with the "recording"
    you used, the "pitch" it was given and the "part" of the file that went in: then that file is looked for, and
    "sound" may be left out."""
    if not isinstance(needs, (list, tuple)) or not needs:
        raise ValueError('Give a list of needs, for example [{"sound": "a door creak", "at": 12.5}, '
                         '{"line": "Please close the door"}].')
    out = []
    for n in needs:
        n = {"sound": n} if isinstance(n, str) else n
        if not isinstance(n, dict):
            raise ValueError(f"A need must look like {{\"sound\": \"...\"}} or {{\"line\": \"...\"}}, not {n!r}.")
        kind = "line" if n.get("line") else "sound"
        rec = n.get("recording")
        if rec and kind == "line":
            raise ValueError('A "recording" goes with a "sound", not with a "line".')
        part = match.read_part(n.get("part")) if rec else None
        what = re.sub(r"\s+", " ", str(n.get(kind) or "")).strip()[:300 if kind == "line" else 60]
        named = bool(what)  # a name EARS can also listen for, if the recording itself is not found
        what = what or (Path(str(rec)).stem[:60] if rec else "")
        if not what:
            raise ValueError('Every need has a "sound", a "line" or a "recording".')
        if kind == "line" and not speech.words_of(what):
            raise ValueError(f'The line "{what}" has no words in it.')
        ats = n.get("at")
        ats = [None] if ats is None else list(ats) if isinstance(ats, (list, tuple)) else [ats]
        for at in ats or [None]:
            at = None if at is None else float(at)
            until = float(n["until"]) if n.get("until") is not None and len(ats) == 1 and at is not None else None
            if at is not None and at < 0 or (until is not None and until <= at):
                raise ValueError(f'"{what}": "at" must be 0 or more, and "until" must come after it.')
            out.append({"need": kind, "what": what, "at": at, "until": until})
            if rec:
                out[-1].update(recording=str(rec), pitch=list(match.read_pitch(n.get("pitch"))), _named=named,
                               **({"part": list(part)} if part else {}))
    if len(out) > 200 or len({i["what"] for i in out if i["need"] == "sound" and i.get("_named", True)}) > 50:
        raise ValueError("That is too much for one check: at most 200 needs, with at most 50 different sounds.")
    if len({(i["recording"], tuple(i.get("part", ()))) for i in out if i.get("recording")}) > match.MOST:
        raise ValueError(f"That is too much for one check: at most {match.MOST} different recordings (each part of a "
                         "file counts as one).")
    return out


# ---------------------------------------------------------------- spoken lines
def _same_word(a: str, b: str) -> bool:
    return a == b or (min(len(a), len(b)) >= 4 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8)


def _plain_words(text: str) -> list[str]:
    """The words of a line for comparing: lower case, no marks, digits said as words ("400" = "four hundred")."""
    text = re.sub(r"(?<=\d)\s*,\s*(?=\d{3}(?!\d))", "", text)  # 12,500 and 12 ,500 are one number
    out: list[str] = []
    for w in speech.words_of(text):
        out += speech.say_number(int(w)) if w.isdigit() and len(w) <= 9 else [w]
    return out


def _spoken(lines: list[dict]) -> list[tuple]:
    """Every heard word with its time: (word, start, end, line number, as written). Lines from an earlier listen carry
    no word times, so their words are spread evenly over the line."""
    out = []
    for n, l in enumerate(lines):
        raw = [(w["w"], w["start"], w["end"]) for w in l["_w"]] if l.get("_w") else None
        if raw is None:
            ws = l["text"].split()
            step = (l["end"] - l["start"]) / max(1, len(ws))
            raw = [(w, l["start"] + j * step, l["start"] + (j + 1) * step) for j, w in enumerate(ws)]
        j = 0
        while j < len(raw):
            w, a, b = raw[j]
            while (j + 1 < len(raw) and re.fullmatch(r"\D*\d{1,3}", w.strip())
                   and re.fullmatch(r",\s*\d{3}\D*", raw[j + 1][0].strip())):  # "40" then ",006" is one number
                w, b, j = w.strip() + raw[j + 1][0].strip(), raw[j + 1][2], j + 1
            out += [(x, a, b, n, w) for x in _plain_words(w)]
            j += 1
    return out


def _drop_and(ws: list[str]) -> list[str]:
    """"three hundred and five" is "three hundred five": the word "and" never decides whether a line was said."""
    kept = [w for w in ws if w != "and"]
    return kept if len(kept) >= 2 else ws


def find_line(text: str, lines: list[dict], at: float | None = None, until: float | None = None) -> dict | None:
    """Where is this line said? The words are looked for in the stream of heard words, wherever the word-writer cut its
    lines. Returns the share of the words that was heard, the time, the words as heard, and the lines they sit in."""
    want = _drop_and(_plain_words(text))
    heard = [h for h in _spoken(lines) if h[0] != "and" or len(want) < 2]
    n = len(want)
    if not n or not heard:
        return None
    squeezed = "".join(want)
    best = None
    for i in range(len(heard)):
        win = heard[i:i + n + max(2, n // 2)]
        if n > 4 and not any(_same_word(w, win[0][0]) for w in want):
            continue
        # longest run of the wanted words in order, and the shortest stretch of heard words that holds it
        row = [0] * (len(win) + 1)
        for w in want:
            prev = 0
            for j, h in enumerate(win, 1):
                prev, row[j] = row[j], prev + 1 if _same_word(w, h[0]) else max(row[j], row[j - 1])
        got = row[-1]
        used = next(j for j in range(1, len(win) + 1) if row[j] == got)
        share, tight = got / n, got / used
        if n <= 4:  # short lines: "is any one there" heard as "is anyone there" is the same line
            for k in range(1, n + 2):  # two words may come back as one
                if k <= len(win):
                    r = difflib.SequenceMatcher(None, squeezed, "".join(h[0] for h in win[:k])).ratio()
                    if r >= 0.8 and r > share:
                        share, tight, used = r, 1.0, k
        if share < (0.8 if n <= 3 else 0.65) or tight < 0.5 or (n <= 3 and used > n + 1):
            continue
        a, b = win[0][1], win[used - 1][2]
        if at is not None and not (a - NEAR_S <= (at if until is None else until) and b + NEAR_S >= at):
            continue
        key = (round(share, 3), round(tight, 3), -abs(a - at) if at is not None else 0.0)
        if best is None or key > best[0]:
            best = (key, i, used, share)
    if best is None:
        return None
    _, i, used, share = best
    span = heard[i:i + used]
    said = []
    for h in span:
        if not said or said[-1] is not h[4]:
            said.append(h[4])
    return {"share": share, "start": span[0][1], "end": span[-1][2], "heard_as": " ".join(w.strip() for w in said),
            "lines": [lines[k] for k in dict.fromkeys(h[3] for h in span)]}


def _said_near(lines: list[dict], at: float, until: float | None) -> str:
    """The words heard at about that time."""
    a, b = at - 0.3, (at + 1.5 if until is None else until) + 0.3
    said = []
    for h in _spoken(lines):
        if h[1] < b and h[2] > a and (not said or said[-1] is not h[4]):
            said.append(h[4])
    return " ".join(w.strip() for w in said)


def _line_from_listening(item: dict, hit: dict) -> dict:
    """A needed line that EARS heard in the film: its status comes from how well that line can be heard."""
    worst = min(hit["lines"], key=lambda l: HEARING.get(l.get("hearing", "clear"), 2))
    h = worst.get("hearing", "clear")
    over, q = worst.get("over_bed_db"), worst.get("quieter_than_others_db")
    exact = worst.get("cover_from") == "separate tracks"
    if h == "clear":
        status = "heard clearly" if hit["share"] >= 0.8 else "there but unclear"
        why = worst.get("why") or ""
        fix = None
        if status == "there but unclear":
            why = "EARS heard other words than the ones you gave" + (f"; {why}" if why else "")
            fix = "check it by ear; if the words are right, use a clearer recording of this line"
    else:
        covered = over is not None and over < hearing.CLOSE - (0.0 if exact else hearing.ESTIMATE_SLACK)
        status = ("there but covered" if covered else "there but quiet" if q is not None and q >= hearing.QUIET
                  else "there but unclear")
        why, fix = worst.get("why") or "", worst.get("fix")
    return {**item, "status": status, "why": why, "fix": fix, "heard_at": round(hit["start"], 2),
            "heard_until": round(hit["end"], 2), "heard_as": hit["heard_as"],
            "numbers": {k: worst.get(k) for k in ("quieter_than_others_db", "over_bed_db", "covered_by", "cover_from",
                                                  "word_confidence", "heard_on") if worst.get(k) is not None}}


def _line_from_voice_track(item: dict, hit: dict, lines: list[dict], mix: np.ndarray, powers: dict) -> dict:
    """A line EARS could not hear in the film, but that is said in the voice track: what hides it?"""
    every = [dict(l) for l in lines] + [{"start": hit["start"], "end": hit["end"], "text": hit["heard_as"]}]
    hearing.rate(every, mix, **powers)
    g = every[-1]
    q, over, by = g.get("quieter_than_others_db"), g.get("over_bed_db"), g.get("covered_by") or "music and effects"
    out = {**item, "heard_at": round(hit["start"], 2), "heard_until": round(hit["end"], 2), "heard_as": hit["heard_as"],
           "numbers": {k: g.get(k) for k in ("quieter_than_others_db", "over_bed_db", "covered_by", "cover_from")
                       if g.get(k) is not None}}
    said = "EARS can make out the words in the voice track alone, but not in the film: "
    if over is not None and over < hearing.CLOSE:
        n = max(1, int(round(hearing.AIM - over)))
        return {**out, "status": "there but covered", "fix": f"raise this line about {n} dB, or lower the {by} here by the same",
                "why": said + (f"the {by} is louder than the voice here (the voice is {abs(over):.0f} dB under it)" if over < 0
                               else f"the {by} is almost as loud as the voice here (the voice is only {over:.0f} dB over it)")}
    if q is not None and q >= hearing.QUIET:
        return {**out, "status": "there but quiet", "fix": f"raise this line about {max(1, int(round(q - hearing.AIM)))} dB",
                "why": said + f"the line is about {q:.0f} dB quieter than the other lines"}
    return {**out, "status": "there but unclear", "fix": "check it by ear; raising this line a little may help",
            "why": said + ("it is not covered" + (f" (the voice is {over:.0f} dB over the {by})" if over is not None else "")
                           + " and not much quieter than the other lines, so EARS cannot say why")}


def _settle_on_voice(item: dict, lines: list[dict], alone: list[dict], mix: np.ndarray, powers: dict) -> dict:
    """A doubtful line, asked again of the voice track alone. When nothing covers it and it is not quiet, and the doubt
    is the same with nothing under it, the mix is not what causes it."""
    at = item.get("heard_at", item["at"])
    until = item.get("heard_until", item["until"])
    if at is None:
        return item
    end = at + 1.5 if until is None else until
    every = [dict(l) for l in lines] + [{"start": at, "end": end, "text": item["what"]}]
    hearing.rate(every, mix, **powers)
    over, q = every[-1].get("over_bed_db"), every[-1].get("quieter_than_others_db")
    if over is None or over < hearing.AIM or (q is not None and q >= hearing.QUIET):
        return item
    said, clean = _said_near(lines, at, until), _said_near(alone, at, until)
    in_voice = find_line(item["what"], alone, at, until)
    in_film = find_line(item["what"], lines, at, until)
    if in_voice and in_voice["share"] >= 0.8 and not (in_film and in_film["share"] >= 0.8):
        how = "EARS writes your words from the voice track alone"
    elif said and clean and listen.alike(said, clean) >= 0.75 and listen.alike(item["what"], clean) >= 0.5:
        how = (f"EARS writes it the same way from the voice track alone (\"{clean}\"); check once that the take "
               "says your words")
    else:
        return item
    return {**item, "status": "there, loud enough", "fix": None,
            "why": f"{how}, and in the film nothing covers it (the voice is {over:.0f} dB over the rest) and it is not "
                   "quiet, so the doubt is the word-writer's, not the mix's"}


def _line_not_found(item: dict, lines: list[dict], voice_lines: list[dict] | None, powers: dict | None) -> dict:
    """The words were not heard, in the film or in the voice track. "Missing" is only said when that can be shown."""
    at, until = item["at"], item["until"]
    words = len(_plain_words(item["what"]))
    if at is not None:
        said = _said_near(lines, at, until) or (_said_near(voice_lines, at, until) if voice_lines else "")
        if said:
            want, have = _plain_words(item["what"]), _plain_words(said)
            alike = max(sum(any(_same_word(w, h) for h in have) for w in want) / max(1, len(want)),
                        difflib.SequenceMatcher(None, "".join(want), "".join(have)).ratio())
            if alike >= 0.5 or words <= 2:  # one or two words are easy to mishear: that never proves a line is missing
                return {**item, "status": "there but unclear", "heard_as": said,
                        "fix": "check it by ear; if the line is right, EARS misheard it, and a clearer recording would help",
                        "why": "at that time EARS heard " + ("words that are only partly the same" if alike >= 0.5 else
                                                              "other words, and a line this short is easy to mishear")
                               + f": \"{said}\""}
            return {**item, "status": "missing", "heard_as": said, "fix": "add the line, or check the time and the words",
                    "why": f"it is not said{_when(item)}: EARS heard other words there, \"{said}\""}
        if powers is None:
            return {**item, "status": "not heard", "fix": NEEDS_TRACKS,
                    "why": f"EARS did not hear any words{_when(item)}. The line is either missing or covered"}
        level = hearing.loud_half(powers["voice"], at, at + 1.5 if until is None else until)
        if level is None or level < hearing.SILENT_DB:
            return {**item, "status": "missing", "fix": "add the line, or check the time",
                    "why": f"nobody speaks{_when(item)}: the voice track is silent there"}
        return {**item, "status": "there but unclear", "fix": "check it by ear; a clearer recording of this line would help",
                "why": f"a voice sounds{_when(item)} in the voice track, but EARS cannot make out any words, even alone"}
    if powers is None:
        return {**item, "status": "not heard", "fix": NEEDS_TRACKS,
                "why": "EARS did not hear these words anywhere in the film. The line is either missing or covered"}
    if words >= 4:
        return {**item, "status": "missing", "fix": "add the line, or check the words",
                "why": "EARS did not find these words anywhere, not in the film and not in the voice track alone"}
    return {**item, "status": "not heard", "fix": "give the time it should be at, or check it by ear",
            "why": "EARS did not find these words anywhere, not in the film and not in the voice track alone. A line this "
                   "short is easy to mishear, so that does not prove it is missing"}


def film_only(lines: list[dict]) -> list[dict]:
    """The same lines, judged without what only separate tracks can show (how much covers each line)."""
    out = [{k: v for k, v in l.items() if k not in ("over_bed_db", "covered_share", "covered_by", "cover_from")}
           for l in lines]
    for l in out:
        hearing.judge(l)
    return out


# ---------------------------------------------------------------- sounds
def _touches(h: dict, at: float, until: float | None) -> bool:
    return h["start"] - SOUND_PAD <= (at + SOUND_LEN if until is None else until) and h["end"] + SOUND_PAD >= at


def _when(item: dict) -> str:
    return "" if item["at"] is None else f" at {listen.clock(item['at'])}"


def _heard_in_mix(item: dict, q: dict) -> dict | None:
    """The finder's answer for the film itself. With a time, a match at that time counts. Without one, the match must
    be well ahead of every other name: anywhere in a whole film, some moment always sounds a little like anything."""
    if item["at"] is None:
        if q["all_through"]:
            return {**item, "status": "heard clearly", "why": "heard all through the film", "fix": None,
                    "recognised": "in the film"}
        hits = [h for h in q["times"] if h["lead"] >= SURE_LEAD]
        if hits:
            return {**item, "status": "heard clearly", "fix": None, "heard_at": hits[0]["at"], "recognised": "in the film",
                    "why": "EARS hears it at " + ", ".join(listen.clock(h["at"]) for h in hits[:6])
                           + (" and more" if len(hits) > 6 else ""), "times": [h["at"] for h in hits[:20]]}
        return None
    hits = [h for h in q["times"] if _touches(h, item["at"], item["until"])]
    if q["all_through"] and not hits:
        return {**item, "status": "heard clearly", "why": "heard all through the film", "fix": None,
                "recognised": "in the film"}
    if not hits:
        return None
    h = max(hits, key=lambda h: h["peak"])
    return {**item, "status": "heard clearly", "why": f"EARS hears it at {listen.clock(h['at'])} ({h['sure']})", "fix": None,
            "heard_at": h["at"], "sure": h["sure"], "recognised": "in the film"}


def _not_heard(item: dict, q: dict, tracks_given: bool, faint: str | None = None) -> dict:
    """No proof either way: say what little is known, and how to find out."""
    timed = item["at"] is not None
    near = [h for h in q["times"] + q["maybe_times"] if not timed or _touches(h, item["at"], item["until"])]
    why = "EARS did not hear it" + (_when(item) if timed else " for sure anywhere in the film")
    if near:
        h = max(near, key=lambda h: h["peak"])
        why += (f". A moment at {listen.clock(h['at'])} sounds like it, but "
                + (f"more like {h['sounds_more_like'][0]}" if h["sounds_more_like"] else
                   "other sounds fit almost as well" if h["peak"] >= listen.FIND_LIKELY else "the match is weak"))
    if faint:
        return {**item, "status": "not heard",
                "fix": "add the sound, or check the time; if that faint sound is it, raise it by 12 dB or more",
                "why": why + f". {faint}: the sound is missing, or far too quiet to hear"}
    if not tracks_given:
        if timed and near and h["peak"] >= listen.FITS_WELL and h["sounds_more_like"]:
            # not a weak match: something there fits well, and only a look-alike keeps it from counting
            return {**item, "status": "there but unclear", "heard_at": h["at"], "recognised": "no",
                    "fix": "check it by ear; with the separate tracks EARS could measure it",
                    "why": f"something at {listen.clock(h['at'])} fits it well, but fits {h['sounds_more_like'][0]} even better: "
                           f"EARS cannot tell if it is \"{item['what']}\" or a look-alike"}
        return {**item, "status": "not heard", "fix": NEEDS_TRACKS,
                "why": why + ". It is either missing or covered by talking or music"}
    if not timed:
        return {**item, "status": "not heard", "fix": "give the time it should be at, or check it by ear",
                "why": why + ". Give the time it should be at, and EARS can measure in the separate tracks whether "
                             "something sounds there"}
    return {**item, "status": "not heard", "fix": "check the time, and check it by ear",
            "why": why + ". In the separate tracks nothing new stands out at that time either, and EARS does not recognise it "
                         "there in any track alone: it is missing, or too soft to tell from the sounds around it"}


def _part(path, a: float, b: float) -> np.ndarray:
    """Samples of a 48 kHz WAV from second a to second b (zeros where the file has ended)."""
    with sf.SoundFile(str(path)) as f:
        i, n = max(0, int(a * f.samplerate)), max(0, int((b - max(0.0, a)) * f.samplerate))
        f.seek(min(i, f.frames))
        y = f.read(n, dtype="float32")
    return np.pad(y, (0, n - len(y)))


def _alone_scores(paths: dict[str, Path], sounds: list[str], t: Path) -> dict[str, dict]:
    """The finder on every track heard alone, in one run: {track: {sound: its answer}}."""
    work = t / "alone"
    work.mkdir(exist_ok=True)
    spans, at = {}, 0
    with sf.SoundFile(str(work / "all.wav"), "w", 48000, 1, "PCM_16") as out:
        for name, path in paths.items():
            y = sf.read(str(path), dtype="float32")[0]
            room = -(-(len(y) + 3 * 48000) // STEP) * STEP  # a pause after each track, lined up on the finder's windows
            out.write(np.pad(y, (0, room - len(y))))
            m = len(y) // 1920  # where the track is not silent, at the finder's 25 frames a second
            live = hearing.db((y[:m * 1920].astype(np.float64).reshape(m, 1920) ** 2).mean(1)) > hearing.SILENT_DB
            spans[name], at = (at // 1920, live), at + room
    x, text = listen._finder(work / "all.wav", sounds + [p for ps in {**listen.PHRASES, **listen.VOICES}.values() for p in ps],
                             work)
    got = {}
    for name, (i, live) in spans.items():
        part = x[:, i:i + len(live)]
        got[name] = {q["sound"]: q for q in listen.read_scores(part, sounds, text, live=live[:part.shape[1]])}
    return got


def _effects(paths: dict, voice: str) -> list[str]:
    """The tracks a one-off sound can live in: not the talking, and not the music unless there is nothing else."""
    under = [k for k in paths if k != voice]
    return [k for k in under if not any(m in k for m in MUSIC)] or under


def _sound_from_tracks(item: dict, q: dict, alone: dict[str, dict], paths: dict[str, Path], voice: str) -> dict:
    """A sound EARS could not hear in the film. The separate tracks say whether it is there, and what hides it.

    "Recognised alone" needs a good match in one track heard alone, at the time you gave: a peak of 4, standing out
    from the rest of that track, and no other name fitting much better (a row of fast clicks also sounds like a
    clock, so a little better is allowed). Without a time the tracks are not used: in tests, one track heard alone
    "recognised" one in five sounds that were not there."""
    what, at, until = item["what"], item["at"], item["until"]
    under = [k for k in paths if k != voice]
    if at is None:  # anywhere in a whole track some moment always sounds like anything, so without a time: no finding
        return _not_heard(item, q, True)
    end = at + SOUND_LEN if until is None else until
    known = [(h["peak"], k, h) for k in under for h in alone[k][what]["times"] + alone[k][what]["maybe_times"]
             if h["peak"] >= listen.ALONE_LIKELY and h["lead"] >= ALONE_LEAD and _touches(h, at, until)]
    if known:
        _, home, h = max(known, key=lambda c: c[0])
        a, b = max(0.0, h["start"] - 0.1), h["end"] + 0.1
        if min(b, end + SOUND_PAD) - max(a, at - SOUND_PAD) >= 0.2:
            a, b = max(a, at - SOUND_PAD), min(b, end + SOUND_PAD)
    else:
        a, b = max(0.0, at - 0.15), end
        fx = _effects(paths, voice)
        up = {k: hearing.rise(_part(paths[k], a - 4.5, b + 4.5), 48000, min(a, 4.5), min(a, 4.5) + (b - a)) for k in fx}
        there = [k for k in fx if up[k]["rise_db"] >= hearing.RISE and up[k]["level_db"] > hearing.SILENT_DB]
        if not there:
            silent = [k for k in fx if up[k]["level_db"] <= hearing.SILENT_DB]
            if silent and all(k in silent or abs(up[k]["rise_db"]) < 3.0 for k in fx):
                return {**item, "status": "missing", "fix": "add the sound, or check the time",
                        "why": f"no track has a new sound{_when(item)}: the {hearing.plain(silent[0])} track is silent there"
                               + ("" if len(silent) == len(fx) else ", and the other tracks only carry on as before")}
            return _not_heard(item, q, True)
        home = max(there, key=lambda k: up[k]["rise_db"])
    so = hearing.stands_over(_part(paths[home], a, b), {k: _part(paths[k], a, b) for k in paths if k != home}, 48000)
    if so is None:
        return _not_heard(item, q, True)
    over, by, track = so["over_db"], so["by"], hearing.plain(home)
    out = {**item, "heard_at": round(h["at"] if known else a, 2), "recognised": "alone" if known else "no",
           "covered": bool(over < hearing.SOUND_COVERED),
           "numbers": {"over_the_rest_db": round(over, 1), "loudest_other": by, "in_track": home}}
    n = int(round(hearing.SOUND_AIM - over))
    lower = "move it off the talking" if by == "talking" else f"lower the {by} here"
    raise_it = (f"raise it by more than {hearing.SOUND_RAISE[1]} dB, or {lower}" if n > hearing.SOUND_RAISE[1]
                else f"raise it about {max(hearing.SOUND_RAISE[0], n)} dB, or {lower}")
    level = (f"is {abs(over):.0f} dB under" if over < 0 else f"stands only {over:.0f} dB over") + " everything else there"
    if not known:
        if over < FAINT:
            return {**_not_heard(item, q, True, f"The {track} track only has something buried there (in its own pitch "
                                                f"range it is {abs(over):.0f} dB under everything else)"),
                    "numbers": out["numbers"]}
        if over < hearing.SOUND_COVERED:  # covered, but EARS cannot vouch for what it is: the status stays "unclear"
            return {**out, "status": "there but unclear", "fix": f"check it by ear; if it is your sound, {raise_it}",
                    "why": f"something sounds in the {track} track there, and the {by} covers it: in its own pitch range it "
                           f"{level}. EARS cannot tell if it is \"{what}\": it does not recognise it, even alone"}
        return {**out, "status": "there but unclear",
                "fix": "check it by ear; if it does not sound like that to you either, use a clearer recording",
                "why": f"something sounds in the {track} track there, {over:.0f} dB over everything else, so it is not covered. "
                       f"But EARS does not recognise it as \"{what}\", even alone"}
    like = (h.get("sounds_more_like") or [None])[0]
    if over < hearing.SOUND_COVERED:
        return {**out, "status": "there but covered", "fix": raise_it,
                "why": f"EARS recognises it alone in the {track} track, but in the film the {by} covers it: in its own pitch "
                       f"range it {level}"}
    return {**out, "status": "there, loud enough", "fix": None,
            "why": f"EARS recognises it alone in the {track} track"
                   + (f" (there it also sounds like {like} to EARS)" if like else "")
                   + f", and it stands {over:.0f} dB over everything else there. EARS just cannot pick it out of the full mix: "
                     "that is a limit of EARS, not a fault in your mix"}


# ---------------------------------------------------------------- your own recordings
def _from_recording(item: dict, moments: list[dict]) -> dict | None:
    """A needed sound that came with its recording, and EARS found that file: measured, not guessed."""
    at = item["at"]
    near = [m for m in moments if at is None or match.touches(m, at, item["until"])]
    if not near:
        return None
    m = (min(near, key=lambda m: abs(m["at"] - at)) if at is not None else
         max(near, key=lambda m: (RANK[m["status"]], m["likeness"])))
    why, fix = match.say(m)
    if at is None and len(near) > 1:
        why += f". In all it is there {len(near)} times: at " + ", ".join(listen.clock(x["at"]) for x in near[:8])
        why += f" and {len(near) - 8} more" if len(near) > 8 else ""
        bad = [x for x in near if x["status"] == "there but covered"]
        if bad and m["status"] != "there but covered":
            why += ". It is covered at " + ", ".join(listen.clock(x["at"]) for x in bad[:6])
    return {**item, "status": m["status"], "why": why, "fix": fix, "heard_at": m["at"], "recognised": "your recording",
            "covered": m["status"] == "there but covered", "_film": m.get("film_status", m["status"]),
            "numbers": {"over_the_rest_db": m["over_db"], "loudest_other": m["by"], "measured_from": m["measured_from"],
                        "likeness": m["likeness"], "matched": m["matched"], "pitch": m["pitch"],
                        **({"in_track": m["in_track"]} if m.get("in_track") else {})},
            **({"times": [x["at"] for x in near[:20]]} if at is None and len(near) > 1 else {})}


def _elsewhere(item: dict, moments: list[dict]) -> str:
    """"EARS finds it at 0:13.7, not at the time you gave": a wrong time is the usual reason."""
    if item["at"] is None or not moments:
        return ""
    return ("EARS finds your recording at " + ", ".join(listen.clock(m["at"]) for m in moments[:6])
            + ", not at the time you gave")


def _recording_not_found(item: dict, moments: list[dict], info: dict, finder, voice: str | None) -> dict:
    """A recording that EARS did not find (at the time you gave), and that has no name EARS could listen for.

    Not finding a file is no proof that it is missing: even in clean tracks EARS misses about one in eight (very quiet
    layers, low thumps that look like each other). Only silence in the tracks at that time proves it."""
    at, until, name = item["at"], item["until"], item["what"]
    out = {**item, "recognised": "no"}
    other = _elsewhere(item, moments)
    also = f". {other}" if other else ""
    if not finder.tracks:
        return {**out, "status": "not heard", "why": match.not_found(name, False, info, at) + also,
                "fix": ("check the time; " if other else "check the pitch or speed it went in at; ") + NEEDS_TRACKS}
    if at is None:
        return {**out, "status": "not heard", "why": match.not_found(name, True, info),
                "fix": "give the time it should be at, and the pitch if it went in higher or lower; or check it by ear"}
    a, b = max(0.0, at - 0.15), at + SOUND_LEN if until is None else until
    fx = _effects(finder.tracks, voice)
    i, j = max(0, int((a - 4.5) * match.SR)), int((b + 4.5) * match.SR)
    up = {k: hearing.rise(finder.tracks[k][i:j], match.SR, a - i / match.SR, b - i / match.SR) for k in fx}
    there = [k for k in fx if up[k]["rise_db"] >= hearing.RISE and up[k]["level_db"] > hearing.SILENT_DB]
    if there:
        home = hearing.plain(max(there, key=lambda k: up[k]["rise_db"]))
        return {**out, "status": "there but unclear",
                "fix": "check it by ear" + ("; check the time" if other else
                                            "; if the recording went in at another pitch or speed, give that pitch"),
                "why": f"something sounds in the {home} track there, but EARS cannot find your recording in it: it is too "
                       "quiet under the other sounds of that track, or it went in changed (another pitch or speed, heavy "
                       "echo), or it is another sound" + also}
    silent = [k for k in fx if up[k]["level_db"] <= hearing.SILENT_DB]
    if silent and all(k in silent or abs(up[k]["rise_db"]) < 3.0 for k in fx):
        return {**out, "status": "missing", "fix": "check the time" if other else "add the sound, or check the time",
                "why": f"no track has a new sound{_when(item)}: the {hearing.plain(silent[0])} track is silent there"
                       + ("" if len(silent) == len(fx) else ", and the other tracks only carry on as before") + also}
    return {**out, "status": "not heard", "fix": "check the time, and check it by ear",
            "why": match.not_found(name, True, info, at) + ". Nothing new stands out in the tracks at that time either" + also}


def _recordings(items: list[dict], src, t: Path, tracks, voice, done: dict, film: dict, notes: dict, skipped: list) -> None:
    """The needs that came with a recording: look for each file in the film, and in the tracks when they are given.
    A found one is done. One that is not found goes on to the usual way if it has a name EARS can listen for."""
    rows = [n for n, i in enumerate(items) if i.get("recording")]
    work = t / "match"
    work.mkdir(exist_ok=True)

    def failed(ns, e):
        for n in ns:
            if not items[n]["_named"]:
                done[n] = {**items[n], "status": "not heard", "why": f"the recording could not be looked for: {e}", "fix": None}
                film[n] = "not heard"
    try:
        film48 = match.read_film(src, work)
        stems = None
        if tracks:
            try:
                stems = match.read_tracks(tracks, work, film48)
            except Exception as e:
                skipped.append(f"your recordings were looked for in the film only: {e}")
        finder = match.Finder(film48, stems)
    except Exception as e:
        skipped.append(f"your recordings were not looked for: {e}")
        return failed(rows, e)
    groups: dict[tuple, list[int]] = {}
    for n in rows:
        groups.setdefault((items[n]["recording"], tuple(items[n]["pitch"]), tuple(items[n].get("part", ()))), []).append(n)
    for k, ((path, pitch, part), ns) in enumerate(groups.items()):
        try:
            moments, info = finder.look_for(match.read_sound(path, work, k, part or None), pitch,
                                            tuple(items[n]["at"] for n in ns if items[n]["at"] is not None))
            info["piece"] = bool(part)
        except Exception as e:
            skipped.append(f"the recording {Path(path).name}: {e}")
            failed(ns, e)
            continue
        for n in ns:
            hit = _from_recording(items[n], moments)
            if hit:
                film[n], done[n] = hit.pop("_film"), hit
            elif items[n]["_named"]:  # EARS still listens for it by name
                notes[n] = ("Your recording itself was not found" + (" there" if items[n]["at"] is not None else "")
                            + (f". {_elsewhere(items[n], moments)}" if _elsewhere(items[n], moments) else
                               " (if it went in at another pitch or speed, give that pitch)")
                            + match.same_pitch(info))
            else:
                done[n], film[n] = _recording_not_found(items[n], moments, info, finder, voice), "not heard"


# ---------------------------------------------------------------- the checklist check
def check(media_path, needs, *, tracks: dict[str, str] | None = None, language=None, whisper_model=None,
          lines: list[dict] | None = None, progress=lambda a, b, m: None) -> dict:
    """For every needed sound and line: heard clearly, there but covered, missing... with the reason and a plain fix.

    `lines` may carry the lines of an earlier listen() of the same file, so the words are not written down twice."""
    items = read_needs(needs)
    src, _ = listen._open(media_path, None, None)
    spoken = [i for i in items if i["need"] == "line"]
    skipped: list[str] = []
    done: dict[int, dict] = {}
    film: dict[int, str] = {}  # what the film alone says, without the tracks: for a fair before and after
    notes: dict[int, str] = {}
    with tempfile.TemporaryDirectory(prefix="ears_check_") as tmp:
        t = Path(tmp)
        whole, sr = sf.read(listen._wav(src, t / "all16.wav", 16000), dtype="float32")
        powers = arrays = voice = None
        if tracks:
            try:
                powers, arrays, voice = listen.load_tracks(tracks, t, hearing.band_power(whole), len(whole))
            except Exception as e:
                skipped.append(f"the separate tracks were not used: {e}")
        if any(i.get("recording") for i in items):
            progress(0, 4, "Looking for your recordings")
            _recordings(items, src, t, tracks if powers else None, voice, done, film, notes, skipped)
        sounds = list(dict.fromkeys(i["what"] for n, i in enumerate(items) if i["need"] == "sound" and n not in done))

        def find_in_mix() -> dict:
            if not sounds:
                return {}
            x, text = listen._finder(listen._wav(src, t / "a48.wav", 48000), sounds + [
                p for ps in {**listen.PHRASES, **listen.VOICES}.values() for p in ps], t)
            return {q["sound"]: q for q in listen.read_scores(x, sounds, text)}

        with ThreadPoolExecutor(max_workers=1) as pool:  # the finder on the graphics card, the words on the processor
            later = pool.submit(find_in_mix)
            if spoken and lines is None:
                progress(1, 4, "Writing down what is said")
                try:
                    lines = listen.lines_of(speech.steady(t / "all16.wav", whole, t, 0.0, None, language, whisper_model))
                    listen.rate_lines(lines, whole, t, powers=powers, skipped=skipped)
                    if powers and any(listen.only_unsure(l) for l in lines):
                        listen.settle_doubts(lines, listen.voice_alone(arrays[voice], t, language, whisper_model))
                except Exception as e:
                    lines = []
                    skipped.append(f"words: {e}")
            progress(2, 4, "Looking for the sounds")
            try:
                in_mix = later.result()
            except Exception as e:
                in_mix = None
                skipped.append(f"sounds (finder): {e}")

        flat = film_only(lines or []) if powers else (lines or [])
        for n, i in enumerate(items):
            if n in done:
                continue
            if i["need"] == "sound" and in_mix is not None:
                hit = _heard_in_mix(i, in_mix[i["what"]])
                if hit:
                    done[n] = hit
                film[n] = (hit or _not_heard(i, in_mix[i["what"]], False))["status"]
            elif i["need"] == "line":
                hit = find_line(i["what"], lines or [], i["at"], i["until"])
                if hit:
                    done[n] = _line_from_listening(i, hit)
                    film[n] = _line_from_listening(i, find_line(i["what"], flat, i["at"], i["until"]) or hit)["status"]
                else:
                    film[n] = _line_not_found(i, lines or [], None, None)["status"]

        left = [n for n, i in enumerate(items) if n not in done and i["need"] == "sound" and in_mix is not None]
        if left and powers:
            progress(3, 4, "Listening to each track alone")
            try:
                paths, _ = listen.track_names(tracks)
                wavs = {k: listen._wav(config.safe_path(p), t / f"track48_{j}.wav", 48000)
                        for j, (k, p) in enumerate(paths.items())}
                alone = _alone_scores({k: wavs[k] for k in wavs if k != voice},
                                      list(dict.fromkeys(items[n]["what"] for n in left)), t)
                for n in left:
                    done[n] = _sound_from_tracks(items[n], in_mix[items[n]["what"]], alone, wavs, voice)
            except Exception as e:
                skipped.append(f"listening to each track alone: {e}")
        for n in left:
            done.setdefault(n, _not_heard(items[n], in_mix[items[n]["what"]], False))

        left = [n for n, i in enumerate(items) if n not in done and i["need"] == "line"]
        voice_lines = None
        doubted = any(d["need"] == "line" and d["status"] == "there but unclear" for d in done.values())
        if (left or doubted) and powers:
            progress(4, 4, "Listening to the voice track alone")
            try:
                voice_lines = listen.voice_alone(arrays[voice], t, language, whisper_model)
            except Exception as e:
                skipped.append(f"listening to the voice track alone: {e}")
        for n in left:
            i = items[n]
            hit = find_line(i["what"], voice_lines, i["at"], i["until"]) if voice_lines else None
            done[n] = (_line_from_voice_track(i, hit, lines or [], hearing.band_power(whole), powers) if hit
                       else _line_not_found(i, lines or [], voice_lines, powers if voice_lines is not None else None))
        if powers and voice_lines:
            for n, d in list(done.items()):
                if d["need"] == "line" and d["status"] == "there but unclear":
                    done[n] = _settle_on_voice(d, lines or [], voice_lines, hearing.band_power(whole), powers)
        for n, i in enumerate(items):  # the finder did not run at all
            done.setdefault(n, {**i, "status": "not heard", "why": "the sound finder could not run", "fix": None})
        for n, note in notes.items():
            done[n] = {**done[n], "why": f"{done[n].get('why') or ''}. {note}".lstrip(". ")}

    rows = [{k: v for k, v in done[n].items() if (v is not None or k in ("at", "fix")) and not k.startswith("_")}
            for n in range(len(items))]
    for n, r in enumerate(rows):
        if r.get("until") is None:
            r.pop("until", None)
        if powers:
            r["in_film"] = film.get(n, "not heard")
    count = {s: sum(r["status"] == s for r in rows) for s in STATUS if any(r["status"] == s for r in rows)}
    return {"media": str(src), "tracks_used": bool(powers), "summary": sum_up(rows, count), "counts": count, "items": rows,
            "skipped": skipped, "label": "AI_INFERRED", "limits": LIMITS}


def _names(rows: list[dict], most: int = 6) -> str:
    """\"a click\" at 0:03.3, 0:08.5 and \"a bell\": each need once, with all its times."""
    times: dict[str, list[str]] = {}
    for r in rows:
        times.setdefault(r["what"], []).extend([] if r["at"] is None else [listen.clock(r["at"])])
    said = [f"\"{what}\"" + (" at " + ", ".join(at) if at else "") for what, at in times.items()]
    if len(said) > most:
        said = said[:most] + [f"{len(said) - most} more"]
    return said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]


def sum_up(rows: list[dict], count: dict) -> str:
    """The counts, then what to do: one sentence for each fix, naming everything it is for."""
    said = [f"{len(rows)} needed: " + ", ".join(f"{n} {s}" for s, n in count.items())]
    fixes: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("fix") and RANK[r["status"]] <= PROBLEM:
            fixes.setdefault(r["fix"], []).append(r)
    todo = [f"{_names(rs)}: {fix}" for fix, rs in fixes.items()]
    if todo:
        left = sum(len(rs) for rs in list(fixes.values())[6:])
        said.append("To fix: " + ". ".join(todo[:6]) + (f". And {left} more, each with its own fix" if left else ""))
    return ". ".join(said) + "."


LIMITS = ("\"heard clearly\" and \"there but unclear\" rest on a model's guess of what a sound is: play the moment before you "
          "rely on it. Covered and missing are measured, but only when the separate tracks are given. A sound that comes "
          "with its recording is looked for as that exact file: that is measured too, but a recording that went in at "
          "another pitch or speed than you gave is not found. EARS cannot tell if a sound or a line is good, or if a scare "
          "is scary.")


# ---------------------------------------------------------------- before and after
def _what(l: dict) -> str:
    return f"\"{l['text']}\" at {listen.clock(l['start'])}"


def _loudness(path) -> dict:
    try:
        return measure.ebur128(config.safe_path(path))
    except Exception:
        return {}


def compare(before_path, after_path, *, needs=None, tracks_before: dict[str, str] | None = None,
            tracks_after: dict[str, str] | None = None, language=None, whisper_model=None,
            progress=lambda a, b, m: None) -> dict:
    """Two versions of one video: what got better, what got worse, what stayed a problem.

    Both versions are judged the same way. When only one comes with separate tracks, better and worse are judged from
    the two films alone, and what the tracks add is listed apart in "tracks_say": otherwise a sound would count as
    "better" only because the tracks told EARS more about it."""
    side = {}
    for k, (tag, path, tr) in enumerate((("before", before_path, tracks_before), ("after", after_path, tracks_after))):
        progress(1 + 2 * k, 4, f"Listening to the {tag} version")
        r = listen.listen(path, tracks=tr, language=language, whisper_model=whisper_model)
        progress(2 + 2 * k, 4, f"Checking what the {tag} version needs")
        c = check(path, needs, tracks=tr, language=language, whisper_model=whisper_model, lines=r["lines"]) if needs else None
        side[tag] = {"listen": r, "check": c, "loudness": _loudness(path)}
    a, b = side["before"]["listen"], side["after"]["listen"]
    used = {tag: bool(tr) and not any("separate tracks were not used" in n for n in side[tag]["listen"]["skipped"])
            for tag, tr in (("before", tracks_before), ("after", tracks_after))}
    one_sided = used["before"] != used["after"]
    with_tracks = "before" if used["before"] else "after"
    lines_a, lines_b = (film_only(a["lines"]), film_only(b["lines"])) if one_sided else (a["lines"], b["lines"])
    better, worse, same, changed, tracks_say = [], [], [], [], []

    # every needed thing: did its status move?
    needed = []
    if needs:
        for x, y in zip(side["before"]["check"]["items"], side["after"]["check"]["items"]):
            was, now = (x.get("in_film", x["status"]), y.get("in_film", y["status"])) if one_sided else (x["status"], y["status"])
            move = RANK[now] - RANK[was]
            name = f"\"{x['what']}\"{_when(x)}"
            row = {"need": x["need"], "what": x["what"], "at": x["at"], "before": was, "after": now,
                   "change": "better" if move > 0 else "worse" if move < 0 else "same", "fix": y.get("fix")}
            t = x if with_tracks == "before" else y
            if one_sided and t["status"] != t.get("in_film", t["status"]):
                row["tracks_say"] = t["status"]
                tracks_say.append(f"{name}, {with_tracks} version: {t['status']} ({t.get('why')}"
                                  + (f"; {t['fix']}" if t.get("fix") else "") + ")")
            needed.append(row)
            if move > 0:
                better.append(f"{name}: was {was}, now {now}")
            elif move < 0:
                worse.append(f"{name}: was {was}, now {now}" + (f" ({y['why']})" if y.get("why") else ""))
            elif RANK[now] <= PROBLEM:
                if y["status"] == now:
                    same.append(f"{name}: still {now}" + (f" ({y['fix']})" if y.get("fix") else ""))
                elif RANK[y["status"]] <= PROBLEM:  # only the after version has tracks: they say more than the film does
                    same.append(f"{name}: still {now} in the film; its tracks say: {y['status']}"
                                + (f" ({y['fix']})" if y.get("fix") else ""))
                # else the tracks show that it is there and loud enough: not a problem (it is listed in tracks_say)

    # spoken lines that are, or were, hard to hear (the ones a need already reported are not said twice)
    def told(l, tag):
        return any(i["need"] == "line" and i.get("heard_at") is not None and i["heard_at"] < l["end"]
                   and i.get("heard_until", i["heard_at"]) > l["start"] for i in (side[tag]["check"] or {}).get("items", []))
    seen = set()
    for l in lines_a:
        if l.get("hearing", "clear") == "clear" or told(l, "before"):
            continue
        hit = find_line(l["text"], lines_b)
        if not hit:
            worse.append(f"{_what(l)} was {l['hearing']}, and is not heard at all now (removed, or covered)")
            continue
        now = min(hit["lines"], key=lambda m: HEARING.get(m.get("hearing", "clear"), 2))
        seen.update(id(m) for m in hit["lines"])
        move = HEARING.get(now.get("hearing", "clear"), 2) - HEARING[l["hearing"]]
        if move > 0:
            better.append(f"{_what(l)} was {l['hearing']} ({l.get('why')}), now {now.get('hearing', 'clear')}")
        elif move < 0:
            worse.append(f"{_what(l)} was {l['hearing']}, now {now['hearing']} ({now.get('why')})")
        else:
            same.append(f"{_what(now)} is still {now['hearing']} ({now.get('why')}; {now.get('fix')})")
    for l in lines_b:
        if l.get("hearing", "clear") == "clear" or id(l) in seen or told(l, "after"):
            continue
        hit = find_line(l["text"], lines_a)
        was = min(hit["lines"], key=lambda m: HEARING.get(m.get("hearing", "clear"), 2)).get("hearing", "clear") if hit else None
        if was == "clear":
            worse.append(f"{_what(l)} was clear, now {l['hearing']} ({l.get('why')}; {l.get('fix')})")
        elif was is None:
            worse.append(f"{_what(l)} is new and {l['hearing']} ({l.get('why')}; {l.get('fix')})")
    if one_sided:  # lines that only the tracks show as covered
        for l in side[with_tracks]["listen"]["lines"]:
            if (l.get("hearing", "clear") != "clear" and l.get("cover_from") == "separate tracks"
                    and (l.get("over_bed_db") or 9) < hearing.CLOSE):
                tracks_say.append(f"{_what(l)}, {with_tracks} version: {l['hearing']} ({l.get('why')}; {l.get('fix')})")

    # words heard in one version only
    wa = [(w, l) for l in a["lines"] for w in _plain_words(l["text"])]
    wb = [(w, l) for l in b["lines"] for w in _plain_words(l["text"])]
    only_before, only_after = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [w for w, _ in wa], [w for w, _ in wb], autojunk=False).get_opcodes():
        if op in ("delete", "replace") and i2 - i1 >= 2:
            only_before.append({"at": round(wa[i1][1]["start"], 2), "words": " ".join(w for w, _ in wa[i1:i2])})
        if op in ("insert", "replace") and j2 - j1 >= 2:
            only_after.append({"at": round(wb[j1][1]["start"], 2), "words": " ".join(w for w, _ in wb[j1:j2])})
    for row in only_before:
        changed.append(f"Words heard only before: \"{row['words']}\" (at {listen.clock(row['at'])} in the before version). "
                       "Check that they were taken out on purpose")
    for row in only_after:
        changed.append(f"Words heard only after: \"{row['words']}\" (at {listen.clock(row['at'])})")

    # named sounds
    def names(r):
        return [e for e in r["heard"] if e["sure"] != "maybe" and e["sound"] != listen.UNKNOWN]

    def lost(xs, ys):
        return [e for e in xs if not any(o["sound"] == e["sound"] and abs(o["at"] - e["at"]) <= 1.5 for o in ys)]
    new_sounds, gone_sounds = lost(names(b), names(a)), lost(names(a), names(b))
    for e in new_sounds:
        changed.append(f"EARS now hears {e['sound']} at {listen.clock(e['at'])} ({e['sure']})")
    for e in gone_sounds:
        changed.append(f"EARS no longer hears {e['sound']} at {listen.clock(e['at'])}")
    for name in sorted({x["sound"] for x in b["all_through"]} - {x["sound"] for x in a["all_through"]}):
        changed.append(f"{name} is now heard all through")
    for name in sorted({x["sound"] for x in a["all_through"]} - {x["sound"] for x in b["all_through"]}):
        changed.append(f"{name} is no longer heard all through")

    # overall level
    la, lb = side["before"]["loudness"], side["after"]["loudness"]
    if la.get("integrated_lufs") is not None and lb.get("integrated_lufs") is not None:
        d = lb["integrated_lufs"] - la["integrated_lufs"]
        if abs(d) >= 1.0:
            changed.append(f"The whole video is {abs(d):.1f} dB {'louder' if d > 0 else 'quieter'} "
                           f"({la['integrated_lufs']:.1f} to {lb['integrated_lufs']:.1f} LUFS)")
    if (lb.get("true_peak_dbtp") or -99) > -1.0 and (la.get("true_peak_dbtp") or -99) <= -1.0:
        worse.append(f"The loudest peaks now reach {lb['true_peak_dbtp']:.1f} dBTP: over -1 they can distort after upload")

    verdict = "better" if better and not worse else "worse" if worse and not better else "mixed" if better else "same"
    said = [{"better": "The after version is better", "worse": "The after version is worse",
             "mixed": "Some things got better and some got worse",
             "same": "Nothing that EARS can hear got better or worse"}[verdict]]
    for title, rows in (("Better", better), ("Worse", worse), ("Still a problem", same)):
        if rows:
            said.append(f"{title}: " + "; ".join(rows[:6]) + (f"; and {len(rows) - 6} more" if len(rows) > 6 else ""))
    if one_sided:
        said.append(f"Only the {with_tracks} version came with separate tracks, so better and worse are judged from the two "
                    "films alone" + (f"; the tracks add {len(tracks_say)} finding{'s' if len(tracks_say) != 1 else ''}, "
                                     "listed in tracks_say" if tracks_say else ""))
    return {"before": str(config.safe_path(before_path)), "after": str(config.safe_path(after_path)), "verdict": verdict,
            "summary": ". ".join(said) + ".", "better": better, "worse": worse, "still_a_problem": same, "changed": changed,
            "tracks_say": tracks_say, "needs": needed, "words_only_before": only_before, "words_only_after": only_after,
            "loudness": {"before": la, "after": lb},
            "skipped": [f"before: {s}" for s in a["skipped"] + (side["before"]["check"] or {}).get("skipped", [])]
            + [f"after: {s}" for s in b["skipped"] + (side["after"]["check"] or {}).get("skipped", [])],
            "label": "AI_INFERRED", "limits": LIMITS}
