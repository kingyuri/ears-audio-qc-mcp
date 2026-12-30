"""How well can each spoken line, and each sound effect, be heard?

Lines are measured in the band where speech lives (300 to 3400 Hz):
  * how loud a line is next to the other lines of the same recording;
  * how far the voice stands over the music and effects under it. This is exact when the separate tracks are given,
    and an estimate when the voice was pulled out by Demucs;
  * how sure the word-writer was of the words.
From these come "clear", "hard to hear" or "buried", the reason, and a plain fix.

Sound effects need the separate tracks: is something sounding in a track at that moment (rise), and how far does it
stand over everything else, counted in its own pitch range (stands_over).

This is about level and cover. It cannot say whether a line is acted well or a sound is the right one.
"""
from __future__ import annotations

import numpy as np

HOP = 0.01                    # seconds per frame
QUIET, VERY_QUIET = 9.0, 15.0  # dB quieter than the other lines: hard to hear / buried
NOTE_QUIET = 6.0              # worth a remark, still clear
UNDER, CLOSE = 0.0, 3.0       # dB the voice stands over what plays under it: buried below 0, close below 3
ESTIMATE_BIAS = 5.0           # a Demucs split reads the voice about 5 dB too far over the bed (measured on 3 films)
ESTIMATE_SLACK = 3.0          # and it scatters by a few dB, so an estimate has to be this much worse before it counts
AIM = 6.0                     # a fix aims for 6 dB: under the other lines at most, over the bed at least
UNSURE_WORDS = 0.5            # a line of 4 words or more whose words the writer was this unsure of
PLAIN = {"sfx": "sound effects", "fx": "sound effects", "effects": "sound effects", "ambience": "background sound",
         "ambiance": "background sound", "atmos": "background sound", "bed": "music and effects", "voice": "talking",
         "voices": "talking", "vocals": "talking", "vocal": "talking", "dialogue": "talking", "dialog": "talking",
         "narration": "talking", "speech": "talking", "vo": "talking"}


def db(p):
    return 10 * np.log10(np.asarray(p, np.float64) + 1e-12)


def band_power(x: np.ndarray, sr: int = 16000, lo: float = 300.0, hi: float = 3400.0) -> np.ndarray:
    """Power between lo and hi Hz for every 10 ms of a recording (25 ms windows). 0.5 is a full-scale tone."""
    hop, win = int(HOP * sr), int(0.025 * sr)
    nfft = 1 << (win - 1).bit_length()
    x = np.asarray(x, np.float32)
    m = len(x) // hop
    if m == 0:
        return np.zeros(0)
    w = np.hanning(win).astype(np.float32)
    f = np.fft.rfftfreq(nfft, 1 / sr)
    keep = (f >= lo) & (f <= hi)
    frames = np.lib.stride_tricks.sliding_window_view(np.concatenate([x, np.zeros(win, np.float32)]), win)[::hop][:m]
    out = np.empty(m)
    for i in range(0, m, 8192):  # in blocks, so a long film does not need its whole spectrum in memory
        out[i:i + 8192] = (np.abs(np.fft.rfft(frames[i:i + 8192] * w, nfft)[:, keep]) ** 2).sum(1)
    return 2 * out / (nfft * float((w ** 2).sum()))


def loud_half(power: np.ndarray, a: float, b: float) -> float | None:
    """Level in dB of the louder half of a stretch: for a word, that is its vowels."""
    i = max(0, int(a / HOP))
    fr = power[i:max(int(b / HOP), i + 8)]
    return float(db(np.sort(fr)[len(fr) // 2:].mean())) if len(fr) >= 3 else None


def line_level(power: np.ndarray, line: dict, shift: float = 0.0) -> float | None:
    """A line's level: the middle one of its words' levels, so one word under a bang does not decide it."""
    words = line.get("_w") or [line]
    got = [v for v in (loud_half(power, w["start"] - shift, w["end"] - shift) for w in words) if v is not None]
    return float(np.median(got)) if got else None


def cover(voice: np.ndarray, bed: np.ndarray, a: float, b: float) -> dict | None:
    """How far the voice stands over the bed while it is really sounding, and the share of that time it is covered."""
    i, j = max(0, int(a / HOP)), max(0, int(b / HOP))
    v, u = db(voice[i:j]), db(bed[i:j])
    n = min(len(v), len(u))
    if n < 8:
        return None
    v, u = v[:n], u[:n]
    on = v > np.percentile(v, 95) - 20
    if on.sum() < 4:
        return None
    return {"over_db": float(np.median(v[on] - u[on])), "share": float((u[on] > v[on] - 3).mean()), "on": on, "from": i}


def plain(name: str) -> str:
    return PLAIN.get(name.lower(), name.lower())


def rate(lines: list[dict], mix: np.ndarray, *, voice: np.ndarray | None = None, bed: np.ndarray | None = None,
         parts: dict[str, np.ndarray] | None = None, exact: bool = False, shift: float = 0.0) -> None:
    """Fill in for every line: quieter_than_others_db, over_bed_db when a voice and a bed are given, then hearing, why
    and fix. `mix`, `voice`, `bed` and `parts` are band_power() arrays; `exact` says the voice and bed are real
    separate tracks, not a Demucs split. `shift` is where the voice and bed arrays start, in seconds.

    A line's loudness is always read from the mix, the way the audience hears it. (On a clean voice track a quiet
    line reads about 4 dB quieter still, because nothing fills its pauses; the limits here are set for the mix.)"""
    for l in lines:
        l["_level"] = line_level(mix, l)
    for l in lines:
        others = [q["_level"] for q in lines if q is not l and q["_level"] is not None]
        ok = l["_level"] is not None and len(others) >= 3
        l["quieter_than_others_db"] = round(float(np.median(others)) - l["_level"], 1) if ok else None
        if voice is not None and bed is not None:
            c = cover(voice, bed, l["start"] - shift, l["end"] - shift)
            if c:
                l["over_bed_db"] = round(c["over_db"] - (0.0 if exact else ESTIMATE_BIAS), 1)
                l["covered_share"] = round(c["share"], 2)
                l["cover_from"] = "separate tracks" if exact else "estimate (voice separated by Demucs, give or take 4 dB)"
                loud = {name: float(p[c["from"]:c["from"] + len(c["on"])][c["on"]].mean())
                        for name, p in (parts or {}).items() if len(p) >= c["from"] + len(c["on"])}
                if loud:  # the track that is loudest while the voice sounds
                    l["covered_by"] = plain(max(loud, key=loud.get))
        judge(l, exact)


def judge(l: dict, exact: bool = False) -> None:
    """clear / hard to hear / buried, with the reason and the fix, from the numbers on the line."""
    q, over, p = l.get("quieter_than_others_db"), l.get("over_bed_db"), l.get("word_confidence")
    by = l.get("covered_by") or "music and effects"
    slack = 0.0 if exact else ESTIMATE_SLACK
    words = len(str(l.get("text", "")).split())
    unsure = (p is not None and p < 0.6) or l.get("heard_on") == "second listen"
    hearing, why, fixes, raise_db = "clear", [], [], 0.0
    if q is not None and q >= QUIET:
        hearing = "buried" if q >= VERY_QUIET else "hard to hear"
        why.append(f"about {q:.0f} dB quieter than the other lines")
        raise_db = q - AIM
    elif q is not None and q >= NOTE_QUIET:
        why.append(f"a little quieter than the other lines ({q:.0f} dB)")
    if over is not None and over < UNDER - slack:
        hearing = "buried"
        why.append(f"the {by} is louder than the voice here (the voice is {abs(over):.0f} dB under it)")
        raise_db = max(raise_db, AIM - over)
        fixes.append(f"lower the {by} here")
    elif over is not None and over < CLOSE - slack:
        if unsure and hearing == "clear":
            hearing = "hard to hear"
        if hearing != "clear":
            raise_db = max(raise_db, AIM - over)
            fixes.append(f"lower the {by} here")
        why.append(f"the {by} is almost as loud as the voice here (the voice is only {over:.0f} dB over it)"
                   + ("" if hearing != "clear" else ", but the words stay clear"))
    if hearing == "clear" and words >= 4 and p is not None and p < UNSURE_WORDS:
        hearing = "hard to hear"
        why.append("the words came out unclear")
        fixes.append("check it by ear, then raise this line or lower what plays under it")
    if l.get("heard_on") == "second listen":
        why.append("only caught on a closer second listen")
    fix = None
    if hearing != "clear":
        n = max(1, int(round(raise_db)))
        fix = " or ".join(([f"raise this line about {n} dB"] if raise_db > 0 else []) + fixes[:1])
        if raise_db > 0 and fixes and "lower" in fixes[0]:
            fix = f"raise this line about {n} dB, or {fixes[0]} by the same"
    l["hearing"], l["why"], l["fix"] = hearing, "; ".join(why), fix


def matches(a: np.ndarray, b: np.ndarray) -> float:
    """Do two recordings rise and fall together (0 to 1)? Used to check that separate tracks belong to a video."""
    n = min(len(a), len(b))
    if n < 50:
        return 0.0
    x, y = db(a[:n]), db(b[:n])
    if float(x.std()) < 1e-6 or float(y.std()) < 1e-6:
        return 0.0
    return max(0.0, float(np.corrcoef(x, y)[0, 1]))


# ---------------------------------------------------------------- sound effects, from separate tracks
BANDS = 24                    # pitch bands from 80 Hz to 16 kHz
SOUND_COVERED, SOUND_AIM = 6.0, 12.0  # dB over the rest in its own pitch range: covered below 6, a fix aims for 12
SOUND_RAISE = (3, 12)         # a fix never says less than 3 dB or more than 12 dB
RISE = 8.0                    # dB a track must rise over its own surroundings to count as "something sounds here"
SILENT_DB = -60.0             # a track quieter than this is silent


def band_spectrum(x: np.ndarray, sr: int) -> np.ndarray:
    """Power in 24 pitch bands for every 10 ms: [frame, band]."""
    hop, win = sr // 100, 1 << int(np.ceil(np.log2(0.04 * sr)))
    x = np.asarray(x, np.float32)
    m = len(x) // hop
    if m == 0:
        return np.zeros((0, BANDS))
    f = np.fft.rfftfreq(win, 1 / sr)
    edges = np.geomspace(80.0, min(16000.0, sr / 2), BANDS + 1)
    bands = np.stack([(f >= a) & (f < b) for a, b in zip(edges, edges[1:])]).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(np.concatenate([x, np.zeros(win, np.float32)]), win)[::hop][:m]
    return (np.abs(np.fft.rfft(frames * np.hanning(win).astype(np.float32), win)) ** 2) @ bands.T / win ** 2


def sounding(spec: np.ndarray) -> np.ndarray:
    """The frames in which a sound is really sounding: within 20 dB of its loudest moments."""
    tot = db(spec.sum(1))
    return tot > max(np.percentile(tot, 95) - 20, SILENT_DB - 40) if len(tot) else np.zeros(0, bool)


def stands_over(sound: np.ndarray, others: dict[str, np.ndarray], sr: int) -> dict | None:
    """How many dB one sound stands over everything else playing with it, counted in the sound's own pitch range, and
    which of the other tracks is the loudest there.

    A click lives high, a thud low: music only covers a sound where the two share pitch. So every cell of time and
    pitch (10 ms, one band) is asked how much of what sounds in it is the sound, and the cells count by the sound's
    own energy. Half of what sounds in its own cells is 0 dB, four fifths is 6 dB. A sound that is covered in part of
    its pitch range and clear in the rest is heard through the clear part, and this number says so: one loud cell
    cannot drag it down. (Measured on a finished film, it agrees with how far each sound really stands out in the
    mix; the plain ratio of the two levels read up to 10 dB too low for short sharp sounds under talking.)
    All arrays are samples of the same stretch."""
    names = [k for k in others if len(others[k])]
    if not names:
        return None
    n = min(len(sound), *(len(others[k]) for k in names))
    s = band_spectrum(sound[:n], sr)
    on = sounding(s)
    if on.sum() < 3 or float(s[on].sum()) <= 0:
        return None
    s = s[on] + 1e-15
    r = band_spectrum(np.sum([others[k][:n] for k in names], axis=0), sr)[on] + 1e-15
    share = min(1 - 1e-4, float((s * s / (s + r)).sum() / s.sum()))
    by = max(names, key=lambda k: float((s * band_spectrum(others[k][:n], sr)[on]).sum()))
    return {"over_db": float(np.clip(db(share / (1 - share)), -40, 40)), "by": plain(by), "seconds": float(on.sum() * HOP)}


def rise(track: np.ndarray, sr: int, a: float, b: float, around: float = 4.0) -> dict:
    """Does something sound in a track from a to b? Its level there (dBFS), and how far that rises over the track's own
    surroundings (dB). A steady bed does not rise; an effect in a quiet track does."""
    hop = sr // 100
    m = len(track) // hop
    p = (np.asarray(track[:m * hop], np.float64).reshape(m, hop) ** 2).mean(1)
    i, j = max(0, int(a * 100)), min(m, max(int(b * 100), int(a * 100) + 10))
    if j - i < 3:
        return {"level_db": -120.0, "rise_db": 0.0}
    here = float(db(np.sort(p[i:j])[(j - i) // 2:].mean()))
    near = np.concatenate([p[max(0, i - int(around * 100)):max(0, i - 30)], p[min(m, j + 30):min(m, j + int(around * 100))]])
    base = float(db(np.median(near))) if len(near) >= 20 else -120.0
    return {"level_db": here, "rise_db": here - max(base, -120.0)}
