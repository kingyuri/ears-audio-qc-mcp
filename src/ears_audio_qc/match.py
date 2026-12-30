"""Find your own recording in a film.

You give the sound file you put into the film: a camera click, a hen's cluck. EARS looks for that exact recording in
the finished film, wave by wave, and says where it is and whether it comes through there or is covered.

No model is asked what the sound "is": the recording itself is the answer key. So a short sound under talking or
music can still be found, to within a few thousandths of a second, as long as part of it comes through.

How a find is told from a look-alike: the same search is run with three decoys made from the recording itself (played
backwards, and at two wrong pitches). They are as like the recording as a sound can be, and none of them is in the
film. A find must clearly beat the best match of all three. Short clicks and low thumps look like each other, so
their decoys score high and the bar for them is high: EARS then rather says "not found" than guesses.

A find must also be sharp in time. Moved by a few hundredths of a second, a real recording stops matching the film. A
steady note or hum does not: it matches any sound of its pitch, wherever it is put. Such a match is not called a find.
EARS says that a sound of the same pitch is there, and that it cannot tell whether it is your recording.

How the comparing is done: the film and the recording are cut into small tiles of time and pitch (about 43 ms, 17
pitch bands). In each tile the two waves are compared; a tile where something louder plays scores nothing, a tile
where the recording comes through scores up to 1. The score is the weighted sum over the best run of tiles, so a
recording that was cut short, or that is covered for part of its length, is still found by the rest.

How well a find comes through:
    with separate tracks  the track the recording sits in is measured against the other tracks, the way the
                          checklist measures every sound: under 6 dB over the rest it is covered, and the loudest
                          other track is named. A recording that is a small part of its own track at that moment
                          is covered by the other sounds of that track.
    from the film alone   by how much of what sounds in the recording's own tiles is the recording itself. From
                          2 dB over everything else it comes through, and that is sure: the film shows it. Under
                          -3 dB it is probably covered. In between the answer is just "there": the mixing and the
                          sound's own echo count against it, so the film alone reads low and cannot tell. The
                          tracks give the firm answer.

What it cannot find: a recording changed too much before it went into the film. Another pitch or speed than you
give (the pitch must be right to about 0.02 of a semitone), played backwards, stretched without changing the pitch,
or under heavy echo or filtering. And a sound made in code has no recording to look for.

When only a piece of a longer file went in (one footstep out of a walk, the last of three knocks), say which piece
("part", in seconds of the file). The whole file is found by a piece only when that piece is a good share of it.

Only numpy is used. Everything is measured; nothing here is a model's guess.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config, hearing, listen

SR = 48000
NFFT, HOP, GROUP = 1024, 512, 3   # one tile = 3 frames of the spectrum, about 43 ms
STEP = GROUP * HOP
EDGES = (80, 160, 240, 330, 450, 600, 800, 1050, 1400, 1850, 2450, 3250, 4300, 5700, 7500, 10000, 13500, 18000)
MISS = 0.08                       # a tile must match better than this, or it counts against the find
CHUNK = 1.3                       # s: the longest stretch of a recording searched for in one go
LAGS = (-2, -1, 0, 1, 2)          # samples a find may sit off the place the rough search gave
PIECE, GRID = 2400, 600           # samples: the rough search works in 50 ms pieces on a 12.5 ms grid
BLOCK = 1 << 17                   # samples of film handled in one go by the rough search
LOOKS_PER_S, LOOKS = 0.5, (40, 300)  # places that get a close look: half as many as the film has seconds, 40 to 300
NEAR = 1.0                        # s: a find counts for a time you gave when it is this close to it
OVER_DECOY, AND, LEAST = 1.3, 0.05, 0.05  # a find scores over 1.3 x the best decoy match + 0.05, and never under 0.05
DECOY_PITCH = (1.37, -1.61)       # semitones: the two wrong pitches. Odd numbers, so no film uses them on purpose
LOOK_ALIKE = 0.4                  # a bar this high means the recording looks like other sounds: a click, a thump
MOVED, MOVED_LOOKS = (0.02, 0.06), 4  # s: a find is tried again moved this far, at the 4 places that fit best there
SILENCE_DB = -70.0                # a film tile quieter than this hiss is treated as silence
SMALL_PART = 0.5                  # in its own track: under this likeness the recording is a small part of what plays there
FILM_CLEAR, FILM_COVERED = 2.0, -3.0  # dB from the film alone: from +2 it comes through, under -3 it is probably covered
SHORTEST, LONGEST = 0.05, 60.0    # seconds a recording may last
MOST, MOST_PITCH, MOST_MOMENTS = 60, 8, 100  # recordings in one call, pitches for one recording, finds listed for one
KEEP = 20_000_000                 # samples: up to this length (7 minutes) the film's spectra are kept in memory
FILM_MOST = 30 * 60               # seconds of film searched in one call

WIN = np.hanning(NFFT).astype(np.float32)
FREQ = np.fft.rfftfreq(NFFT, 1 / SR)
BINS = np.searchsorted(FREQ, EDGES)
RAMP = {d: np.exp(2j * np.pi * np.arange(NFFT // 2 + 1) * d / NFFT).astype(np.complex64) for d in LAGS}
HISS = (np.diff(BINS) * GROUP * float((WIN ** 2).sum()) * 10 ** (SILENCE_DB / 10)).astype(np.float64)

LIMITS = ("This finds the exact recording you give, not sounds like it. It misses a recording that was changed before it "
          "went into the film: another pitch or speed than you gave, played backwards, stretched, or under heavy echo. "
          "When only a piece of a longer file went in, say which piece (\"part\"): a small piece is often not found from "
          "the whole file. "
          "Short clicks and low thumps look alike, so EARS asks more proof for them and can miss one that is there. "
          "A steady note or hum looks like any sound of its pitch: EARS then says a sound of that pitch is there, not "
          "that it is yours. "
          "\"Not found\" without the separate tracks cannot tell missing from buried, and \"covered\" judged from the film "
          "alone is an estimate: the tracks give the firm answer. EARS cannot tell if a sound is good.")


# ---------------------------------------------------------------- the film, made ready
def _whitener(x: np.ndarray, taps: int = 1025, n: int = 4096, low: float = 70.0) -> tuple[np.ndarray, np.ndarray]:
    """A filter that makes the film's own average spectrum flat, so every pitch range counts alike in the rough
    search, and what the same filter does at the pitch of every spectrum bin."""
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::n // 2] if len(x) >= n else np.pad(x, (0, n - len(x)))[None, :]
    w, acc = np.hanning(n).astype(np.float32), np.zeros(n // 2 + 1)
    for i in range(0, len(frames), 256):
        acc += (np.abs(np.fft.rfft(frames[i:i + 256] * w, n, axis=1)) ** 2).sum(0)
    f = np.fft.rfftfreq(n, 1 / SR)
    c = np.concatenate([[0.0], np.cumsum(acc)])
    a = np.clip(np.searchsorted(f, f / 1.12), 0, len(f) - 1)  # smoothed over about a third of an octave
    b = np.clip(np.searchsorted(f, f * 1.12), a + 1, len(f))
    p = (c[b] - c[a]) / (b - a)
    mid = float(np.median(p[(f > 300) & (f < 6000)]))
    if mid <= 0:
        raise ValueError("this stretch is silent: there is nothing to look in")
    g = np.maximum(p, mid * 1e-4) ** -0.5
    g[f < low] = 0.0
    live = np.where(p > mid * 1e-5)[0]
    g[f > f[live[-1]]] = 0.0  # nothing above where the film itself stops
    h = np.fft.irfft(g, n)
    h = np.roll(h, taps // 2)[:taps] * np.hanning(taps)
    k = float(np.sqrt((h ** 2).sum())) or 1.0
    return (h / k).astype(np.float32), np.interp(FREQ, f, g / k)


def _filtered(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """x through the filter h, same length, not shifted."""
    n, m = len(x), len(h)
    size = 1 << int(np.ceil(np.log2(8 * m)))
    step = size - m + 1
    spec = np.fft.rfft(h, size)
    y = np.zeros(n + m - 1, np.float32)
    for i in range(0, n, step):
        seg = x[i:i + step]
        y[i:i + len(seg) + m - 1] += np.fft.irfft(np.fft.rfft(seg, size) * spec, size)[:len(seg) + m - 1].astype(np.float32)
    return y[m // 2:m // 2 + n]


class _Film:
    """A film's sound (or one of its tracks), made ready to be searched."""

    def __init__(self, x: np.ndarray):
        self.x, self.n = np.ascontiguousarray(x, np.float32), len(x)
        if self.n < SR // 2:
            raise ValueError("this stretch is too short to look in (under half a second)")
        self.h, self.gain = _whitener(self.x)
        self.w = _filtered(self.x, self.h)
        cells = self.n // GRID
        self.cs = np.concatenate([[0.0], np.cumsum((self.w[:cells * GRID].astype(np.float64).reshape(cells, GRID) ** 2).sum(1))])
        self.step = BLOCK - (BLOCK >> 1) + 1
        self.blocks = -(-self.n // self.step)
        self._spec = None

    def energy(self, cell, cells: int):
        """Energy of the flattened film over `cells` grid cells from each given cell on."""
        top = len(self.cs) - 1
        return self.cs[np.clip(cell + cells, 0, top)] - self.cs[np.clip(cell, 0, top)]

    def _spectra(self, i: int, j: int) -> np.ndarray:
        if self._spec is not None:
            return self._spec[i:j]
        seg = np.zeros((j - i, BLOCK), np.float32)
        for k in range(i, j):
            part = self.w[k * self.step:k * self.step + BLOCK]
            seg[k - i, :len(part)] = part
        return np.fft.rfft(seg, axis=1).astype(np.complex64)

    def slide(self, t: np.ndarray) -> np.ndarray:
        """The flattened film against a stretch of sound t (at most half a block long), at every place."""
        if self._spec is None and self.n <= KEEP:
            self._spec = self._spectra(0, self.blocks)
        spec = np.conj(np.fft.rfft(t, BLOCK)).astype(np.complex64)
        out = np.empty(self.blocks * self.step, np.float32)
        for i in range(0, self.blocks, 16):
            got = np.fft.irfft(self._spectra(i, min(self.blocks, i + 16)) * spec, BLOCK, axis=1)[:, :self.step]
            out[i * self.step:i * self.step + got.size] = got.ravel()
        return out[:max(1, self.n - len(t) + 1)]


# ---------------------------------------------------------------- the recording, made ready
def pitched(x: np.ndarray, semitones: float) -> np.ndarray:
    """The recording played faster or slower, the way a sampler changes pitch: +12 is twice as fast, an octave up."""
    if not semitones:
        return x
    r = 2 ** (semitones / 12)
    return np.interp(np.arange(0, len(x) - 1, r), np.arange(len(x)), x).astype(np.float32)


def _trim(x: np.ndarray) -> np.ndarray:
    """The recording without the silence before and after it."""
    level = np.abs(x)
    on = np.where(level > 0.02 * level.max())[0] if len(x) else []
    if not len(on):
        return x
    return x[max(0, on[0] - int(0.005 * SR)):min(len(x), on[-1] + int(0.03 * SR))]


def _spectrum(x: np.ndarray, frames: int) -> np.ndarray:
    return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, NFFT)[::HOP][:frames] * WIN, axis=1).astype(np.complex64)


def _tiles(p: np.ndarray) -> np.ndarray:
    """Power for every frame and bin -> for every tile: [moment, pitch band]."""
    bands = np.add.reduceat(p[:, :BINS[-1]], BINS[:-1], axis=1)
    return np.add.reduceat(bands, np.arange(0, len(bands), GROUP), axis=0)


class _Sound:
    """A recording at one pitch, made ready to be looked for in one film."""

    def __init__(self, t: np.ndarray, film: _Film):
        self.len = len(t)
        self.frames = 1 + -(-(self.len + NFFT // 2) // HOP)
        self.span = (self.frames - 1) * HOP + NFFT
        padded = np.zeros(self.span, np.float32)
        padded[NFFT // 2:NFFT // 2 + self.len] = t
        self.conj = np.conj(_spectrum(padded, self.frames))
        power = np.abs(self.conj) ** 2
        self.power = _tiles(power)
        weight = _tiles(power * (film.gain ** 2)[None, :])  # a tile counts by how far it would stand out in this film
        self.weight = weight / max(1e-30, float(weight.sum()))
        self.flat = _filtered(t, film.h)

    def look(self, film: _Film, at: int) -> dict:
        """A close look at one place: the film from sample `at` on against the recording, tile by tile."""
        a = at - NFFT // 2
        seg = np.zeros(self.span, np.float32)
        lo, hi = max(0, a), min(film.n, a + self.span)
        if hi > lo:
            seg[lo - a:hi - a] = film.x[lo:hi]
        spec = _spectrum(seg, self.frames)
        norm = np.sqrt((_tiles(np.abs(spec) ** 2) + HISS) * self.power) + 1e-30
        cross = spec * self.conj
        best = None
        for d in LAGS:
            like = _tiles((cross * RAMP[d]).real if d else cross.real) / norm
            run = np.concatenate([[0.0], np.cumsum((self.weight * (like - MISS)).sum(1))])  # the best run of moments
            k1 = int((run - np.minimum.accumulate(run)).argmax())
            k0 = int(run[:k1 + 1].argmin())
            score = float(run[k1] - run[k0])
            if best is None or score > best["score"]:
                share, body = float(self.weight[k0:k1].sum()), float(self.power[k0:k1].sum())
                best = {"score": score, "first": at + d, "k0": k0, "k1": k1, "matched": share,
                        "likeness": float((self.weight[k0:k1] * like[k0:k1]).sum() / share) if share > 0 else 0.0,
                        # the same, counted by the recording's own energy: how much of what sounds there is the recording
                        "body": float((self.power[k0:k1] * like[k0:k1]).sum() / body) if body > 0 else 0.0}
        best["from"] = max(0, best["k0"] * STEP - HOP // 2)             # the part of the recording that matched
        best["to"] = min(self.len, max(best["from"] + 1, best["k1"] * STEP - HOP // 2))
        best["start"] = best["first"] + best["from"]                    # where that part starts in the film
        best["end"] = best["first"] + best["to"]
        return best


# ---------------------------------------------------------------- the search
def _rough(film: _Film, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A rough score for one stretch of the flattened recording at every place of the film: the best score in each
    12.5 ms, and the sample it is at. Scores are counted piece by piece, so one loud bang does not drown the rest."""
    slid = film.slide(t)
    cells = len(slid) // GRID
    if cells < 1:
        return np.zeros(0), np.zeros(0, int)
    grid = slid[:cells * GRID].reshape(cells, GRID)
    arg = grid.argmax(1)
    pieces = -(-len(t) // PIECE)
    size = [float(np.sqrt((t[k * PIECE:(k + 1) * PIECE].astype(np.float64) ** 2).sum())) for k in range(pieces)]
    per = PIECE // GRID
    level = np.sqrt(np.maximum(film.energy(np.arange(cells + per * pieces + 1), per), 0.0))
    norm = np.zeros(cells)
    for k in range(pieces):
        norm += size[k] * level[per * k:per * k + cells]
    some = norm[norm > 0]
    norm = np.maximum(norm, 1e-3 * float(np.median(some)) if len(some) else 1e-9)
    return grid[np.arange(cells), arg] / norm, np.arange(cells) * GRID + arg


def _peaks(score: np.ndarray, most: int) -> list[int]:
    out, score = [], score.copy()
    for _ in range(min(most, len(score))):
        i = int(score.argmax())
        if score[i] <= 0:
            break
        out.append(i)
        score[max(0, i - 2):i + 3] = -1
    return out


def _places(film: _Film, flat: np.ndarray, most: int, also: list[tuple[int, int]]) -> list[int]:
    """The places worth a close look: first-sample positions, best first. `also`: sample ranges looked at in any case."""
    chunks = max(1, int(np.ceil(len(flat) / (CHUNK * SR))))
    step = len(flat) // chunks
    got: dict[int, tuple[int, float]] = {}
    for j in range(chunks):
        a = j * step
        part = flat[a:a + step] if j < chunks - 1 else flat[a:]
        if float((part.astype(np.float64) ** 2).sum()) <= 0:
            continue
        score, where = _rough(film, part)
        if not len(score):
            continue
        idx = _peaks(score, most)
        for lo, hi in also:
            c0, c1 = max(0, (lo + a) // GRID), min(len(score), (hi + a) // GRID + 1)
            if c1 > c0:
                idx += [c0 + i for i in _peaks(score[c0:c1], 3)]
        for i in idx:
            first = int(where[i]) - a
            key = round(first / 240)
            if key not in got or score[i] > got[key][1]:
                got[key] = (first, float(score[i]))
    ranked = sorted(got.values(), key=lambda c: -c[1])
    return [first for first, _ in ranked[:2 * most + 3 * len(also)]]


def _same_place(a: dict, b: dict) -> bool:
    """Two finds of one stretch of film: the same placement seen twice (a creak also matches itself a beat later)."""
    half = 0.5 * min(a["to"] - a["from"], b["to"] - b["from"])
    return abs(a["start"] - b["start"]) < max(0.03 * SR, half)


def _looks(film: _Film, sound: _Sound, most: int, also: list[tuple[int, int]]) -> list[dict]:
    """Every place worth it, looked at closely: best first, each stretch of film only once."""
    got = sorted((sound.look(film, first) for first in _places(film, sound.flat, most, also)), key=lambda h: -h["score"])
    keep: list[dict] = []
    for h in got:
        if h["score"] > 0 and not any(_same_place(h, k) for k in keep):
            keep.append(h)
    return keep


def _moved(film: _Film, sound: _Sound, h: dict) -> float:
    """The best score this recording gets when it is moved 20 to 60 ms away from where it was found.

    A real find is sharp in time: moved that far it matches far worse. A steady note or hum is not: it fits any sound
    of its pitch, moved or not. The places tried are where the flattened recording fits the flattened film best."""
    near, far = (int(v * SR) for v in MOVED)
    part = sound.flat[h["from"]:h["to"]]
    start = h["first"] + h["from"]
    lo = max(0, start - far)
    seg = film.w[lo:start + far + len(part)]
    if len(part) < 2 or len(seg) <= len(part):
        return 0.0
    size = 1 << int(np.ceil(np.log2(len(seg) + len(part))))
    fit = np.fft.irfft(np.fft.rfft(seg, size) * np.conj(np.fft.rfft(part, size)), size)[:len(seg) - len(part) + 1]
    off = np.arange(len(fit)) - (start - lo)
    idx = np.where((np.abs(off) >= near) & (np.abs(off) <= far))[0]
    picks: list[int] = []
    for k in idx[np.argsort(fit[idx])[::-1]]:
        if all(abs(int(k) - q) > SR // 2000 for q in picks):  # half a millisecond apart
            picks.append(int(k))
            if len(picks) == MOVED_LOOKS:
                break
    return max((sound.look(film, h["first"] + int(off[k]))["score"] for k in picks), default=0.0)


DECOYS = (lambda t: t[::-1].copy(), lambda t: pitched(t, DECOY_PITCH[0]), lambda t: pitched(t, DECOY_PITCH[1]))


def search(film: _Film, x: np.ndarray, semitones: float = 0.0, hints: tuple = ()) -> tuple[list[dict], float]:
    """One recording at one pitch in one film: every place that might be it (best first, each marked "sure" or not), and
    the bar a find had to clear. `hints` are film times in seconds that get a close look whatever the rough search says.
    A place that clears the bar but is not sharp in time is marked "steady": a sound of the same pitch, not a find."""
    t = pitched(_trim(x), semitones)
    if len(t) < NFFT:
        raise ValueError("the recording is too short at this pitch")
    most = int(np.clip(LOOKS_PER_S * film.n / SR, *LOOKS))
    sound = _Sound(t, film)
    also = [(int((h - NEAR) * SR) - sound.len, int((h + NEAR) * SR)) for h in hints]
    hits = _looks(film, sound, most, also)
    wrong = 0.0
    for make in DECOYS:
        decoy = _looks(film, _Sound(make(t), film), most, also)
        wrong = max(wrong, decoy[0]["score"] if decoy else 0.0)
    bar = max(LEAST, OVER_DECOY * wrong + AND)
    for h in hits:
        over = h["score"] >= bar
        sharp = over and h["score"] >= OVER_DECOY * _moved(film, sound, h) + AND
        h.update(sure=sharp, steady=over and not sharp, pitch=float(semitones))
    return hits, bar


# ---------------------------------------------------------------- how well a find can be heard
def _share_db(likeness: float) -> float:
    """Likeness of the waves -> how many dB the recording stands over (or under) everything else in its own tiles."""
    part = min(0.99, max(0.0, likeness)) ** 2
    return float(np.clip(hearing.db(part / (1 - part)), -20, 20))


def _from_film(h: dict) -> dict:
    """What the film alone shows about a find: it surely comes through, it is probably covered, or just "there"."""
    over = _share_db(h["body"])
    status = "there, loud enough" if over >= FILM_CLEAR else "there but covered" if over < FILM_COVERED else "there"
    return {"over_db": round(over, 1), "by": "other sounds", "measured_from": "film", "status": status}


def _film_says(h: dict) -> str:
    """The status the finished film alone gives a find, whatever the tracks add."""
    seen = h if h["track"] is None else h.get("film")
    return _from_film(seen)["status"] if seen else "not heard"


class Finder:
    """One film, and its separate tracks if you have them, ready to be searched for recordings."""

    def __init__(self, film: np.ndarray, tracks: dict[str, np.ndarray] | None = None):
        self.film = _Film(film)
        self.tracks = {k: np.pad(np.asarray(y, np.float32)[:self.film.n], (0, max(0, self.film.n - len(y))))
                       for k, y in (tracks or {}).items()}
        self._ready: dict[str, _Film | None] = {}

    def _track(self, name: str) -> _Film | None:
        if name not in self._ready:
            try:
                self._ready[name] = _Film(self.tracks[name])
            except ValueError:  # a silent track
                self._ready[name] = None
        return self._ready[name]

    def _level(self, h: dict) -> dict:
        """Loud enough or covered, how far over the rest, and what the loudest other thing is."""
        home = h["track"]
        if home is None:
            return _from_film(h)
        own = hearing.plain(home)
        if h["likeness"] < SMALL_PART:  # a small part of what its own track plays there
            return {"over_db": round(_share_db(h["body"]), 1), "by": "talking" if own == "talking" else f"other {own}",
                    "measured_from": "tracks", "status": "there but covered"}
        a, b = max(0, h["start"] - SR // 20), min(self.film.n, h["end"] + SR // 20)
        so = hearing.stands_over(self.tracks[home][a:b], {k: y[a:b] for k, y in self.tracks.items() if k != home}, SR)
        if so is None:
            return {**_from_film(h), "measured_from": "tracks"}
        return {"over_db": round(so["over_db"], 1), "by": so["by"], "measured_from": "tracks",
                "status": "there but covered" if so["over_db"] < hearing.SOUND_COVERED else "there, loud enough"}

    def look_for(self, x: np.ndarray, pitches: tuple = (0.0,), hints: tuple = ()) -> tuple[list[dict], dict]:
        """Every place this recording is at, in time order, and how hard the search was.

        Each place: at, until (seconds), pitch, likeness (0 to 1), matched (the share of the recording that was found),
        status, over_db, by, measured_from, in_film, and with separate tracks also in_track, and film_status: what
        the finished film alone says about it ("not heard" when only a track shows it)."""
        found: list[dict] = []
        steady: list[dict] = []
        bar = 0.0
        for semi in pitches:
            hits, b = search(self.film, x, semi, hints)
            bar = max(bar, b)
            found += [dict(h, in_film=True, track=None) for h in hits if h["sure"]]
            steady += [h for h in hits if h["steady"]]
        for name in self.tracks:
            track = self._track(name)
            if track is None:
                continue
            for semi in pitches:
                hits = search(track, x, semi, hints)[0]
                steady += [h for h in hits if h["steady"]]
                for h in (h for h in hits if h["sure"]):
                    seen = [f for f in found if f["track"] is None and _same_place(f, h)]
                    found = [f for f in found if not any(f is s for s in seen)]
                    found.append(dict(h, in_film=bool(seen), track=name,
                                      film=max(seen, key=lambda s: s["score"]) if seen else None))
        keep: list[dict] = []
        for h in sorted(found, key=lambda h: -h["score"]):  # one stretch found at two pitches or in two tracks: the better
            if not any(_same_place(h, k) for k in keep):
                keep.append(h)
        out = [{"at": round(h["start"] / SR, 3), "until": round(h["end"] / SR, 3), "pitch": h["pitch"],
                "likeness": round(h["likeness"], 2), "matched": round(min(1.0, h["matched"]), 2), **self._level(h),
                "in_film": h["in_film"],
                **({"in_track": h["track"], "film_status": _film_says(h)} if self.tracks else {})}
               for h in sorted(keep[:MOST_MOMENTS], key=lambda h: h["start"])]
        same: list[float] = []  # a sound of the same pitch, where nothing was found for sure
        for h in sorted(steady, key=lambda h: -h["score"]):
            at = round(h["start"] / SR, 1)
            if not any(_same_place(h, k) for k in keep) and all(abs(at - t) > NEAR for t in same):
                same.append(at)
        return out, {"bar": round(bar, 3), "look_alike": bool(bar >= LOOK_ALIKE), "more": max(0, len(keep) - MOST_MOMENTS),
                     "same_pitch": sorted(same[:8])}


def touches(m: dict, at: float, until: float | None = None) -> bool:
    """Is this find at the time you gave? It may start a second early or late, or be playing right through it."""
    return m["at"] - NEAR <= (at if until is None else until) and m["until"] + NEAR >= at


# ---------------------------------------------------------------- words for a find
def fix_for(m: dict) -> str:
    """The plain fix for a covered recording: how much to raise it, or what to turn down."""
    named = m["measured_from"] == "tracks" and not m["by"].startswith("other ")
    n = int(round((hearing.SOUND_AIM if named else FILM_CLEAR) - m["over_db"]))
    lower = ("move it off the talking" if m["by"] == "talking" else
             "lower what plays over it here" if m["by"] == "other sounds" else f"lower the {m['by']} here")
    return (f"raise it by more than {hearing.SOUND_RAISE[1]} dB, or {lower}" if n > hearing.SOUND_RAISE[1]
            else f"raise it about {max(hearing.SOUND_RAISE[0], n)} dB, or {lower}")


def say(m: dict) -> tuple[str, str | None]:
    """A find in plain words: why it got its status, and the fix if it needs one."""
    home = f"in the {hearing.plain(m['in_track'])} track" if m.get("in_track") else "in the film"
    said = f"your recording is {home} at {listen.clock(m['at'])}"
    if m["matched"] < 0.8:
        said += f" (about {max(1, round(100 * m['matched']))}% of it: the rest is cut off or covered)"
    only = "" if m["in_film"] else ". EARS finds it only in that track, not in the finished film"
    over = m["over_db"]
    level = f"is {abs(over):.0f} dB under" if over < 0 else f"stands only {over:.0f} dB over"
    if m["measured_from"] == "film":  # the film alone: sure when it is clear, an estimate when it is not
        if m["status"] == "there, loud enough":
            return f"{said}, and it comes through: it is the main thing that sounds there in its own pitch range", None
        if m["status"] == "there":
            return (f"{said}. Other sounds are about as loud as it there, so the film alone does not show how well it "
                    "comes through: give the separate tracks for that, or check it by ear"), None
        return (f"{said}, but it seems covered: in its own pitch range it is about {abs(over):.0f} dB under everything "
                "else there. From the film alone this is an estimate (echo on the sound reads the same way): the "
                "separate tracks give the firm answer"), fix_for(m)
    if m["by"].startswith("other ") or not m.get("in_track"):  # a small part of what its own track plays there
        return (f"{said}, but it is a small part of what sounds there: the {m['by']} cover it (in its own pitch range it "
                f"{level} them){only}"), fix_for(m)
    if m["status"] == "there, loud enough":
        return f"{said}, and that track stands {over:.0f} dB over everything else there{only}", None
    return (f"{said}, but in the film the {m['by']} covers it: in its own pitch range that track {level} "
            f"everything else there{only}", fix_for(m))


def not_found(name: str, tracks: bool, info: dict, at: float | None = None) -> str:
    """Why a recording was not found, as far as EARS can tell."""
    where = "" if at is None else f" at {listen.clock(at)}"
    piece = "" if info.get("piece") else "only a small piece of it, "
    how = f"another pitch or speed, {piece}played backwards, heavy echo"
    said = (f"EARS finds \"{name}\" in none of the tracks{where}: it is missing, or it went in changed ({how})" if tracks else
            f"EARS did not find \"{name}\"{where} in the film. It is missing, or changed ({how}), or buried too deep to tell")
    if info.get("look_alike"):
        said += (". This recording looks like other sounds in the film (a short click or a low thump does), so EARS needs a "
                 "clean copy to be sure and can miss it")
    return said + same_pitch(info)


def same_pitch(info: dict) -> str:
    """Where a sound of the recording's pitch plays that EARS cannot call a find."""
    if not info.get("same_pitch"):
        return ""
    return (". A sound of the same pitch is at " + ", ".join(listen.clock(t) for t in info["same_pitch"][:4])
            + ", but EARS cannot tell if it is your recording: a steady note or hum looks like any other sound of its pitch")


# ---------------------------------------------------------------- the tool
def read_recordings(recordings) -> list[dict]:
    """["click.wav", {"recording": "hen.wav", "pitch": -2, "at": [10.6, 27.1], "name": "hen"}] -> one row for each.
    "part": [0.7, 1.0] says that only that piece of the file (in seconds) went into the film."""
    if isinstance(recordings, (str, Path, dict)):
        recordings = [recordings]
    if not isinstance(recordings, (list, tuple)) or not recordings:
        raise ValueError('Give the recordings to look for, for example ["click.wav"] or [{"recording": "hen.wav", "at": 13.6}].')
    if len(recordings) > MOST:
        raise ValueError(f"That is too much for one search: at most {MOST} recordings.")
    out = []
    for r in recordings:
        r = {"recording": r} if isinstance(r, (str, Path)) else r
        if not isinstance(r, dict) or not r.get("recording"):
            raise ValueError(f'A recording must look like "click.wav" or {{"recording": "click.wav"}}, not {r!r}.')
        out.append({"path": str(r["recording"]), "name": name_of(r), "pitch": read_pitch(r.get("pitch")),
                    "at": read_times(r.get("at")), "part": read_part(r.get("part"))})
    return out


def name_of(r: dict) -> str:
    """What to call a recording: the name you gave, or its file name without the folder."""
    said = re.sub(r"\s+", " ", str(r.get("name") or r.get("sound") or "")).strip()[:60]
    return said or Path(str(r["recording"])).stem[:60]


def read_pitch(pitch) -> tuple[float, ...]:
    """The pitch change the recording was given in the film, in semitones: one number or a few. None means none."""
    if pitch is None:
        return (0.0,)
    try:
        got = tuple(dict.fromkeys(float(p) for p in (pitch if isinstance(pitch, (list, tuple)) else [pitch])))
    except (TypeError, ValueError):
        got = ()
    if not got or len(got) > MOST_PITCH or any(not -24 <= p <= 24 for p in got):
        raise ValueError(f'"pitch" is the change in semitones: one number or up to {MOST_PITCH}, each from -24 to 24.')
    return got


def read_part(part) -> tuple[float, float] | None:
    """The piece of the file that went into the film: (from, to) in seconds of the file. None means the whole file."""
    if part is None:
        return None
    try:
        a, b = (float(v) for v in part)
    except (TypeError, ValueError):
        a, b = 0.0, 0.0
    if not 0 <= a < b:
        raise ValueError('"part" is the piece of the file that went in, in seconds of the file: [from, to], for example '
                         "[0.7, 1.0].")
    return a, b


def read_times(at) -> tuple[float, ...]:
    if at is None:
        return ()
    got = tuple(float(a) for a in (at if isinstance(at, (list, tuple)) else [at]))
    if any(a < 0 for a in got) or len(got) > 200:
        raise ValueError('"at" is a time in seconds, 0 or more (or a list of at most 200 times).')
    return got


def read_sound(path, t: Path, n: int, part: tuple[float, float] | None = None) -> np.ndarray:
    """A recording as 48 kHz samples: the whole file, or only the piece of it that went into the film."""
    x = sf.read(listen._wav(config.safe_path(path), t / f"recording_{n}.wav", SR), dtype="float32")[0]
    what = "a recording"
    if part:
        if part[0] * SR >= len(x):
            raise ValueError(f'"part" starts at {part[0]:g} s, but this recording lasts only {len(x) / SR:.2f} s')
        x, what = x[int(part[0] * SR):int(part[1] * SR)], "the part of a recording"
    if not SHORTEST * SR <= len(x) <= LONGEST * SR:
        raise ValueError(f"{what} must last from {SHORTEST} to {LONGEST:.0f} seconds; this one lasts {len(x) / SR:.2f}")
    if float(np.abs(x).max()) <= 0:
        raise ValueError("this recording is silent")
    return x


def read_film(src, t: Path, start=None, end=None) -> np.ndarray:
    x = sf.read(listen._wav(src, t / "film48.wav", SR, start, end), dtype="float32")[0]
    if len(x) > FILM_MOST * SR:
        raise ValueError(f"that is more than {FILM_MOST // 60} minutes: give start and end to look in a part of it")
    return x


def _loudness(x: np.ndarray) -> np.ndarray:
    m = len(x) // 480
    return (x[:m * 480].astype(np.float64).reshape(m, 480) ** 2).mean(1)


def read_tracks(tracks: dict, t: Path, film: np.ndarray, start=None, end=None) -> dict[str, np.ndarray]:
    """The separate tracks at 48 kHz, checked against the film they should belong to."""
    paths, _ = listen.track_names(tracks)
    got = {}
    for i, (name, path) in enumerate(paths.items()):
        y = sf.read(listen._wav(config.safe_path(path), t / f"track48_{i}.wav", SR, start, end), dtype="float32")[0]
        got[name] = np.pad(y[:len(film)], (0, max(0, len(film) - len(y))))
    like = hearing.matches(_loudness(np.sum(list(got.values()), axis=0)), _loudness(film))
    if like < 0.7:
        raise ValueError(f"these tracks do not seem to belong to this file (they match it {like:.2f} of 1)")
    return got


def _times(n: int) -> str:
    return "once" if n == 1 else "twice" if n == 2 else f"{n} times"


def answer(name: str, moments: list[dict], asked: tuple, tracks: bool, info: dict) -> dict:
    """One recording's result in plain words."""
    times = [m["at"] for m in moments]
    missed = [a for a in asked if not any(touches(m, a) for m in moments)]
    covered = [m for m in moments if m["status"] == "there but covered"]
    if not moments:
        said = not_found(name, tracks, info)
    else:
        more = len(times) - 8 + info.get("more", 0)
        when = ", ".join(listen.clock(t) for t in times[:8]) + (f" and {more} more" if more > 0 else "")
        said = f"\"{name}\" is there {_times(len(moments) + info.get('more', 0))}, at {when}"
        unsure = [m for m in moments if m["status"] == "there"]
        guess = " (an estimate from the film alone)" if any(m["measured_from"] == "film" for m in covered) else ""
        if covered:
            said += (". It is covered" if len(moments) == 1 else ". It is covered each time" if len(covered) == len(moments)
                     else f". {_times(len(covered)).capitalize()} it is covered") + guess + ": "
            said += "; ".join(f"at {listen.clock(m['at'])} {fix_for(m)}" for m in covered[:4])
            said += f"; and {len(covered) - 4} more" if len(covered) > 4 else ""
        elif not unsure:
            said += ", and it comes through" + (" each time" if len(moments) > 1 else "")
        if unsure:
            said += (". " + ("The film alone does not show how well it comes through" if len(moments) == 1 else
                             "The film alone does not show how well it comes through any of these times"
                             if len(unsure) == len(moments) else
                             "The film alone does not show how well it comes through at "
                             + ", ".join(listen.clock(m["at"]) for m in unsure[:6])
                             + (f" and {len(unsure) - 6} more" if len(unsure) > 6 else ""))
                     + ": give the separate tracks for that")
        hidden = sum(not m["in_film"] for m in moments)
        if hidden:
            said += f". {_times(hidden).capitalize()} EARS finds it only in the tracks, not in the finished film"
        if missed:
            said += ". Not found at " + ", ".join(listen.clock(a) for a in missed[:8])
        said += same_pitch(info)
    return {"recording": name, "found": bool(moments), "times": times, "moments": moments,
            **({"not_found_at": missed} if asked else {}), "look_alike": info.get("look_alike", False),
            "same_pitch": info.get("same_pitch", []), "answer": said + "."}


def find(media_path, recordings, *, start: float | None = None, end: float | None = None,
         tracks: dict[str, str] | None = None, progress=lambda a, b, m: None) -> dict:
    """Look for your own recordings in a film: where each one is, and whether it comes through there."""
    asks = read_recordings(recordings)
    src, off = listen._open(media_path, start, end)
    skipped: list[str] = []
    with tempfile.TemporaryDirectory(prefix="ears_match_") as tmp:
        t = Path(tmp)
        film = read_film(src, t, start, end)
        stems = None
        if tracks:
            try:
                stems = read_tracks(tracks, t, film, start, end)
            except Exception as e:
                skipped.append(f"the separate tracks were not used: {e}")
        finder = Finder(film, stems)
        out = []
        for n, ask in enumerate(asks):
            progress(n, len(asks), f"Looking for {ask['name']}")
            piece = {"part": list(ask["part"])} if ask["part"] else {}
            try:
                moments, info = finder.look_for(read_sound(ask["path"], t, n, ask["part"]), ask["pitch"],
                                                tuple(a - off for a in ask["at"]))
            except Exception as e:
                out.append({"recording": ask["name"], **piece, "found": False, "times": [], "moments": [],
                            "look_alike": False, "same_pitch": [], "answer": f"Not looked for: {e}."})
                skipped.append(f"{ask['name']}: {e}")
                continue
            for m in moments:
                m["at"], m["until"] = round(m["at"] + off, 3), round(m["until"] + off, 3)
                m["why"], m["fix"] = say(m)
            info.update(same_pitch=[round(s + off, 1) for s in info["same_pitch"]], piece=bool(piece))
            out.append({**answer(ask["name"], moments, ask["at"], bool(stems), info), **piece})
    return {"media": str(src), "from_s": off, "tracks_used": bool(stems), "results": out, "skipped": skipped,
            "label": "MEASURED", "limits": LIMITS}
