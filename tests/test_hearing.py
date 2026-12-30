"""How well a line or a sound can be heard, and words that stay the same whatever part is asked for.

Everything is measured on made-up signals: a "line" is a 1 kHz tone, "music" is noise or tones, a "click" is a short
6 kHz tone. No model runs here.
"""
import json

import numpy as np
import pytest

from ears_audio_qc import hearing, speech

SR16 = 16000


def tone(freq, start, end, amp, dur, sr=SR16):
    t = np.arange(int(dur * sr)) / sr
    x = np.sin(2 * np.pi * freq * t) * amp
    x[:int(start * sr)] = 0
    x[int(end * sr):] = 0
    return x.astype(np.float32)


def noise(lo, hi, start, end, rms, dur, sr=SR16, seed=1):
    n = int(dur * sr)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    spec[(f < lo) | (f > hi)] = 0
    x = np.fft.irfft(spec, n)
    x = x / np.sqrt((x ** 2).mean()) * rms
    x[:int(start * sr)] = 0
    x[int(end * sr):] = 0
    return x.astype(np.float32)


def talk(levels_db, dur=40.0):
    """One 1.5 s "line" every 4 s, each at its own level under 0.2 full scale. Returns the samples and the lines."""
    x, lines = np.zeros(int(dur * SR16), np.float32), []
    for k, db in enumerate(levels_db):
        a = 2.0 + 4.0 * k
        x += tone(1000, a, a + 1.5, 0.2 * 10 ** (db / 20), dur)
        lines.append({"start": a, "end": a + 1.5, "text": f"line number {k} is here"})
    return x, lines


# ---------------------------------------------------------------- problem 1: a quiet line gets a warning
def test_a_line_much_quieter_than_the_others_is_flagged():
    x, lines = talk([0, 0, -7, 0, -12, 0, -18, 0])
    hearing.rate(lines, hearing.band_power(x))
    assert [line["hearing"] for line in lines] == ["clear", "clear", "clear", "clear", "hard to hear", "clear", "buried",
                                                   "clear"]
    quiet, buried, a_little = lines[4], lines[6], lines[2]
    assert quiet["quieter_than_others_db"] == pytest.approx(12, abs=0.5)
    assert "12 dB quieter than the other lines" in quiet["why"] and quiet["fix"] == "raise this line about 6 dB"
    assert buried["fix"] == "raise this line about 12 dB"
    assert "a little quieter" in a_little["why"] and a_little["fix"] is None
    assert lines[0]["why"] == "" and lines[0]["quieter_than_others_db"] == pytest.approx(0, abs=0.5)


def test_too_few_lines_to_compare_gives_no_number():
    x, lines = talk([0, -12])
    hearing.rate(lines, hearing.band_power(x))
    assert lines[1]["quieter_than_others_db"] is None and lines[1]["hearing"] == "clear"


def test_cover_is_exact_with_separate_tracks():
    voice, lines = talk([0, 0, 0, 0])
    a = lines[2]["start"]
    music = tone(800, a - 0.2, a + 1.7, 0.283, 40.0) + tone(1200, a - 0.2, a + 1.7, 0.283, 40.0)  # 6 dB over the voice
    sfx = noise(300, 3000, 0, 40, 0.001, 40.0)
    hearing.rate(lines, hearing.band_power(voice + music + sfx), voice=hearing.band_power(voice),
                 bed=hearing.band_power(music + sfx), parts={"music": hearing.band_power(music), "sfx": hearing.band_power(sfx)},
                 exact=True)
    covered = lines[2]
    assert covered["hearing"] == "buried" and covered["covered_by"] == "music"
    assert covered["over_bed_db"] == pytest.approx(-6, abs=0.7) and covered["cover_from"] == "separate tracks"
    assert "the music is louder than the voice here" in covered["why"]
    assert covered["fix"] == "raise this line about 12 dB, or lower the music here by the same"
    assert lines[0]["hearing"] == "clear" and lines[0]["over_bed_db"] > 20


def test_an_estimate_has_to_be_worse_before_it_counts():
    line = {"text": "one two three four five", "quieter_than_others_db": 0.0, "word_confidence": 0.9}
    exact = {**line, "over_bed_db": -1.0}
    hearing.judge(exact, exact=True)
    guess = {**line, "over_bed_db": -1.0}  # an estimate from a Demucs split scatters by a few dB
    hearing.judge(guess, exact=False)
    worse = {**line, "over_bed_db": -4.0}
    hearing.judge(worse, exact=False)
    assert (exact["hearing"], guess["hearing"], worse["hearing"]) == ("buried", "clear", "buried")
    assert "almost as loud as the voice" in guess["why"] and guess["fix"] is None


def test_unsure_words_and_a_second_listen_are_said():
    unsure = {"text": "one two three four five", "quieter_than_others_db": 2.0, "word_confidence": 0.4}
    hearing.judge(unsure)
    assert unsure["hearing"] == "hard to hear" and "the words came out unclear" in unsure["why"]
    late = {"text": "one two", "quieter_than_others_db": 10.0, "word_confidence": 0.8, "heard_on": "second listen"}
    hearing.judge(late)
    assert late["hearing"] == "hard to hear" and "only caught on a closer second listen" in late["why"]
    assert late["fix"] == "raise this line about 4 dB"


# ---------------------------------------------------------------- problem 2: the same words from every part
def recording_with_pauses(dur=90.0, pauses=(20.0, 41.0, 63.0, 80.0)):
    x = np.random.default_rng(0).standard_normal(int(dur * SR16)).astype(np.float32) * 0.1
    for p in pauses:
        x[int(p * SR16):int((p + 0.6) * SR16)] = 0
    return x


def test_cuts_sit_in_the_quiet_moments_and_fit_one_whisper_window():
    cuts = speech.cut_points(recording_with_pauses())
    assert cuts[0] == 0.0 and cuts[-1] == 90.0
    assert [round(c) for c in cuts[1:-1]] == [20, 41, 63]
    assert all(speech.PIECE_MIN <= b - a <= speech.PIECE_MAX for a, b in zip(cuts, cuts[1:]))


def test_the_words_do_not_depend_on_the_part_asked_for(tmp_path, monkeypatch):
    truth = [{"w": f"word{k}", "start": float(k), "end": k + 0.5, "p": 0.9} for k in range(1, 90, 2)]
    asked = []

    def whisper_job(job, wav16, pieces_json, out_json, lang=None, model=None):
        pieces = json.loads(pieces_json.read_text())
        asked.append(pieces)
        return {"pieces": [{"words": [w for w in truth if a <= w["start"] < b]} for a, b in pieces], "gaps": []}
    monkeypatch.setattr(speech, "_whisper_job", whisper_job)
    x = recording_with_pauses()
    whole = speech.steady(tmp_path / "a.wav", x, tmp_path)
    part = speech.steady(tmp_path / "a.wav", x, tmp_path, 46.0, 60.0)
    every, some = asked
    assert len(every) == 4 and len(some) == 1 and some[0] in every  # the same cuts, only the piece that is needed
    words = {(w["w"], w["start"]) for w in whole["segments"][0]["words"]}
    assert {(w["w"], w["start"]) for w in part["segments"][0]["words"]} <= words
    assert [w["w"] for w in part["segments"][0]["words"] if 46 <= w["start"] < 60] == \
           [w["w"] for w in whole["segments"][0]["words"] if 46 <= w["start"] < 60]


def test_a_second_listen_keeps_only_convincing_words():
    def words(*rows):
        return [{"w": w, "p": p, **({"nsp": rest[0]} if rest else {})} for w, p, *rest in rows]
    assert [w["w"] for w in speech.keep_second(words(("wait", .7, .2), ("for", .8), ("me", .6)))] == ["wait", "for", "me"]
    assert speech.keep_second(words(("Thank", .9), ("you", .9), ("for", .9), ("watching", .9))) == []  # invented over music
    assert [w["w"] for w in speech.keep_second(words(("uh", .1), ("come", .8), ("here", .9), ("mm", .2)))] == ["come", "here"]
    assert speech.keep_second(words(("uh", .1), ("yes", .9))) == []        # one word left after trimming: too thin
    assert len(speech.keep_second(words(("no", .9)))) == 1
    assert speech.keep_second(words(("wait", .9, .8), ("there", .9))) == []  # the writer itself thinks nobody speaks
    # an unsure first word that is cut off must not hide an invented phrase
    assert speech.keep_second(words(("Thank", .2), ("you", .6), ("very", .6), ("much", .7), ("for", .6), ("coming", .6))) == []

    def timed(text, start, end, p=.8):
        said = text.split()
        step = (end - start) / len(said)
        return [{"w": w, "p": p, "start": start + i * step, "end": start + (i + 1) * step} for i, w in enumerate(said)]
    assert len(speech.keep_second(timed("you said please", 50.4, 51.9))) == 3
    assert speech.keep_second(timed("we hope you had a lovely time", 234.31, 234.43)) == []   # seven words in a blink
    assert speech.keep_second(timed("we hope you had a lovely time", 281.9, 282.75)) == []    # still faster than anyone talks
    assert len(speech.keep_second(timed("we hope you had a lovely time", 281.9, 283.6))) == 7


def test_numbers_are_said_as_words():
    assert speech.say_number(400) == ["four", "hundred"]
    assert speech.say_number(12506) == ["twelve", "thousand", "five", "hundred", "six"]
    assert speech.say_number(15) == ["fifteen"] and speech.say_number(21) == ["twenty", "one"]


# ---------------------------------------------------------------- problem 5: covered, or not there?
def test_a_sound_is_only_covered_where_the_pitch_is_shared():
    sr = 48000
    click = tone(6000, 0.4, 0.55, 0.2, 1.0, sr)
    low_music = tone(200, 0, 1.0, 0.5, 1.0, sr)                 # much louder, but far from the click's pitch
    hiss = noise(5000, 7000, 0, 1.0, 0.2, 1.0, sr)              # as loud as the click, in the click's own pitch range
    free = hearing.stands_over(click, {"music": low_music}, sr)
    hidden = hearing.stands_over(click, {"music": low_music, "ambience": hiss}, sr)
    assert free["over_db"] > 20
    assert hidden["over_db"] < hearing.SOUND_COVERED and hidden["by"] == "background sound"
    assert hearing.stands_over(np.zeros(sr, np.float32), {"music": low_music}, sr) is None  # nothing sounds


def test_a_loud_sound_in_a_small_part_of_the_pitch_range_does_not_cover_the_whole_sound():
    sr = 48000
    click = tone(2000, 0.4, 0.55, 0.4, 1.0, sr) + tone(6000, 0.4, 0.55, 0.1, 1.0, sr)  # most of it sits at 2 kHz
    hiss = noise(5000, 7000, 0, 1.0, 0.9, 1.0, sr)                                      # very loud, but only around 6 kHz
    mostly_free = hearing.stands_over(click, {"ambience": hiss}, sr)
    all_under = hearing.stands_over(tone(6000, 0.4, 0.55, 0.4, 1.0, sr), {"ambience": hiss}, sr)
    assert mostly_free["over_db"] > hearing.SOUND_COVERED  # each part of the sound counts once, however loud its cover
    assert all_under["over_db"] < 0


def test_rise_tells_a_new_sound_from_a_steady_bed_and_from_silence():
    sr = 48000
    effect = tone(3000, 5.0, 5.3, 0.1, 10.0, sr)
    bed = noise(100, 8000, 0, 10, 0.05, 10.0, sr)
    assert hearing.rise(effect, sr, 5.0, 5.3)["rise_db"] > hearing.RISE
    assert abs(hearing.rise(bed, sr, 5.0, 5.3)["rise_db"]) < 3
    assert hearing.rise(effect, sr, 8.0, 8.3)["level_db"] < hearing.SILENT_DB


def test_tracks_of_another_recording_do_not_match():
    voice, _ = talk([0, 0, 0, 0])
    other = tone(1000, 5.0, 9.0, 0.2, 40.0) + tone(1000, 20.0, 30.0, 0.2, 40.0)
    bed = noise(300, 3000, 0, 40, 0.002, 40.0)
    mix = hearing.band_power(voice + bed)
    assert hearing.matches(hearing.band_power(voice + bed), mix) > 0.95
    assert hearing.matches(hearing.band_power(other + bed), mix) < 0.7
