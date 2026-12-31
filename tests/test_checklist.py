"""The checklist check and the before and after check.

The films here are made up: a spoken "line" is a 1 kHz tone, "music" is noise, a "click" is a short 6 kHz tone. The
word-writer and the sound finder are replaced by fakes, so no model runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import SR, needs_ffmpeg, write
from test_hearing import noise, tone

from ears_audio_qc import checklist, cli, listen, speech

DUR = 30.0


def said(lines):
    """A fake word-writer's answer: every line's words spread over its 1.5 s."""
    words = []
    for text, start, _ in lines:
        ws = text.split()
        step = 1.5 / len(ws)
        words += [{"w": w, "start": start + k * step, "end": start + (k + 0.8) * step, "p": 0.9} for k, w in enumerate(ws)]
    return {"segments": [{"words": words}]}


def film(lines):
    return sum(tone(1000, a, a + 1.5, amp, DUR, SR) for _, a, amp in lines)


# ---------------------------------------------------------------- what is needed
def test_needs_are_read_and_checked():
    rows = checklist.read_needs([{"sound": "a click", "at": [1, 2.5]}, "a knock",
                                 {"line": "Wait   for me", "at": 3, "until": 4}])
    assert [(r["need"], r["what"], r["at"], r["until"]) for r in rows] == [
        ("sound", "a click", 1.0, None), ("sound", "a click", 2.5, None), ("sound", "a knock", None, None),
        ("line", "Wait for me", 3.0, 4.0)]
    for bad in ([], [{"line": "..."}], [{"sound": "a click", "at": 5, "until": 4}], [{"sound": ""}], ["a click"] * 201):
        with pytest.raises(ValueError):
            checklist.read_needs(bad)


def test_the_command_line_reads_needs(tmp_path):
    (tmp_path / "needs.json").write_text(json.dumps([{"sound": "rain"}]), encoding="utf-8")
    a = argparse.Namespace(needs=str(tmp_path / "needs.json"), line=["Please close the door@20-22", "Wait"],
                           sound=["a door creak@12.5", "a click@3,8.5", "footsteps@30-32", "an @ sign beep", "a knock"])
    assert cli.needs_from(a) == [
        {"sound": "rain"}, {"sound": "a door creak", "at": [12.5]}, {"sound": "a click", "at": [3.0, 8.5]},
        {"sound": "footsteps", "at": 30.0, "until": 32.0}, {"sound": "an @ sign beep"}, {"sound": "a knock"},
        {"line": "Please close the door", "at": 20.0, "until": 22.0}, {"line": "Wait"}]


# ---------------------------------------------------------------- finding a line in what was heard
HEARD = [{"start": 0.0, "end": 3.0, "text": "The market opens at dawn and"},
         {"start": 3.0, "end": 6.0, "text": "closes when 400 lanterns are lit"},
         {"start": 8.0, "end": 9.0, "text": "Is anyone there?"},
         {"start": 12.0, "end": 12.5, "text": "Wait."}]


def test_a_line_is_found_wherever_the_writer_broke_its_lines():
    hit = checklist.find_line("The market opens at dawn, and closes when four hundred lanterns are lit.", HEARD)
    assert hit["share"] == 1.0 and len(hit["lines"]) == 2 and (hit["start"], hit["end"]) == (0.0, 6.0)
    digits = checklist.find_line("closes when four hundred lanterns are lit", HEARD)  # the writer wrote "400"
    assert digits["share"] == 1.0 and digits["heard_as"] == "closes when 400 lanterns are lit"
    assert checklist.find_line("Is any one there", HEARD)["share"] >= 0.8       # two words written as one
    assert checklist.find_line("The bakery burned down last night", HEARD) is None
    assert checklist.find_line("Late", HEARD) is None                           # one word must really be that word


def test_a_time_narrows_where_a_line_may_be():
    assert checklist.find_line("Wait", HEARD, at=12.2)["start"] == 12.0
    assert checklist.find_line("Wait", HEARD, at=40.0) is None
    assert checklist.find_line("Wait", HEARD)["start"] == 12.0


def test_film_only_forgets_what_only_tracks_can_show():
    line = {"text": "one two three four", "quieter_than_others_db": 0.0, "over_bed_db": -6.0, "covered_by": "music",
            "cover_from": "separate tracks", "hearing": "buried", "word_confidence": 0.9}
    (flat,) = checklist.film_only([line])
    assert flat["hearing"] == "clear" and "over_bed_db" not in flat and line["hearing"] == "buried"


# ---------------------------------------------------------------- the checklist, film alone
@needs_ffmpeg
def test_checklist_without_tracks(tmp_path, monkeypatch):
    lines = [("Please close the door.", 2.0, 0.2), ("We are out of milk.", 6.0, 0.2), ("The kettle is on.", 10.0, 0.2),
             ("See you at nine.", 14.0, 0.2), ("Mind the wet floor.", 18.0, 0.05)]  # the last one is 12 dB quieter
    x = film(lines)
    media = write(tmp_path / "film.wav", np.stack([x, x], 1))
    monkeypatch.setattr(speech, "steady", lambda wav16, *a, **k: said(lines))

    def finder(wav48, phrases, t):
        s = np.full((len(phrases), int(DUR * 25)), -5.0)
        s[phrases.index("a door slam"), 198:204] = 7.0  # heard at 8 s
        s[phrases.index("a tap running"), 398:404] = 6.0  # fits well at 16 s...
        for wording in listen.PHRASES["rain"]:
            s[phrases.index(wording), 398:404] = 8.0     # ...but rain fits even better
        return s, None
    monkeypatch.setattr(listen, "_finder", finder)
    r = checklist.check(media, [{"sound": "a door slam", "at": 8.0}, {"sound": "a dog barking", "at": 12.0},
                                {"line": "Mind the wet floor", "at": 18}, {"line": "Please close the door"},
                                {"line": "Nobody locked the garden gate", "at": 25.0}, {"sound": "a tap running", "at": 16.0},
                                {"sound": "a tap running"}])
    slam, dog, quiet, door, made_up, tap, tap_anywhere = r["items"]
    assert tap["status"] == "there but unclear" and "fits rain even better" in tap["why"] and tap["recognised"] == "no"
    assert tap_anywhere["status"] == "not heard"   # without a time, a look-alike is never taken as a hint
    assert slam["status"] == "heard clearly" and slam["heard_at"] == pytest.approx(8.0, abs=0.3) and slam["fix"] is None
    assert dog["status"] == "not heard" and "missing or covered" in dog["why"] and "separate tracks" in dog["fix"]
    assert quiet["status"] == "there but quiet" and quiet["fix"] == "raise this line about 6 dB"
    assert quiet["numbers"]["quieter_than_others_db"] == pytest.approx(12, abs=0.7)
    assert door["status"] == "heard clearly" and door["heard_as"] == "Please close the door."
    assert made_up["status"] == "not heard" and "did not hear any words at 0:25.0" in made_up["why"]
    assert r["counts"] == {"heard clearly": 2, "there but quiet": 1, "there but unclear": 1, "not heard": 3}
    assert r["tracks_used"] is False and "in_film" not in slam and "raise this line about 6 dB" in r["summary"]
    # one sentence for each fix, naming everything it is for
    assert r["summary"] == (
        '7 needed: 2 heard clearly, 1 there but quiet, 1 there but unclear, 3 not heard. '
        'To fix: "a dog barking" at 0:12.0, "Nobody locked the garden gate" at 0:25.0 and "a tap running": '
        'give the separate tracks so EARS can tell missing from covered, or check it by ear. '
        '"Mind the wet floor" at 0:18.0: raise this line about 6 dB. '
        '"a tap running" at 0:16.0: check it by ear; with the separate tracks EARS could measure it.')


# ---------------------------------------------------------------- the checklist, with the separate tracks
def tracks_film(tmp_path):
    lines = [("Please close the door.", 2.0, 0.2), ("We are out of milk.", 8.0, 0.2), ("The kettle is on.", 17.0, 0.2),
             ("See you at nine.", 22.0, 0.2), ("Mind the wet floor.", 26.0, 0.04)]
    voice = film(lines)
    music = (noise(100, 8000, 0, DUR, 0.004, DUR, SR)                # a quiet bed all through
             + noise(5000, 7000, 11.5, 13.5, 0.2, DUR, SR, seed=2)   # loud, in the click's pitch range
             + tone(800, 21.8, 23.7, 0.283, DUR, SR) + tone(1200, 21.8, 23.7, 0.283, DUR, SR))  # louder than line 4
    sfx = tone(6000, 5.0, 5.15, 0.2, DUR, SR) + tone(6000, 12.5, 12.65, 0.2, DUR, SR) + tone(3000, 20.0, 20.15, 0.2, DUR, SR)
    mix = voice + music + sfx
    paths = {name: write(tmp_path / f"{name}.wav", y) for name, y in (("voice", voice), ("music", music), ("sfx", sfx))}
    return write(tmp_path / "film.wav", np.stack([mix, mix], 1)), paths, lines


def fake_ears(monkeypatch, lines, clicks=(5.0, 12.5)):
    """The word-writer misses the last line in the film and hears it in the voice track. The finder hears nothing in the
    film, and recognises the clicks in the sound effects track heard alone (the second track of the joined file)."""
    monkeypatch.setattr(speech, "steady",
                        lambda wav16, *a, **k: said(lines if Path(wav16).name == "voice16.wav" else lines[:4]))
    one = -(-(int(DUR * SR) + 3 * SR) // checklist.STEP) * checklist.STEP // 1920  # frames each track takes

    def finder(wav48, phrases, t):
        if Path(wav48).name != "all.wav":
            return np.full((len(phrases), int(DUR * 25)), -5.0), None
        s = np.full((len(phrases), 2 * one), -5.0)
        for at in clicks:
            s[phrases.index("a click"), one + int(at * 25) - 1:one + int(at * 25) + 5] = 7.0
        return s, None
    monkeypatch.setattr(listen, "_finder", finder)


@needs_ffmpeg
def test_checklist_with_tracks_tells_covered_from_missing(tmp_path, monkeypatch):
    media, paths, lines = tracks_film(tmp_path)
    fake_ears(monkeypatch, lines)
    r = checklist.check(media, [{"sound": "a click", "at": [5.0, 12.5, 16.0, 20.0]}, {"line": "See you at nine"},
                                {"line": "Mind the wet floor", "at": 26}, {"line": "Nobody locked the garden gate", "at": 14.0}],
                        tracks=paths)
    assert r["tracks_used"] is True and r["skipped"] == []
    free, covered, gone, odd, under_music, quiet, made_up = r["items"]
    assert free["status"] == "there, loud enough" and free["fix"] is None and free["recognised"] == "alone"
    assert "not a fault in your mix" in free["why"] and free["numbers"]["in_track"] == "sfx"
    assert covered["status"] == "there but covered" and covered["numbers"]["loudest_other"] == "music"
    assert covered["numbers"]["over_the_rest_db"] < 6 and "lower the music here" in covered["fix"]
    assert gone["status"] == "missing" and "the sound effects track is silent there" in gone["why"]
    assert odd["status"] == "there but unclear" and odd["recognised"] == "no" and "clearer recording" in odd["fix"]
    assert under_music["status"] == "there but covered"
    assert under_music["fix"] == "raise this line about 12 dB, or lower the music here by the same"
    assert quiet["status"] == "there but quiet" and quiet["fix"] == "raise this line about 8 dB"
    assert "in the voice track alone, but not in the film" in quiet["why"]
    assert made_up["status"] == "missing" and "the voice track is silent there" in made_up["why"]
    # what the film alone would have said: the base for a fair before and after
    assert [i["in_film"] for i in r["items"]] == ["not heard"] * 4 + ["heard clearly", "not heard", "not heard"]


@needs_ffmpeg
def test_a_sound_without_a_time_is_never_taken_from_one_track_alone(tmp_path, monkeypatch):
    media, paths, lines = tracks_film(tmp_path)
    fake_ears(monkeypatch, lines)
    (item,) = checklist.check(media, [{"sound": "a click"}], tracks=paths)["items"]
    assert item["status"] == "not heard" and "Give the time" in item["why"]


@needs_ffmpeg
def test_tracks_of_another_film_are_not_used(tmp_path, monkeypatch):
    media, paths, lines = tracks_film(tmp_path)
    fake_ears(monkeypatch, lines)
    other = {"voice": write(tmp_path / "v2.wav", tone(1000, 4.0, 7.0, 0.2, DUR, SR) + tone(1000, 19.0, 21.0, 0.2, DUR, SR)),
             "music": write(tmp_path / "m2.wav", noise(100, 8000, 0, DUR, 0.004, DUR, SR, seed=5))}
    r = checklist.check(media, [{"sound": "a click", "at": 5.0}], tracks=other)
    assert r["tracks_used"] is False and "do not seem to belong to this file" in r["skipped"][0]
    assert r["items"][0]["status"] == "not heard"


@needs_ffmpeg
def test_something_buried_deep_in_its_track_is_not_called_there(tmp_path, monkeypatch):
    """A sound EARS does not recognise, and that sits more than 6 dB under the rest in its own pitch range, cannot be
    heard: that is "not heard", not "something is there"."""
    lines = [("Please close the door.", 2.0, 0.2), ("We are out of milk.", 8.0, 0.2)]
    voice = film(lines)
    music = noise(100, 8000, 0, DUR, 0.004, DUR, SR) + noise(5000, 7000, 11.5, 13.5, 0.2, DUR, SR, seed=2)
    sfx = tone(6000, 12.5, 12.65, 0.05, DUR, SR) + tone(6000, 20.0, 20.15, 0.05, DUR, SR)  # a quiet tick: under hiss, and alone
    mix = voice + music + sfx
    paths = {name: write(tmp_path / f"{name}.wav", y) for name, y in (("voice", voice), ("music", music), ("sfx", sfx))}
    media = write(tmp_path / "film.wav", np.stack([mix, mix], 1))
    fake_ears(monkeypatch, lines, clicks=())
    buried, alone = checklist.check(media, [{"sound": "a bell", "at": 12.5}, {"sound": "a bell", "at": 20.0}],
                                    tracks=paths)["items"]
    assert buried["status"] == "not heard" and "only has something buried there" in buried["why"]
    assert buried["numbers"]["over_the_rest_db"] < checklist.FAINT and "raise it by 12 dB or more" in buried["fix"]
    assert alone["status"] == "there but unclear" and "so it is not covered" in alone["why"]


# ---------------------------------------------------------------- before and after
def heard(*lines, sounds=()):
    return {"lines": [{"start": a, "end": a + 1.5, "text": text, "hearing": h, "why": f"why {h}", "fix": f"fix {h}"}
                      for text, a, h in lines],
            "heard": [{"sound": s, "at": at, "sure": "clear"} for s, at in sounds], "all_through": [], "skipped": []}


def two_versions(tmp_path, monkeypatch, before, after, checks=None):
    old, new = tmp_path / "old.wav", tmp_path / "new.wav"
    old.write_bytes(b"")
    new.write_bytes(b"")
    monkeypatch.setattr(listen, "listen", lambda path, **k: before if Path(path).name == "old.wav" else after)
    monkeypatch.setattr(checklist, "_loudness", lambda path: {})
    if checks:
        monkeypatch.setattr(checklist, "check", lambda path, needs, **k: {
            "items": checks[0] if Path(path).name == "old.wav" else checks[1], "skipped": []})
    return str(old), str(new)


def test_before_and_after_says_what_got_better_and_worse(tmp_path, monkeypatch):
    old, new = two_versions(
        tmp_path, monkeypatch,
        heard(("Mind the wet floor.", 2.0, "hard to hear"), ("See you at nine.", 6.0, "clear"),
              ("And bring the old map.", 10.0, "clear"), sounds=[("knocking", 4.0)]),
        heard(("Mind the wet floor.", 2.0, "clear"), ("See you at nine.", 6.0, "buried"), sounds=[("thunder", 12.0)]))
    r = checklist.compare(old, new)
    assert r["verdict"] == "mixed"
    assert len(r["better"]) == 1 and "Mind the wet floor" in r["better"][0] and "now clear" in r["better"][0]
    assert len(r["worse"]) == 1 and "See you at nine" in r["worse"][0] and "now buried" in r["worse"][0]
    assert r["words_only_before"] == [{"at": 10.0, "words": "and bring the old map"}]
    assert "EARS now hears thunder at 0:12.0 (clear)" in r["changed"]
    assert "EARS no longer hears knocking at 0:04.0" in r["changed"]
    assert r["summary"].startswith("Some things got better and some got worse. Better:")


def test_nothing_changed_is_said_plainly(tmp_path, monkeypatch):
    same = heard(("See you at nine.", 6.0, "clear"))
    old, new = two_versions(tmp_path, monkeypatch, same, same)
    r = checklist.compare(old, new)
    assert r["verdict"] == "same" and r["better"] == r["worse"] == r["still_a_problem"] == []


def test_there_is_less_than_loud_enough_but_it_is_no_problem(tmp_path, monkeypatch):
    """"there": your recording is in the film, and the film alone cannot show how well it comes through."""
    hen = {"need": "sound", "what": "hen", "at": 5.0}
    bell = {"need": "sound", "what": "bell", "at": 9.0}
    horn = {"need": "sound", "what": "horn", "at": 12.0}
    before = [{**hen, "status": "there but covered", "why": "?", "fix": "raise it about 6 dB"},
              {**bell, "status": "there", "why": "?", "fix": None}, {**horn, "status": "there", "why": "?", "fix": None}]
    after = [{**hen, "status": "there", "why": "?", "fix": None},
             {**bell, "status": "there, loud enough", "why": "?", "fix": None},
             {**horn, "status": "there", "why": "?", "fix": None}]
    old, new = two_versions(tmp_path, monkeypatch, heard(), heard(), checks=(before, after))
    r = checklist.compare(old, new, needs=[hen, bell, horn])
    assert [n["change"] for n in r["needs"]] == ["better", "better", "same"]
    assert r["still_a_problem"] == [] and r["verdict"] == "better"
    assert checklist.sum_up(after, {"there, loud enough": 1, "there": 2}) == "3 needed: 1 there, loud enough, 2 there."
    assert checklist.sum_up(before, {"there": 2, "there but covered": 1}) == (
        '3 needed: 2 there, 1 there but covered. To fix: "hen" at 0:05.0: raise it about 6 dB.')


def test_tracks_for_one_version_only_do_not_fake_an_improvement(tmp_path, monkeypatch):
    click = {"need": "sound", "what": "a click", "at": 5.0}
    bell = {"need": "sound", "what": "a bell", "at": 9.0}
    bang = {"need": "sound", "what": "a bang", "at": 12.0}
    horn = {"need": "sound", "what": "a horn", "at": 15.0}
    before = [{**n, "status": "not heard", "why": "?", "fix": "give the tracks"} for n in (click, bell, bang, horn)]
    after = [{**click, "status": "there, loud enough", "in_film": "not heard", "why": "it stands 12 dB over the rest",
              "fix": None},
             {**bell, "status": "heard clearly", "in_film": "heard clearly", "why": "EARS hears it", "fix": None},
             {**bang, "status": "there but covered", "in_film": "not heard", "why": "the music covers it",
              "fix": "raise it about 6 dB"},
             {**horn, "status": "not heard", "in_film": "not heard", "why": "?", "fix": "check the time"}]
    old, new = two_versions(tmp_path, monkeypatch, heard(), heard(), checks=(before, after))
    r = checklist.compare(old, new, needs=[click, bell, bang, horn], tracks_after={"voice": "v.wav", "music": "m.wav"})
    assert [(n["what"], n["before"], n["after"], n["change"]) for n in r["needs"]] == [
        ("a click", "not heard", "not heard", "same"), ("a bell", "not heard", "heard clearly", "better"),
        ("a bang", "not heard", "not heard", "same"), ("a horn", "not heard", "not heard", "same")]
    assert r["needs"][0]["tracks_say"] == "there, loud enough" and len(r["tracks_say"]) == 2
    assert r["verdict"] == "better" and len(r["better"]) == 1 and "a bell" in r["better"][0]
    # what the tracks show to be fine is not a problem; what they show to be covered comes with its fix
    assert r["still_a_problem"] == [
        '"a bang" at 0:12.0: still not heard in the film; its tracks say: there but covered (raise it about 6 dB)',
        '"a horn" at 0:15.0: still not heard (check the time)']
    assert "Only the after version came with separate tracks" in r["summary"]
    # with tracks for both versions, the full answers are compared
    monkeypatch.setattr(checklist, "check", lambda path, needs, **k: {
        "items": [{**click, "status": "there but covered", "in_film": "not heard", "why": "?", "fix": "raise it"}]
        if Path(path).name == "old.wav" else after[:1], "skipped": []})
    both = checklist.compare(old, new, needs=[click], tracks_before={"voice": "v", "music": "m"},
                             tracks_after={"voice": "v", "music": "m"})
    assert both["needs"][0]["change"] == "better" and both["tracks_say"] == []


# ---------------------------------------------------------------- doubtful lines, asked again of the voice track
def _line(text, start, end, p=0.3, **more):
    ws = text.split()
    step = (end - start) / len(ws)
    w = [{"w": x, "start": start + k * step, "end": start + (k + 1) * step, "p": p} for k, x in enumerate(ws)]
    return {"text": text, "start": start, "end": end, "_w": w, **more}


def _doubted():
    return _line("zorvan pass come tomorrow", 1.0, 3.0, hearing="hard to hear", why="the words came out unclear",
                 fix="check it", over_bed_db=20.0, quieter_than_others_db=1.0, cover_from="separate tracks")


def test_a_doubt_that_the_voice_alone_shares_is_not_blamed_on_the_mix():
    lines = [_doubted()]
    listen.settle_doubts(lines, [_line("Zorvan pass, come tomorrow.", 1.0, 3.0)])
    assert lines[0]["hearing"] == "clear" and lines[0]["fix"] is None


@pytest.mark.parametrize("alone", [_line("zorvan pass come tomorrow", 1.0, 3.0, p=0.9),   # sure alone: the mix hurts
                                   _line("the door is open now", 1.0, 3.0),           # other words alone
                                   _line("zorvan pass come tomorrow", 9.0, 11.0)])        # not at that time
def test_a_doubt_stays_when_the_voice_alone_does_better_or_differs(alone):
    lines = [_doubted()]
    listen.settle_doubts(lines, [alone])
    assert lines[0]["hearing"] == "hard to hear"


@pytest.mark.parametrize("change", [{"over_bed_db": 2.0}, {"quieter_than_others_db": 12.0}, {"cover_from": "estimate"}])
def test_only_a_free_line_in_real_tracks_is_asked_again(change):
    line = {**_doubted(), **change}
    listen.settle_doubts([line], [_line("zorvan pass come tomorrow", 1.0, 3.0)])
    assert line["hearing"] == "hard to hear"


def test_a_short_line_the_voice_alone_hears_is_cleared_only_when_nothing_covers_it(monkeypatch):
    item = {"need": "line", "what": "Marta?", "at": 1.0, "until": None, "status": "there but unclear", "fix": "x"}
    film, alone = [_line("Martha", 1.0, 1.6)], [_line("Marta?", 1.0, 1.6)]
    for over, want in ((18.0, "there, loud enough"), (1.0, "there but unclear")):
        monkeypatch.setattr(checklist.hearing, "rate",
                            lambda every, mix, _o=over, **kw: every[-1].update(over_bed_db=_o, quieter_than_others_db=0.0))
        assert checklist._settle_on_voice(item, film, alone, None, {})["status"] == want
