"""Finding your own recording in a film.

Every sound here is made up: a "recording" is a short burst of rough noise that dies away, the "music" is a few low
tones over soft noise, the "talking" is low noise. No model runs, and no real recording is used.
"""
import argparse
import json
import re

import numpy as np
import pytest
from conftest import SR, needs_ffmpeg, write
from test_hearing import noise, tone

from ears_audio_qc import checklist, cli, hearing, listen, match

DUR = 12.0


def made_up(seed, dur=0.4):
    """A made-up one-off sound: a burst of rough noise with a sharp start that dies away. Every seed is another sound."""
    t = np.arange(int(dur * SR)) / SR
    x = noise(800, 6000, 0, dur, 1.0, dur, SR, seed=100 + seed) * np.exp(-t / 0.1) * (1 - np.exp(-t / 0.003))
    return (x / np.abs(x).max() * 0.5).astype(np.float32)


def bed(seed=3):
    """Quiet "music" all through: three low tones over soft noise."""
    return (noise(100, 8000, 0, DUR, 0.01, DUR, SR, seed=seed) + tone(220, 0, DUR, 0.04, DUR, SR)
            + tone(330, 0, DUR, 0.04, DUR, SR) + tone(440, 0, DUR, 0.03, DUR, SR))


def put(film, x, at, gain=1.0):
    i = int(at * SR)
    film[i:i + len(x)] += gain * x
    return film


def shifted(x, semitones):
    """The sound played faster or slower, the way a sampler changes its pitch."""
    return np.interp(np.arange(0, len(x) - 1, 2 ** (semitones / 12)), np.arange(len(x)), x).astype(np.float32)


def stereo(x):
    return np.stack([x, x], 1)


def chime(overtones, fade=3.0):
    """Two held notes one after the other, like a door chime: ding, dong. `overtones`: (number, loudness, phase)."""
    out = []
    for hz, dur in ((660.0, 0.5), (520.0, 0.6)):
        t = np.arange(int(dur * SR)) / SR
        x = sum(a * np.sin(2 * np.pi * hz * k * t + phase) for k, a, phase in overtones)
        out.append(x * np.exp(-fade * t) * np.minimum(1, t / 0.004) * np.minimum(1, (dur - t) / 0.02))
    x = np.concatenate(out)
    return (0.4 * x / np.abs(x).max()).astype(np.float32)


def walk():
    """A made-up "walk": six different steps in one file, each 0.3 s long and 0.4 s after the one before."""
    steps = [made_up(20 + k, 0.3) for k in range(6)]
    return steps, np.concatenate([np.concatenate([s, np.zeros(int(0.1 * SR), np.float32)]) for s in steps])


HEN, BELL, HORN = made_up(1), made_up(2), made_up(4)
CHIME = chime(((1, 1.0, 0.0), (2, 0.5, 0.0), (3, 0.25, 0.0)))
OTHER_CHIME = chime(((1, 0.7, 1.0), (2, 1.0, 2.2), (3, 0.4, 0.7), (4, 0.2, 2.9)), fade=4.0)  # the same notes, another instrument


# ---------------------------------------------------------------- found, and not found
def test_a_recording_is_found_where_it_was_put_and_nothing_else_is():
    finder = match.Finder(put(put(bed(), HEN, 3.0), HEN, 8.3, 0.5))
    found, info = finder.look_for(HEN)
    assert [m["at"] for m in found] == pytest.approx([3.0, 8.3], abs=0.005)
    assert all(m["status"] == "there, loud enough" and m["measured_from"] == "film" and m["in_film"] for m in found)
    assert found[0]["likeness"] > 0.9 and found[0]["matched"] > 0.9 and found[0]["pitch"] == 0.0
    assert info["look_alike"] is False
    # false alarms: a recording that is not in the film, and the right one played backwards, are not found
    assert finder.look_for(BELL)[0] == [] and finder.look_for(HORN)[0] == []
    assert finder.look_for(HEN[::-1].copy())[0] == []
    # a time you give does not make a find: nothing is at 6 s
    assert [m["at"] for m in finder.look_for(HEN, (0.0,), (6.0,))[0]] == pytest.approx([3.0, 8.3], abs=0.005)


def test_the_pitch_it_went_in_at_has_to_be_given():
    finder = match.Finder(put(bed(), shifted(HEN, -3.0), 5.0))
    assert finder.look_for(HEN)[0] == [] and finder.look_for(HEN, (1.0,))[0] == []
    found, _ = finder.look_for(HEN, (0.0, -3.0))
    assert len(found) == 1 and found[0]["at"] == pytest.approx(5.0, abs=0.005) and found[0]["pitch"] == -3.0


def test_a_recording_that_was_cut_short_is_found_by_the_part_that_went_in():
    steady = noise(800, 6000, 0, 0.6, 0.2, 0.6, SR, seed=9)
    (m,), _ = match.Finder(put(bed(), steady[:len(steady) // 2], 5.0)).look_for(steady)
    assert m["at"] == pytest.approx(5.0, abs=0.005) and m["until"] == pytest.approx(5.3, abs=0.05)
    assert 0.4 < m["matched"] < 0.65
    assert re.search(r"about \d+% of it: the rest is cut off or covered", match.say(m)[0])


def test_a_sound_that_looks_like_its_own_decoys_is_not_guessed():
    """A smooth tone burst sounds the same played backwards, so nothing tells a find from a look-alike: EARS says so."""
    t = np.arange(int(0.08 * SR)) / SR
    burst = (np.sin(2 * np.pi * 3000 * t) * np.hanning(len(t)) * 0.4).astype(np.float32)
    found, info = match.Finder(put(put(bed(), burst, 5.0), burst, 9.0)).look_for(burst)
    assert found == [] and info["look_alike"] is True
    assert "looks like other sounds in the film" in match.not_found("tick", False, info)


def test_a_held_note_is_not_told_from_another_note_of_its_pitch():
    """A find must be sharp in time. A held note fits any note of its pitch, wherever it is put: that is not a find."""
    for there in (OTHER_CHIME, CHIME):  # another instrument playing the same notes, and the recording itself
        found, info = match.Finder(put(bed(), there, 4.0)).look_for(CHIME)
        assert found == [] and info["same_pitch"] == [4.0]
    # nothing of that pitch in the film: nothing is said about a pitch
    assert match.Finder(put(bed(), HEN, 4.0)).look_for(CHIME) == ([], {"bar": pytest.approx(0.2, abs=0.15), "look_alike": False,
                                                                     "more": 0, "same_pitch": []})
    # a sound that is sharp in time is found next to the chime, and a wrong time given for the chime changes nothing
    finder = match.Finder(put(put(bed(), OTHER_CHIME, 4.0), HEN, 7.0))
    (hen,), info = finder.look_for(HEN)
    assert hen["at"] == pytest.approx(7.0, abs=0.005) and info["same_pitch"] == []
    assert finder.look_for(CHIME, (0.0,), (4.0, 9.0))[0] == []


# ---------------------------------------------------------------- does it come through?
def test_from_the_film_alone_covered_is_only_an_estimate():
    says = {}
    for rms in (0.0, 0.02, 0.06):  # nothing over it, something about as loud, something louder
        film = put(bed(), HEN, 5.0, 0.3)
        if rms:
            film = film + noise(700, 7000, 4.0, 7.0, rms, DUR, SR, seed=9)
        (m,), _ = match.Finder(film).look_for(HEN)
        says[rms] = (m["status"], *match.say(m))
    status, why, fix = says[0.0]
    assert status == "there, loud enough" and "it comes through" in why and fix is None
    status, why, fix = says[0.02]  # the film alone cannot tell: no verdict, and nothing to fix
    assert status == "there" and "the film alone does not show how well it comes through" in why and fix is None
    status, why, fix = says[0.06]
    assert status == "there but covered" and "it seems covered" in why and "this is an estimate" in why
    assert fix.startswith("raise it about ") and fix.endswith("or lower what plays over it here")


def tracks_film():
    """Talking, music with a loud stretch in the recording's pitch range, and an effects track with the recording at
    3 s, the recording again (quieter, under the loud music) at 8.3 s, and another sound at 6 s."""
    voice = noise(200, 3000, 1.0, 11.0, 0.01, DUR, SR, seed=5)
    music = bed() + noise(700, 7000, 7.5, 9.5, 0.06, DUR, SR, seed=6)
    sfx = put(put(put(np.zeros(int(DUR * SR), np.float32), HEN, 3.0), HEN, 8.3, 0.3), BELL, 6.0)
    return voice + music + sfx, {"voice": voice, "music": music, "sfx": sfx}


def test_the_tracks_measure_what_covers_it():
    film, tracks = tracks_film()
    (clear, under), _ = match.Finder(film, tracks).look_for(HEN)
    assert clear["status"] == "there, loud enough" and clear["measured_from"] == "tracks" and clear["in_track"] == "sfx"
    assert clear["over_db"] > hearing.SOUND_COVERED and "that track stands" in match.say(clear)[0]
    assert clear["film_status"] == "there, loud enough"  # what the finished film alone says
    assert under["status"] == "there but covered" and under["by"] == "music" and under["over_db"] < 0
    why, fix = match.say(under)
    assert "in the film the music covers it" in why and fix == "raise it by more than 12 dB, or lower the music here"


def test_a_small_part_of_its_own_track_is_covered_by_the_other_effects():
    voice = noise(200, 3000, 1.0, 11.0, 0.01, DUR, SR, seed=5)
    sfx = put(put(np.zeros(int(DUR * SR), np.float32), HEN, 5.0, 0.45), BELL, 5.0)  # a louder effect right on top of it
    (m,), _ = match.Finder(voice + bed() + sfx, {"voice": voice, "music": bed(), "sfx": sfx}).look_for(HEN)
    assert m["status"] == "there but covered" and m["by"] == "other sound effects" and m["likeness"] < match.SMALL_PART
    why, fix = match.say(m)
    assert "it is a small part of what sounds there: the other sound effects cover it" in why
    assert fix.endswith("or lower the other sound effects here")


# ---------------------------------------------------------------- the tool
def test_what_is_asked_is_read_with_plain_errors():
    assert match.read_recordings(["sounds/hen cluck.wav", {"recording": "x.wav", "name": "the  bell", "pitch": [0, -2],
                                                           "at": 4}]) == [
        {"path": "sounds/hen cluck.wav", "name": "hen cluck", "pitch": (0.0,), "at": (), "part": None},
        {"path": "x.wav", "name": "the bell", "pitch": (0.0, -2.0), "at": (4.0,), "part": None}]
    assert match.read_recordings({"recording": "walk.wav", "part": [0.8, 1.1]})[0]["part"] == (0.8, 1.1)
    for bad in ([1.1, 0.8], [0.5], "soon", [-1, 2]):
        with pytest.raises(ValueError, match="in seconds of the file"):
            match.read_part(bad)
    with pytest.raises(ValueError, match="Give the recordings"):
        match.read_recordings([])
    with pytest.raises(ValueError, match="at most 60 recordings"):
        match.read_recordings(["a.wav"] * 61)
    with pytest.raises(ValueError, match="semitones"):
        match.read_pitch(40)
    with pytest.raises(ValueError, match="time in seconds"):
        match.read_times(-1)


@needs_ffmpeg
def test_find_answers_in_plain_words(tmp_path):
    media = write(tmp_path / "film.wav", stereo(put(put(bed(), HEN, 3.0), HEN, 8.3, 0.5)))
    hen, bell = write(tmp_path / "hen.wav", HEN), write(tmp_path / "bell.wav", BELL)
    blip = write(tmp_path / "blip.wav", HEN[:480])  # a hundredth of a second: too short to look for
    r = match.find(media, [{"recording": hen, "at": [3.0, 6.0]}, bell, blip])
    here, gone, short = r["results"]
    assert here["found"] is True and here["times"] == pytest.approx([3.0, 8.3], abs=0.01) and here["not_found_at"] == [6.0]
    assert here["answer"] == '"hen" is there twice, at 0:03.0, 0:08.3, and it comes through each time. Not found at 0:06.0.'
    assert here["moments"][0]["why"].startswith("your recording is in the film at 0:03.0")
    assert here["moments"][0]["fix"] is None
    assert gone["found"] is False and gone["times"] == [] and gone["answer"].startswith('EARS did not find "bell" in the film')
    assert short["found"] is False and short["answer"].startswith("Not looked for: a recording must last from 0.05 to 60")
    assert r["skipped"] == ["blip: a recording must last from 0.05 to 60 seconds; this one lasts 0.01"]
    assert r["label"] == "MEASURED" and r["tracks_used"] is False and r["from_s"] == 0
    assert here["same_pitch"] == [] and gone["same_pitch"] == [] and short["same_pitch"] == []
    # a part of the film: the times are still times in the whole film
    part = match.find(media, [hen], start=6.0)
    assert part["results"][0]["times"] == pytest.approx([8.3], abs=0.01) and part["from_s"] == 6.0


@needs_ffmpeg
def test_find_says_when_only_a_sound_of_the_same_pitch_is_there(tmp_path):
    media = write(tmp_path / "film.wav", stereo(put(put(bed(), OTHER_CHIME, 4.0), HEN, 7.0)))
    mine, hen = write(tmp_path / "chime.wav", CHIME), write(tmp_path / "hen.wav", HEN)
    note, sharp = match.find(media, [mine, hen])["results"]
    assert note["found"] is False and note["times"] == [] and note["same_pitch"] == [4.0]
    assert note["answer"].startswith('EARS did not find "chime" in the film.')
    assert note["answer"].endswith("A sound of the same pitch is at 0:04.0, but EARS cannot tell if it is your recording: a "
                                   "steady note or hum looks like any other sound of its pitch.")
    assert sharp["found"] is True and sharp["same_pitch"] == [] and "same pitch" not in sharp["answer"]
    # from 3 s on, the place is still given as a time in the whole film
    assert match.find(media, [mine], start=3.0)["results"][0]["same_pitch"] == [4.0]


@needs_ffmpeg
def test_a_piece_of_a_longer_file_is_found_when_you_say_which_piece(tmp_path, monkeypatch):
    steps, file = walk()
    media = write(tmp_path / "film.wav", stereo(put(bed(), steps[2], 5.0)))  # only the third step went in: 0.8 to 1.1 s
    path = write(tmp_path / "walk.wav", file)
    whole, piece, late = match.find(media, [path, {"recording": path, "part": [0.8, 1.1], "at": 5.0},
                                            {"recording": path, "part": [9, 10]}])["results"]
    # the whole file is found, if at all, by a small share of it
    assert "part" not in whole and (not whole["found"] or whole["moments"][0]["matched"] < 0.3)
    (m,) = piece["moments"]
    assert piece["part"] == [0.8, 1.1] and piece["not_found_at"] == []
    assert m["at"] == pytest.approx(5.0, abs=0.005) and m["until"] == pytest.approx(5.3, abs=0.01) and m["matched"] > 0.9
    assert late["found"] is False and late["part"] == [9.0, 10.0]
    assert late["answer"] == 'Not looked for: "part" starts at 9 s, but this recording lasts only 2.40 s.'
    # the same in the checklist: the third step is there, the first step is not
    nothing_heard(monkeypatch)
    third, first = checklist.check(media, [{"recording": path, "part": [0.8, 1.1], "at": 5.0},
                                           {"recording": path, "part": [0.0, 0.3], "at": 5.0}])["items"]
    assert third["status"] == "there, loud enough" and third["part"] == [0.8, 1.1] and third["numbers"]["matched"] > 0.9
    assert first["status"] == "not heard" and first["part"] == [0.0, 0.3]
    assert first["why"].startswith('EARS did not find "walk" at 0:05.0 in the film. It is missing, or changed (another '
                                   "pitch or speed, played backwards, heavy echo)")


@needs_ffmpeg
def test_tracks_of_another_film_are_not_used(tmp_path):
    media = write(tmp_path / "film.wav", stereo(put(bed(), HEN, 3.0)))
    hen = write(tmp_path / "hen.wav", HEN)
    wrong = {"voice": write(tmp_path / "voice.wav", tone(1000, 2.0, 4.0, 0.2, DUR, SR)),
             "sfx": write(tmp_path / "sfx.wav", tone(3000, 9.0, 9.5, 0.2, DUR, SR))}
    r = match.find(media, [hen], tracks=wrong)
    assert r["tracks_used"] is False and "the separate tracks were not used" in r["skipped"][0]
    assert r["results"][0]["times"] == pytest.approx([3.0], abs=0.01)  # the film itself is still searched


# ---------------------------------------------------------------- in the checklist
def nothing_heard(monkeypatch, but=()):
    """The sound finder (the model) hears nothing in the film, but for the named sounds given here with their times."""
    def finder(wav48, phrases, t):
        s = np.full((len(phrases), int(DUR * 25)), -5.0)
        for name, at in but:
            s[phrases.index(name), int(at * 25) - 2:int(at * 25) + 4] = 7.0
        return s, None
    monkeypatch.setattr(listen, "_finder", finder)


@needs_ffmpeg
def test_checklist_looks_for_the_recording_itself(tmp_path, monkeypatch):
    media = write(tmp_path / "film.wav", stereo(put(put(bed(), HEN, 3.0), HEN, 8.3, 0.5)))
    hen, bell = write(tmp_path / "hen.wav", HEN), write(tmp_path / "bell.wav", BELL)
    nothing_heard(monkeypatch, but=[("a door slam", 10.0)])
    r = checklist.check(media, [{"recording": hen, "at": 3.0}, {"recording": hen, "at": 6.0}, {"recording": hen},
                                {"recording": bell}, {"sound": "a bell rings", "recording": bell, "at": 5.0},
                                {"sound": "a door slam", "recording": bell, "at": 10.0}])
    at_3, at_6, anywhere, no_bell, named, slam = r["items"]
    assert at_3["status"] == "there, loud enough" and at_3["recognised"] == "your recording" and at_3["what"] == "hen"
    assert at_3["heard_at"] == pytest.approx(3.0, abs=0.01) and at_3["fix"] is None
    assert at_3["numbers"]["measured_from"] == "film" and at_3["numbers"]["pitch"] == 0.0
    # a wrong time: it is not there, and EARS says where the recording is
    assert at_6["status"] == "not heard" and at_6["fix"].startswith("check the time")
    assert "EARS finds your recording at 0:03.0, 0:08.3, not at the time you gave" in at_6["why"]
    assert anywhere["status"] == "there, loud enough" and anywhere["times"] == pytest.approx([3.0, 8.3], abs=0.01)
    assert "In all it is there 2 times" in anywhere["why"]
    assert no_bell["status"] == "not heard" and no_bell["why"].startswith(
        'EARS did not find "bell" in the film. It is missing, or changed (another pitch or speed, only a small piece of it,')
    # a recording that is not found, but comes with a name: EARS still listens for that sound the usual way
    assert named["status"] == "not heard" and named["why"].endswith(
        "Your recording itself was not found there (if it went in at another pitch or speed, give that pitch)")
    assert slam["status"] == "heard clearly" and "Your recording itself was not found there" in slam["why"]
    assert r["counts"] == {"heard clearly": 1, "there, loud enough": 2, "not heard": 3}
    assert r["tracks_used"] is False and "in_film" not in at_3


@needs_ffmpeg
def test_checklist_with_tracks_tells_a_covered_recording_from_a_missing_one(tmp_path, monkeypatch):
    film, tracks = tracks_film()
    media = write(tmp_path / "film.wav", stereo(film))
    paths = {name: write(tmp_path / f"{name}.wav", y) for name, y in tracks.items()}
    hen, horn = write(tmp_path / "hen.wav", HEN), write(tmp_path / "horn.wav", HORN)
    nothing_heard(monkeypatch)
    r = checklist.check(media, [{"recording": hen, "at": 3.0}, {"recording": hen, "at": 8.3}, {"recording": horn, "at": 6.0},
                                {"recording": horn, "at": 10.5}, {"recording": hen, "at": 10.5}], tracks=paths)
    clear, under, other_sound, silent, wrong_time = r["items"]
    assert r["tracks_used"] is True and r["skipped"] == []
    assert clear["status"] == "there, loud enough" and clear["numbers"]["measured_from"] == "tracks"
    assert clear["numbers"]["in_track"] == "sfx" and clear["in_film"] == "there, loud enough"
    assert under["status"] == "there but covered" and under["numbers"]["loudest_other"] == "music"
    assert under["covered"] is True and under["fix"] == "raise it by more than 12 dB, or lower the music here"
    # another sound plays in the effects track at that time: that is not "missing", and it is not taken for the recording
    assert other_sound["status"] == "there but unclear"
    assert "something sounds in the sound effects track there, but EARS cannot find your recording in it" in other_sound["why"]
    # the effects track is silent at that time: only that proves a recording is missing
    assert silent["status"] == "missing" and "the sound effects track is silent there" in silent["why"]
    assert silent["fix"] == "add the sound, or check the time"
    assert wrong_time["status"] == "missing" and wrong_time["fix"] == "check the time"
    assert "EARS finds your recording at 0:03.0, 0:08.3, not at the time you gave" in wrong_time["why"]


def test_a_recording_goes_with_a_sound_not_with_a_line():
    with pytest.raises(ValueError, match='A "recording" goes with a "sound", not with a "line"'):
        checklist.read_needs([{"line": "Please close the door", "recording": "door.wav"}])
    with pytest.raises(ValueError, match='Every need has a "sound", a "line" or a "recording"'):
        checklist.read_needs([{"at": 3.0}])
    (need,) = checklist.read_needs([{"recording": "sounds/hen cluck.wav", "pitch": -2, "at": 13.6}])
    assert need["what"] == "hen cluck" and list(need["pitch"]) == [-2.0] and need["at"] == 13.6


# ---------------------------------------------------------------- the command line
def test_a_recording_can_be_given_on_the_command_line():
    a = argparse.Namespace(needs=None, sound=["a door creak@12.5"], line=[], recording=["hen.wav@13.6", "click.wav"])
    assert cli.needs_from(a) == [{"sound": "a door creak", "at": [12.5]}, {"recording": "hen.wav", "at": [13.6]},
                                 {"recording": "click.wav"}]


@needs_ffmpeg
def test_the_match_command_prints_one_answer_for_each_recording(tmp_path, capsys):
    media = write(tmp_path / "film.wav", stereo(put(bed(), HEN, 3.0)))
    hen, bell = write(tmp_path / "hen.wav", HEN), write(tmp_path / "bell.wav", BELL)
    assert cli.main(["match", media, hen, bell, "--at", "3"]) == 0
    said = capsys.readouterr().out.splitlines()
    assert said[0] == '"hen" is there once, at 0:03.0, and it comes through.'
    assert said[1].startswith('EARS did not find "bell" in the film')
    assert cli.main(["match", media]) == 1 and "Give the recordings" in capsys.readouterr().err
    # --part: the first 0.2 s of the file are looked for as a piece of their own
    assert cli.main(["match", media, hen, "--part", "0", "0.2", "--json"]) == 0
    (got,) = json.loads(capsys.readouterr().out)["results"]
    assert got["part"] == [0.0, 0.2] and got["times"] == pytest.approx([3.0], abs=0.01)
