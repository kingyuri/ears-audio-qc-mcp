"""Listening: the reading of the scores is tested here with made-up scores, so no model is downloaded in CI."""
import json

import numpy as np
import pytest
from conftest import SR, music_bed, needs_ffmpeg, write

from ears_audio_qc import listen, voices


def test_near_synonyms_add_up_and_vague_names_are_dropped():
    n = listen.named({"Door": 0.3, "Slam": 0.3, "Sound effect": 0.9, "Speech": 0.8})
    assert n["door"] == pytest.approx(0.51)
    assert set(n) == {"door", "speech"}


def test_moments_need_fit_and_standout():
    x = np.full(500, -4.0) + np.random.default_rng(0).normal(0, 0.5, 500)
    x[100:106] = 6.0
    (m,) = listen.moments(x)
    assert (m["start"], m["end"], m["peak"]) == (4.0, 4.24, 6.0)
    assert listen.moments(np.full(500, 8.0)) == []  # always there: background, not a moment
    x[100:106] = 0.5
    assert listen.moments(x) == []  # stands out, but the phrase does not fit


def test_one_ear_alone_is_not_enough():
    assert listen.how_sure(3.0, 0.0) == "maybe"
    assert listen.how_sure(3.0, 0.15) == "likely"
    assert listen.how_sure(3.0, 0.3) == "clear"
    assert listen.how_sure(6.5, 0.0) == "likely"


def test_pick_keeps_one_name_per_moment():
    e = [{"sound": s, "start": 1.0, "end": 1.5, "at": 1.2, "peak": p, "agree": a} for s, p, a in
         (("thud", 5, 0.0), ("knocking", 4, 0.6))] + \
        [{"sound": "thud", "start": 9.0, "end": 9.5, "at": 9.2, "peak": 5, "agree": 0.0}]
    out = listen.pick(e)
    assert [(o["sound"], o["or"]) for o in out] == [("knocking", ["thud"]), ("thud", [])]


@pytest.mark.parametrize("hz", [100, 220, 330])
def test_pitch(hz):
    t = np.arange(16000) / 16000
    x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 6)) * 0.2
    assert listen.pitch(x, 16000) == pytest.approx(hz, rel=0.03)


def test_speaker_uses_pitch_for_children():
    both = {"Child speech, kid speaking": 0.2, "Female speech, woman speaking": 0.3}
    assert listen.speaker(both, 330)["voice"] == "child"
    assert listen.speaker(both, 200)["voice"] == "woman"
    assert listen.speaker({"Male speech, man speaking": 0.5}, 110) == {"voice": "man", "sure": "likely"}
    assert listen.speaker({}, None)["voice"] == "unknown"


def test_lines_split_on_pause_and_sentence():
    words = [("Hi.", 0, .3), ("Who", .4, .6), ("is", .6, .8), ("it", 2.0, 2.2)]
    tr = {"segments": [{"words": [{"w": w, "start": a, "end": b} for w, a, b in words]}]}
    assert [line["text"] for line in listen.lines_of(tr)] == ["Hi.", "Who is", "it"]


def test_every_sound_name_has_one_meaning():
    tags = [t for ts in listen.GROUPS.values() for t in ts]
    assert len(tags) == len(set(tags))
    assert set(listen.PHRASES) - set(listen.GROUPS) <= {"singing"}


@needs_ffmpeg
def test_find_sound_with_fake_finder(tmp_path, monkeypatch):
    wav = write(tmp_path / "a.wav", music_bed(20))

    def fake(wav48, phrases, t):
        x = np.full((len(phrases), 500), -5.0)
        x[0, 250:256] = 7.0                              # the knock
        x[1, 100:106] = 4.0                              # "a baby", but a child's voice fits much better there
        x[phrases.index("a child speaking"), 100:106] = 8.0
        return x
    monkeypatch.setattr(listen, "finder_scores", fake)
    knock, baby, dog = listen.find_sound(wav, ["a knock", "a baby crying", "a dog"], start=1)["results"]
    assert knock["found"] and knock["times"][0]["start"] == 11.0 and knock["times"][0]["sure"] == "clear"
    assert not baby["found"] and baby["times"][0]["sounds_more_like"] == ["a child talking"]
    assert not dog["found"] and dog["times"] == []


@needs_ffmpeg
def test_listen_without_finder_still_answers(tmp_path, monkeypatch):
    wav = write(tmp_path / "a.wav", music_bed(6))

    def job(*cmd):
        if cmd[0] == "find":
            raise RuntimeError("no finder here")
        w = [{"start": 0, "end": 2, "db": -20, "tags": {"Knock": 0.7}}, {"start": 4, "end": 6, "db": -90, "tags": {"Dog": 0.7}}]
        cmd[2].write_text(json.dumps({"duration": 6, "device": "cpu", "short": w, "long": w}))
    monkeypatch.setattr(listen, "_job", job)
    r = listen.listen(wav, use_whisper=False)
    assert [e["sound"] for e in r["heard"]] == ["knocking"]
    assert "knocking" in r["summary"] and "finder" in r["skipped"][0]


@needs_ffmpeg
def test_bad_requests_are_explained(tmp_path):
    wav = write(tmp_path / "a.wav", music_bed(3))
    with pytest.raises(ValueError, match="after start"):
        listen.find_sound(wav, ["a dog"], start=2, end=1)
    with pytest.raises(ValueError, match="Describe"):
        listen.find_sound(wav, [" "])


def test_fbank_shape_and_known_voice_labels(monkeypatch):
    assert voices.fbank(np.random.default_rng(0).normal(0, .1, SR // 3)).shape == (98, 80)
    monkeypatch.setattr(voices, "voiceprint", lambda x: np.array([1.0, 0]) if x[0] > 0 else np.array([0, 1.0]))
    x = np.concatenate([np.ones(16000), -np.ones(16000)])
    rows = [{"start": 0, "end": 1, "text": "a"}, {"start": 1, "end": 2, "text": "b"}]
    who = voices.label_lines(rows, x, {"Boy": np.array([1.0, 0]), "Man": np.array([0, 1.0])})
    assert [r["speaker"] for r in rows] == ["Boy", "Man"] and who[0]["lines"] == 1 and who[0]["check_by_ear"] == []


def test_steadiness_hears_a_voice_that_changes(monkeypatch):
    monkeypatch.setattr(voices, "voiceprint", lambda x: np.array([1.0, 0]) if x[0] > 0 else np.array([0, 1.0]))
    one, other = np.ones(80000), -np.ones(80000)
    assert voices.steadiness(np.concatenate([one] * 4))["verdict"] == "steady"
    assert voices.steadiness(np.concatenate([one, other] * 2))["verdict"] == "drifts"
    assert voices.steadiness(one)["score"] is None
