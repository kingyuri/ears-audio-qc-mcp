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
    # 0.3.0: a doubtful moment no longer sits in "times" beside found: false. It moved to "maybe_times".
    assert not baby["found"] and baby["times"] == []
    assert baby["maybe_times"][0]["sounds_more_like"] == ["a child talking"] and "Not found for sure" in baby["answer"]
    assert not dog["found"] and dog["times"] == [] and dog["maybe_times"] == [] and dog["answer"].startswith("Not heard")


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


# ---------------------------------------------------------------- 0.3.0: honest answers
def scores(sounds, frames=1000):
    phrases = sounds + [p for ps in {**listen.PHRASES, **listen.VOICES}.values() for p in ps]
    return phrases, np.full((len(phrases), frames), -5.0) + np.random.default_rng(0).normal(0, 0.3, (len(phrases), frames))


def test_the_same_sound_in_other_words_is_not_held_against_a_match():
    phrases, x = scores(["a camera shutter click"])
    x[0, 300:306] = 6.0
    x[phrases.index("a camera shutter"), 300:306] = 8.0   # the built-in wording of the same thing fits even better
    same = np.eye(len(phrases))
    same[phrases.index("a camera shutter")] = same[0]     # the finder itself finds the two wordings alike
    for text in (same, None):                             # without that likeness, shared words decide
        (r,) = listen.read_scores(x, ["a camera shutter click"], text)
        assert r["found"] and r["times"][0]["sure"] == "clear" and r["times"][0]["sounds_more_like"] == []
    (r,) = listen.read_scores(x, ["a camera shutter click"], np.eye(len(phrases)))  # two different things
    assert not r["found"] and r["times"] == [] and r["maybe_times"][0]["sounds_more_like"] == ["camera shutter"]


def test_found_and_times_always_agree():
    phrases, x = scores(["a zip closing", "a balloon popping", "a kettle whistling"])
    x[0, 200:206] = 6.5          # clear
    x[1, 500:506] = 2.4          # too weak to count
    for r in listen.read_scores(x, ["a zip closing", "a balloon popping", "a kettle whistling"]):
        assert r["found"] == (bool(r["times"]) or r["all_through"])
        assert all(h["sure"] != "maybe" for h in r["times"]) and all(h["sure"] == "maybe" for h in r["maybe_times"])
        assert r["answer"] and "lead" in (r["times"] + r["maybe_times"] + [{"lead": 0}])[0]
    zip_, pop, kettle = listen.read_scores(x, ["a zip closing", "a balloon popping", "a kettle whistling"])
    assert zip_["answer"].startswith("Found") and pop["maybe_times"] and not pop["found"]
    assert kettle["maybe_times"] == [] and kettle["answer"].startswith("Not heard")


def test_a_strong_match_beaten_by_a_look_alike_is_not_called_weak():
    phrases, x = scores(["a tap running", "a balloon popping"])
    x[0, 300:306] = 6.0
    for wording in listen.PHRASES["rain"]:
        x[phrases.index(wording), 300:306] = 8.0     # running water sounds like rain too: EARS cannot tell which it is
    x[1, 500:506] = 2.4
    tap, pop = listen.read_scores(x, ["a tap running", "a balloon popping"])
    assert not tap["found"] and tap["times"] == [] and tap["maybe_times"][0]["lead"] == -2.0
    assert "fits it well, but fits rain even better" in tap["answer"] and "look-alike" in tap["answer"]
    assert "the match is weak" in pop["answer"]


def test_one_track_heard_alone_is_read_only_where_it_sounds():
    phrases, x = scores(["a zip closing", "a balloon popping"])
    live = np.zeros(1000, bool)
    live[200:600] = True
    x[0, 100:106] = 9.0          # in digital silence the finder's scores mean nothing
    x[0, 300:306] = 6.0          # a real match while the track sounds
    x[1, 400:406] = 3.5          # good enough in a full mix, not for one track alone
    zip_, pop = listen.read_scores(x, ["a zip closing", "a balloon popping"], live=live)
    assert [h["start"] for h in zip_["times"]] == [12.0] and zip_["times"][0]["lead"] > 5
    assert zip_["best_moment"]["at"] == pytest.approx(12.0, abs=0.3)
    assert not pop["found"] and pop["maybe_times"][0]["peak"] == 3.5
    assert listen.read_scores(x, ["a zip closing", "a balloon popping"])[1]["found"]  # the same score in a full mix


def test_a_name_the_second_ear_does_not_confirm_is_taken_back():
    def e(sound, start, end, peak, agree, others=()):
        return {"sound": sound, "start": start, "end": end, "at": start + 0.1, "peak": peak, "agree": agree,
                "sure": "maybe", "or": list(others)}
    out = listen.unnamed([e("spraying", 1.0, 1.5, 5.0, 0.0, ["wind"]), e("rain", 1.55, 2.0, 6.0, 0.05),
                          e("dog", 5.0, 5.4, 3.0, 0.05), e("knocking", 8.0, 8.3, 4.0, 0.4)])
    unknown, knock = out
    assert unknown["sound"] == "unknown sound" and unknown["could_be"] == ["rain", "spraying", "wind"]
    assert (unknown["start"], unknown["end"], unknown["peak"]) == (1.0, 2.0, 6.0)   # two touching moments, joined
    assert knock["sound"] == "knocking" and knock["could_be"] == []                # confirmed: keeps its name


def test_short_lines_do_not_guess_child_woman_or_man():
    woman = {"Female speech, woman speaking": 0.6}
    assert listen.voice_kind({"Child speech, kid speaking": 0.9}, 300, 0.5, 1)["voice"] == "too short to tell"
    assert listen.voice_kind(woman, None, 0.6, 2)["voice"] == "too short to tell"
    assert listen.voice_kind({"Male speech, man speaking": 0.5}, 110, 0.5, 1) == {"voice": "man", "sure": "likely"}
    assert listen.voice_kind(woman, 220, 2.5, 6)["voice"] == "woman"
    assert listen.voice_kind({}, 500, 3.0, 6)["voice"] == "unknown"   # 500 Hz is not a talking pitch: not trusted


def test_a_known_voice_settles_short_lines():
    def line(voice, sure, match, lead=None, who="Narrator"):
        return {"speaker": who, "speaker_sure": sure, "voice": voice, "sure": "guess", "match": match, "match_lead": lead}
    lines = [line("man", "likely", 0.6), line("man", "likely", 0.7), line("woman", "likely", 0.6),
             line("too short to tell", "guess", 0.5, 0.3), line("woman", "guess", 0.2, 0.01),
             line("too short to tell", "guess", 0.5, 0.3, "someone else")]
    listen.known_voice_kinds(lines)
    assert [l["voice"] for l in lines] == ["man", "man", "man", "man", "woman", "too short to tell"]
    assert lines[3]["voice_from"] == "known voice" and lines[3]["sure"] == "likely" and "voice_from" not in lines[4]


def test_lines_that_ran_together_are_cut_at_their_longest_pauses():
    words, at = [], 0.0
    for k in range(40):  # 40 words with no full stop; a slightly longer pause after every tenth
        words.append({"w": f"w{k}", "start": at, "end": at + 0.3})
        at += 0.3 + (0.4 if k % 10 == 9 else 0.2)
    lines = listen.lines_of({"segments": [{"words": words}]})
    assert [len(l["_w"]) for l in lines] == [10, 10, 10, 10]
    assert all(l["end"] - l["start"] <= listen.MAX_LINE_S for l in lines)


def test_the_summary_leads_with_hard_lines_and_marks_guesses():
    lines = [{"text": "Mind the wet floor.", "start": 18.0, "voice": "man", "sure": "likely", "hearing": "hard to hear",
              "why": "about 12 dB quieter than the other lines", "fix": "raise this line about 6 dB"},
             {"text": "a", "start": 1.0, "voice": "woman", "sure": "guess"},
             {"text": "b", "start": 2.0, "voice": "woman", "sure": "guess"},
             {"text": "c", "start": 3.0, "voice": "too short to tell", "sure": "guess"}]
    said = listen.tell([], [], lines)
    assert said.startswith('Hard to hear: "Mind the wet floor." at 0:18.0 (about 12 dB quieter than the other lines; '
                           "raise this line about 6 dB)")
    assert said.endswith("Talking: man (1 line), woman (2 lines, a guess), too short to tell (1 line).")


@needs_ffmpeg
def test_listen_warns_about_a_quiet_line_even_when_the_words_are_right(tmp_path, monkeypatch):
    from test_checklist import film, said

    from ears_audio_qc import speech
    spoken = [("Please close the door.", 2.0, 0.2), ("We are out of milk.", 6.0, 0.2), ("The kettle is on.", 10.0, 0.2),
              ("See you at nine.", 14.0, 0.2), ("Mind the wet floor.", 18.0, 0.05)]
    x = film(spoken)
    wav = write(tmp_path / "a.wav", np.stack([x, x], 1))
    monkeypatch.setattr(speech, "steady", lambda wav16, *a, **k: said(spoken))

    def job(*cmd):
        if cmd[0] == "find":
            raise RuntimeError("no finder here")
        spans = json.loads(cmd[4].read_text()) if "--spans" in cmd else []
        cmd[2].write_text(json.dumps({"duration": 30, "device": "cpu", "short": [], "long": [],
                                      "spans": [{"tags": {}} for _ in spans]}))
    monkeypatch.setattr(listen, "_job", job)
    r = listen.listen(wav)
    assert [l["text"] for l in r["lines"]] == [text for text, _, _ in spoken]   # the words are all there
    assert [l["hearing"] for l in r["lines"]] == ["clear"] * 4 + ["hard to hear"]
    (warning,) = r["warnings"]
    assert warning["text"] == "Mind the wet floor." and warning["fix"] == "raise this line about 6 dB"
    assert r["summary"].startswith("Hard to hear:") and all("voice" in l for l in r["lines"])
