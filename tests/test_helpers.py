"""Fixes, stem balance, the worker jobs, the optional AI review and the timing checks, with no models installed."""
import json
import sys
import types

import numpy as np
import pytest
import soundfile as sf
from conftest import SR, music_bed, needs_ffmpeg, write

from ears_audio_qc import _jobs, ai_review, autofix, stems, sync


def hits(times, dur=6.0):
    x = np.zeros((int(dur * SR), 2), dtype=np.float32)
    burst = (np.random.default_rng(1).standard_normal(int(0.02 * SR)) * 0.8).astype(np.float32)
    for t in times:
        x[int(t * SR):int(t * SR) + len(burst)] = burst[:, None]
    return x


def test_each_audio_fix_does_what_it_says(tmp_path):
    src = write(tmp_path / "a.wav", music_bed(4))
    autofix.smooth_ending(src, tmp_path / "s.wav", 0.5)
    assert np.max(np.abs(sf.read(tmp_path / "s.wav")[0][-10:])) < 1e-4
    for off in (0.5, -0.5):
        autofix.retime_audio(src, tmp_path / "r.wav", off)
        x = sf.read(tmp_path / "r.wav")[0]
        assert len(x) == 4 * SR and np.max(np.abs(x[:SR // 4] if off > 0 else x[-SR // 4:])) == 0
    loud = write(tmp_path / "v.wav", music_bed(4, level=0.9))
    info = autofix.duck_music(loud, loud, [(1.0, 2.0)], tmp_path / "d.wav", 8)
    assert info["regions"] == 1 and np.max(np.abs(sf.read(tmp_path / "d.wav")[0])) <= 0.981


def test_captions_move_but_never_before_the_start(tmp_path):
    (tmp_path / "c.srt").write_text("1\n00:00:00,500 --> 00:00:01,500\nHi\n", encoding="utf-8")
    autofix.shift_captions(tmp_path / "c.srt", tmp_path / "o.srt", -2.0)
    assert "00:00:00,000 --> " in (tmp_path / "o.srt").read_text(encoding="utf-8")
    (tmp_path / "c.json").write_text(json.dumps([{"start": 1, "end": 2, "text": "Hi"}]), encoding="utf-8")
    autofix.shift_captions(tmp_path / "c.json", tmp_path / "o.json", 1.0)
    assert json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))[0]["start"] == 2.0


def test_only_the_cue_that_is_off_gets_moved(tmp_path):
    (tmp_path / "cues.json").write_text(json.dumps([{"t": 1.0, "name": "a"}, {"t": 2.0, "name": "b"}]), encoding="utf-8")
    rows = [{"cue_t": 1.0, "name": "a", "offset_s": 0.0}, {"cue_t": 2.0, "name": "b", "offset_s": 0.2}]
    out = autofix.retime_cues({"rows": rows, "median_offset_s": 0.0}, tmp_path / "cues.json", tmp_path / "new.json")
    assert out["cues_changed"] == 1
    assert json.loads((tmp_path / "new.json").read_text(encoding="utf-8"))["cues"][1]["t"] == 1.8


@needs_ffmpeg
def test_a_cut_that_ffmpeg_cannot_make_is_an_error(tmp_path):
    (tmp_path / "broken.wav").write_bytes(b"not audio")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        autofix.fix_silence(tmp_path / "broken.wav", tmp_path / "o.wav", 1.0, 3.0, video=False)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        autofix.normalize_loudness(tmp_path / "broken.wav", tmp_path / "n.wav")


def test_a_gap_too_short_to_cut_is_left_alone(tmp_path):
    src = write(tmp_path / "a.wav", music_bed(1))
    assert autofix.fix_silence(src, tmp_path / "o.wav", 0.4, 0.5)["skipped"]


def test_cue_sheet_against_real_hits(tmp_path):
    wav = write(tmp_path / "h.wav", hits([1.0, 2.0, 3.0, 4.0]))
    cues = tmp_path / "c.json"
    cues.write_text(json.dumps({"cues": [{"t": t - 0.2, "name": "hit"} for t in (1.0, 2.0, 3.0, 4.0)]
                                + [{"t": 5.0, "name": "none"}]}), encoding="utf-8")
    r = sync.cue_sync(wav, cues)
    assert abs(r["global_lag_s"] - 0.2) < 0.05 and r["matched"] == 4 and len(r["missing"]) == 1


def test_cuts_are_compared_with_hits(tmp_path, monkeypatch):
    wav = write(tmp_path / "h.wav", hits([1.05, 2.05, 3.05, 4.05]))
    monkeypatch.setattr(sync, "scene_cuts", lambda v: [1.0, 2.0, 3.0, 4.0])
    r = sync.av_sync("v.mp4", wav)
    assert r["cuts_near_onset"] == 4 and abs(r["median_lag_s"] - 0.05) < 0.04


def test_balance_between_voice_and_music(tmp_path):
    v = write(tmp_path / "v.wav", music_bed(6, level=0.1))
    m = write(tmp_path / "m.wav", music_bed(6, level=0.1, seed=2))
    tr = {"segments": [{"start": 1.0, "end": 5.0, "text": "a", "words": [{"w": "a", "start": 1.0, "end": 5.0, "p": 1}]}]}
    r = stems.balance({"vocals": v, "music": m}, tr)
    assert r["speech_windows"] > 0 and r["pct_windows_under_4db"] > 50 and r["masked_regions"]
    assert stems.balance({"vocals": v, "music": m}, {"segments": []})["speech_windows"] == 0


def test_separation_says_why_it_failed(tmp_path, monkeypatch):
    for err, want in (("No module named 'demucs'", "not installed"), ("boom", "Demucs failed")):
        monkeypatch.setattr(stems, "worker", lambda *a, _e=err, **k: types.SimpleNamespace(returncode=1, stderr=_e))
        with pytest.raises(RuntimeError, match=want):
            stems.demucs(tmp_path / "x.wav", tmp_path)


def test_the_worker_writes_what_the_model_hears(tmp_path, monkeypatch):
    word = types.SimpleNamespace(word=" hi", start=0.1, end=0.4, probability=0.9)
    segment = types.SimpleNamespace(start=0.1, end=0.4, text=" hi", avg_logprob=-0.1, no_speech_prob=0.0, words=[word])
    info = types.SimpleNamespace(language="en", language_probability=0.99, duration=3.0)

    class Model:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, audio, **k):
            return [segment], info

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    wav = tmp_path / "a.wav"
    sf.write(wav, np.zeros(48000, dtype=np.float32), 16000, subtype="PCM_16")
    _jobs.whisper(str(wav), str(tmp_path / "w.json"))
    assert json.loads((tmp_path / "w.json").read_text(encoding="utf-8"))["segments"][0]["text"] == "hi"
    (tmp_path / "spans.json").write_text("[[0, 3], [1, 1.05]]", encoding="utf-8")
    _jobs.pieces(str(wav), str(tmp_path / "spans.json"), str(tmp_path / "p.json"))
    got = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    assert got["language"] == "en" and len(got["pieces"]) == 1 and got["gaps"]
    sf.write(tmp_path / "bad.wav", np.zeros(8000, dtype=np.float32), 8000, subtype="PCM_16")
    with pytest.raises(SystemExit):
        _jobs.whisper(str(tmp_path / "bad.wav"), str(tmp_path / "x.json"))


def test_the_worker_reports_what_is_installed(capsys):
    _jobs.probe()
    assert "python" in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("reply,want", [('```json\n{"a": 1,}\n```', {"a": 1}), ("no json", None), ("{bad}", None)])
def test_reading_the_ai_reply(reply, want):
    assert ai_review.parse_json(reply) == want


def test_ai_review_is_off_unless_configured(monkeypatch):
    for k in ("EARS_AI_URL", "EARS_LLAMA_SERVER", "EARS_AI_MODEL", "EARS_AI_MMPROJ"):
        monkeypatch.delenv(k, raising=False)
    assert ai_review.review([], {}, print) == {"ran": False, "error": "not configured"}
    with pytest.raises(RuntimeError, match="not configured"):
        with ai_review.AIServer():
            pass


def test_ai_review_through_a_server(tmp_path, monkeypatch):
    import io

    from ears_audio_qc import profiles
    monkeypatch.setenv("EARS_AI_URL", "http://127.0.0.1:1/")
    monkeypatch.setenv("EARS_AI_MODEL_NAME", "m")
    reply = {"choices": [{"message": {"content": '{"confidence": 0.5}'}}]}
    monkeypatch.setattr(ai_review.urllib.request, "urlopen",
                        lambda *a, **k: io.BytesIO(json.dumps(reply).encode()))
    wav = write(tmp_path / "s.wav", music_bed(1))
    r = ai_review.review([{"i": 0, "start": 0, "end": 1, "path": wav}], profiles.get("narrated"), print)
    assert r["ran"] and r["segments"][0]["parsed"] == {"confidence": 0.5}
    assert "Reply with ONLY" in ai_review.prompt_for(profiles.get("music_sfx"), 0, 1)


def test_waiting_for_graphics_memory(monkeypatch):
    monkeypatch.setattr(ai_review, "gpu_mem", lambda: None)
    assert ai_review.wait_for_vram(print)
    monkeypatch.setattr(ai_review, "gpu_mem", lambda: (100, 9000))
    assert ai_review.wait_for_vram(print, need_mb=8000)
    assert not ai_review.wait_for_vram(print, need_mb=99999, max_wait_s=0)
