"""The tool functions and the command line, called in this process (the stdio start-up is in test_server.py)."""
import json

import anyio
import numpy as np
import pytest
from conftest import SR, needs_ffmpeg, write

from ears_audio_qc import cli, pipeline, server

NOPE = "/no/such/file.mp4"


def call(fn, *args, **kw):
    return anyio.run(lambda: fn(*args, **kw))


class Ctx:
    def __init__(self):
        self.seen = []

    async def report_progress(self, step, total, message=None):
        self.seen.append(message)


def test_every_tool_turns_a_bad_path_into_an_answer():
    ctx = Ctx()
    for out in (call(server.analyze_media, NOPE, ctx), call(server.listen_to_media, NOPE, ctx),
                call(server.find_sound, NOPE, ["a knock"]), call(server.find_recording, NOPE, ["/no/a.wav"], ctx),
                call(server.checklist_check, NOPE, [{"sound": "x"}], ctx),
                call(server.before_after_check, NOPE, NOPE, ctx), call(server.compare_voices, [NOPE]),
                call(server.read_report, NOPE), call(server.apply_fixes, NOPE),
                call(server.list_profiles, NOPE), call(server.measure_audio, NOPE)):
        assert out["ok"] is False and out["error"]


def test_the_setup_check_and_profiles_answer():
    out = call(server.check_setup)
    assert out["ears_version"] and isinstance(out["can_run"], dict)
    assert call(server.list_profiles)["ok"]


@needs_ffmpeg
def test_analyze_then_read_the_report_every_way(tmp_path, quiet_wav):
    ctx = Ctx()
    out = call(server.analyze_media, quiet_wav, ctx, output_dir=str(tmp_path / "r"), use_whisper=False,
               use_demucs=False)
    assert out["ok"] and out["status"] == "AUTO_FIX" and ctx.seen
    for detail in ("summary", "full", "markdown"):
        got = call(server.read_report, str(tmp_path / "r"), detail)
        assert got["ok"], got
    assert call(server.apply_fixes, str(tmp_path / "r"), ["normalize_loudness"])["ok"]


@needs_ffmpeg
def test_command_line_measure_analyze_and_fix(tmp_path, quiet_wav, capsys):
    assert cli.main(["measure", quiet_wav]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "AUTO_FIX"
    out = str(tmp_path / "r")
    assert cli.main(["analyze", quiet_wav, "--out", out, "--no-whisper", "--no-demucs"]) == 0
    assert "Report:" in capsys.readouterr().out
    assert cli.main(["analyze", quiet_wav, "--out", out, "--no-whisper", "--no-demucs", "--json"]) == 0
    assert cli.main(["fix", out, "--only", "normalize_loudness"]) == 0
    assert cli.main(["fix", out, "--only", "nonsense"]) == 1
    assert "Unknown fix names" in capsys.readouterr().err


def test_command_line_lists_and_checks(capsys):
    assert cli.main(["check"]) == 0
    assert cli.main(["profiles"]) == 0
    assert "narrated" in capsys.readouterr().out


def test_command_line_prints_short_answers(monkeypatch, capsys):
    """The printing of each command, with the slow listening replaced by a made-up answer."""
    heard = {"summary": "a knock", "heard": [{"start": 1.0, "sure": "clear", "sound": "knock", "or": ["tap"]}],
             "lines": [{"start": 2.0, "voice": "man", "text": "Hello", "hearing": "buried"}], "skipped": ["note"]}
    monkeypatch.setattr(cli.listen, "listen", lambda *a, **k: heard)
    monkeypatch.setattr(cli.listen, "find_sound", lambda *a, **k: {"answer": []})
    monkeypatch.setattr(cli.voices, "compare", lambda *a, **k: {"pairs": []})
    monkeypatch.setattr(cli.match, "find", lambda *a, **k: {"results": [{"answer": "found it"}], "skipped": ["note"]})
    monkeypatch.setattr(cli.checklist, "check", lambda *a, **k: {
        "summary": "1 of 1", "skipped": ["note"],
        "items": [{"at": 65.0, "what": "knock", "status": "missing", "why": "quiet", "fix": "louder"}]})
    monkeypatch.setattr(cli.checklist, "compare", lambda *a, **k: {
        "verdict": "better", "better": ["x"], "worse": [], "still_a_problem": [], "changed": [], "tracks_say": [],
        "skipped": ["note"]})
    for argv, want in ((["listen", "v.mp4", "--voice", "Ann=a.wav"], "BURIED"), (["find", "v.mp4", "a knock"], "answer"),
                       (["match", "v.mp4", "a.wav", "--at", "1", "--pitch", "2", "--part", "0", "1"], "found it"),
                       (["checklist", "v.mp4", "--sound", "knock@65"], "fix: louder"),
                       (["compare", "a.mp4", "b.mp4"], "better"), (["same-voice", "a.wav", "b.wav"], "pairs")):
        assert cli.main(argv) == 0
        assert want in capsys.readouterr().out, argv
    for argv in (["listen", "v.mp4", "--json"], ["match", "v.mp4", "a.wav", "--json"],
                 ["checklist", "v.mp4", "--json"], ["compare", "a.mp4", "b.mp4", "--json"]):
        assert cli.main(argv) == 0
    assert cli.main(["listen", "v.mp4", "--voice", "no-equals-sign"]) == 1


@needs_ffmpeg
def test_a_silent_file_can_be_measured(tmp_path):
    wav = write(tmp_path / "silent.wav", np.zeros((SR * 3, 2), dtype=np.float32))
    assert pipeline.measure_only(wav)["status"] in ("PASS", "AUTO_FIX", "HUMAN_REVIEW", "HOLD")


@pytest.mark.parametrize("argv", [["--version"]])
def test_version(argv):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 0
