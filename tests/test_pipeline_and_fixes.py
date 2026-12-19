import json
from pathlib import Path

from conftest import needs_ffmpeg, to_video

from ears_audio_qc import autofix, pipeline


@needs_ffmpeg
def test_analyze_video_without_models_then_fix(tmp_path, gap_wav):
    """Full pipeline on a video with models off: finds the gap, fixes it on a copy, re-check is clean."""
    mp4 = to_video(gap_wav, tmp_path / "episode.mp4")
    before = Path(mp4).read_bytes()
    rep = pipeline.analyze(mp4, profile="narrated", use_whisper=False, use_demucs=False, log=lambda s: None)
    out = Path(rep["output_dir"])
    assert out == tmp_path / "episode_ears"
    for f in ("audio_qc.json", "audio_qc_report.md", "review_summary.md", "audio_metrics.json", "status.txt"):
        assert (out / f).exists(), f
    assert rep["status"] in ("AUTO_FIX", "HUMAN_REVIEW")  # the restart after a gap can also read as a level jump
    assert any(f["category"] == "silence_gap" for f in rep["findings"])

    log = autofix.apply(out / "audio_qc.json")
    assert log["version"] == "v1"
    fixed = Path(log["output_media"])
    assert fixed.exists() and fixed.parent == out / "fixes" / "v1"
    assert Path(mp4).read_bytes() == before  # original untouched

    again = pipeline.measure_only(str(fixed))
    assert not any(f["category"] == "silence_gap" for f in again["findings"]), again["findings"]

    log2 = autofix.apply(out)  # a second run never overwrites v1
    assert log2["version"] == "v2"


@needs_ffmpeg
def test_loudness_fix_on_audio_file(tmp_path, quiet_wav):
    rep = pipeline.analyze(quiet_wav, profile="narrated", use_whisper=False, use_demucs=False,
                           output_dir=str(tmp_path / "rep"), log=lambda s: None)
    assert rep["status"] == "AUTO_FIX"
    log = autofix.apply(tmp_path / "rep" / "audio_qc.json", {"normalize_loudness"})
    fixed = log["output_media"]
    assert fixed.endswith(".wav")
    m = pipeline.measure_only(fixed)["metrics"]
    assert abs(m["integrated_lufs"] + 14) < 1.0


@needs_ffmpeg
def test_brief_is_json_serialisable(tmp_path, clean_wav):
    rep = pipeline.analyze(clean_wav, profile="narrated", use_whisper=False, use_demucs=False,
                           output_dir=str(tmp_path / "r"), log=lambda s: None)
    b = pipeline.brief(rep)
    json.dumps(b)
    assert "Whisper: turned off" in b["skipped"]
