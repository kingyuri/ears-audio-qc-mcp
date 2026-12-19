from conftest import needs_ffmpeg

from ears_audio_qc import pipeline


def cats(r):
    return {f["category"] for f in r["findings"]}


@needs_ffmpeg
def test_clean_passes(clean_wav):
    r = pipeline.measure_only(clean_wav)
    assert r["status"] == "PASS", r["findings"]
    assert abs(r["metrics"]["integrated_lufs"] + 14) < 1.0
    assert r["metrics"]["clipping"]["clipped_runs"] == 0


@needs_ffmpeg
def test_quiet_needs_loudness_fix(quiet_wav):
    r = pipeline.measure_only(quiet_wav)
    assert r["status"] == "AUTO_FIX"
    assert "loudness" in cats(r)


@needs_ffmpeg
def test_inserted_silence_found(gap_wav):
    r = pipeline.measure_only(gap_wav)
    gaps = [f for f in r["findings"] if f["category"] == "silence_gap"]
    assert len(gaps) == 1
    assert 3.9 <= gaps[0]["start"] <= 4.1 and 5.4 <= gaps[0]["end"] <= 5.6


@needs_ffmpeg
def test_clipping_holds(clipped_wav):
    r = pipeline.measure_only(clipped_wav)
    assert r["status"] == "HOLD"
    assert "clipping" in cats(r)


@needs_ffmpeg
def test_abrupt_ending(abrupt_wav):
    r = pipeline.measure_only(abrupt_wav, profile="narrated")
    assert "abrupt_ending" in cats(r) or "loop_seam" in cats(r)
