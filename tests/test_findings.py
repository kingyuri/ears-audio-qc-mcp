"""Each rule that turns a measurement into a finding, fed with made-up measurements (no media, no models)."""
from ears_audio_qc import findings as fd
from ears_audio_qc import profiles, report


def metrics(**more):
    m = {"integrated_lufs": -14.0, "true_peak_dbtp": -2.0, "lra_lu": 5.0, "sample_peak_dbfs": -3.0,
         "clipping": {"clipped_runs": 0, "clipped_samples": 0, "clipped_pct": 0.0, "regions": []},
         "silences": [], "silence_threshold": {"min_s": 0.6}, "level_jumps": [], "rms_curve_100ms_db": [-20.0] * 100,
         "ending": {"abrupt": False, "loop_seam": False, "last_50ms_db": -60.0, "last_500ms_db": -40.0,
                    "first_500ms_db": -30.0}}
    m.update(more)
    return m


def run(m=None, profile="narrated", tr=None, script=None, bal=None, cap=None, av=None, ai=None, vc=None, cue=None):
    p = profiles.get(profile)
    return fd.findings(p, m or metrics(), tr or {"skipped": True, "segments": []}, script, bal, cap, av,
                       ai or {"ran": False}, 30.0, vc, cue)


def cats(fs):
    return {(f["category"], f["severity"]) for f in fs}


def seg(p, n=6):
    return {"start": 1.0, "end": 3.0, "text": "some words", "words": [{"w": "x", "p": p}] * n}


def test_clean_measurements_pass():
    fs = run()
    assert fs == [] and fd.status_of(fs) == "PASS"


def test_loudness_and_peak_are_fixable():
    fs = run(metrics(integrated_lufs=-24.0, true_peak_dbtp=0.5))
    assert {("loudness", "AUTO_FIX"), ("true_peak", "AUTO_FIX")} <= cats(fs)
    assert fd.status_of(fs) == "AUTO_FIX"


def test_heavy_clipping_holds_and_long_lists_are_summed_up():
    regions = [{"start": float(i), "end": i + 0.1, "runs": 3, "samples": 30} for i in range(12)]
    fs = run(metrics(clipping={"clipped_runs": 36, "clipped_samples": 360, "clipped_pct": 0.5, "regions": regions}))
    clips = [f for f in fs if f["category"] == "clipping"]
    assert len(clips) == 11 and all(f["severity"] == "HOLD" for f in clips)
    assert any("2 more clipped regions" in f["detail"] for f in clips)


def test_silence_at_the_edges_is_a_note_and_inside_is_a_fix():
    fs = run(metrics(silences=[{"start": 0.0, "end": 1.0}, {"start": 10.0, "end": 12.0}, {"start": 28.0, "end": None}]))
    assert {("silence_start", "INFO"), ("silence_gap", "AUTO_FIX"), ("silence_end", "INFO")} <= cats(fs)


def test_level_jumps_and_endings():
    end = metrics()["ending"]
    fs = run(metrics(level_jumps=[{"t": 5.0, "delta_db": 24.0, "from_db": -40.0, "to_db": -16.0}],
                     ending={**end, "abrupt": True}))
    assert {("level_jump", "HUMAN_REVIEW"), ("abrupt_ending", "AUTO_FIX")} <= cats(fs)
    assert ("loop_seam", "INFO") in cats(run(metrics(ending={**end, "abrupt": True, "loop_seam": True})))


def test_weak_buildup_in_a_video_without_narration():
    fs = run(metrics(rms_curve_100ms_db=[-10.0] * 20 + [-40.0] * 80), profile="music_sfx")
    assert ("no_payoff", "HUMAN_REVIEW") in cats(fs)


def test_speech_missing_or_unclear():
    assert ("no_speech", "HOLD") in cats(run(tr={"segments": [seg(0.9, 2)]}))
    assert ("unclear_speech", "HUMAN_REVIEW") in cats(run(tr={"segments": [seg(0.2)]}))


def test_script_differences():
    def issue(kind, script, heard, p=0.9):
        return {"type": kind, "script_words": script, "heard": heard, "min_p": p, "start": 1.0, "end": 2.0}
    fs = run(script={"issues": [issue("missing", "lantern", ""), issue("missing", "the", ""),
                                issue("extra", "", "banana"), issue("substituted", "old red barn", "barn"),
                                issue("substituted", "ship", "sheep")]})
    got = [(f["category"], f["severity"]) for f in fs]
    assert got.count(("wrong_words", "HUMAN_REVIEW")) == 1 and ("missing_words", "INFO") in got
    assert ("extra_words", "HUMAN_REVIEW") in got and ("missing_words", "HUMAN_REVIEW") in got
    assert fd.status_of(fs) in ("HOLD", "HUMAN_REVIEW")


def test_music_over_the_voice():
    def bal(median, pct, regions=()):
        return {"speech_windows": 40, "median_voice_over_music_db": median, "pct_windows_under_4db": pct,
                "p10_voice_over_music_db": 1.0, "masked_regions": list(regions)}
    spot = {"start": 2.0, "end": 4.0, "min_margin_db": 1.0}
    assert ("music_masking", "AUTO_FIX") in cats(run(bal=bal(2.0, 60.0)))
    assert ("music_masking", "AUTO_FIX") in cats(run(bal=bal(2.0, 60.0, [spot])))
    assert ("music_balance", "HUMAN_REVIEW") in cats(run(bal=bal(6.0, 35.0)))
    assert ("music_masking_local", "INFO") in cats(run(bal=bal(20.0, 5.0, [spot])))


def test_caption_offset_or_drift():
    cap = {"matched": 10, "median_offset_s": 0.8, "spread_s": 0.1, "tolerance_s": 0.25}
    fs = run(cap=cap)
    assert fs[0]["auto_fix"] == {"fn": "shift_captions", "offset_s": -0.8}
    assert ("caption_drift", "HUMAN_REVIEW") in cats(run(cap={**cap, "median_offset_s": 0.0, "spread_s": 0.9}))


def test_cut_sync_and_effect_density():
    av = {"median_lag_s": 0.12, "cuts_near_onset": 10, "lag_iqr_s": 0.02, "onset_density_per_10s": 1.0}
    assert {("av_offset", "AUTO_FIX"), ("sfx_sparse", "HUMAN_REVIEW")} <= cats(run(av=av, profile="music_sfx"))
    assert ("sfx_excessive", "HUMAN_REVIEW") in cats(run(av={**av, "onset_density_per_10s": 80.0}, profile="music_sfx"))


def test_robotic_or_saturated_voice():
    fs = run(vc={"voiced_frames": 200, "share_within_1st_of_mode": 0.6, "pitch_mode_hz": 110, "crest_db_median": 5.0,
                 "flatness_median": 0.02})
    assert [f["category"] for f in fs] == ["voice_quality", "voice_quality"]


def test_cue_sheet_timing():
    rows = [{"name": "hit", "cue_t": 2.0, "offset_s": 0.5}]
    cue = {"cues": 8, "global_lag_s": 0.2, "cues_aligned_at_global_lag": 7, "cues_aligned_at_zero": 1,
           "median_offset_s": 0.2, "late_or_early": rows, "missing": [{"name": "a"}] * 5}
    assert {("av_offset", "AUTO_FIX"), ("sfx_offset", "HUMAN_REVIEW"), ("sfx_missing", "HUMAN_REVIEW")} <= cats(run(cue=cue))
    assert ("sfx_missing", "INFO") in cats(run(cue={**cue, "missing": [{"name": "a"}]}))


def test_what_the_ai_says_never_holds_a_video():
    q = {"confidence": 0.99, "voice_quality": "robotic", "clipping_or_crackle": True, "music_too_loud_over_voice": True,
         "mispronounced_words": ["lantern"]}
    rows = [{"start": 0, "end": 5, "parsed": q}, {"start": 5, "end": 9, "parsed": {"speech_present": False}},
            {"start": 9, "end": 12, "parsed": {"confidence": "high", "voice_quality_confidence": "very"}}]
    fs = run(ai={"ran": True, "segments": rows})
    assert {("voice_quality", "HUMAN_REVIEW"), ("ai_crackle", "INFO"), ("ai_music_loud", "INFO"),
            ("pronunciation", "HUMAN_REVIEW")} <= cats(fs)
    other = run(ai={"ran": True, "segments": [{"start": 0, "end": 5, "parsed": {"distortion_or_crackle": True,
                                               "impacts_feel_synced": False}}]}, profile="music_sfx")
    assert {("ai_distortion", "INFO"), ("ai_sync", "INFO")} <= cats(other)
    forced = fd.sort_findings([fd.F("x", "HOLD", "AI_INFERRED", 0.9, 0, 1, "d")])
    assert forced[0]["severity"] == "HUMAN_REVIEW"


def test_both_reports_name_what_was_found():
    fs = run(metrics(integrated_lufs=-24.0))
    r = {"name": "clip", "profile": "narrated", "status": fd.status_of(fs), "duration_s": 30, "generated": "now",
         "media": "a.mp4", "script": None, "captions": None, "cues": None, "findings": fs, "timings_s": {},
         "transcript_info": {"words": 5, "model": "small", "language": "en", "language_probability": 1.0},
         "balance": {"speech_windows": 3, "median_voice_over_music_db": 9, "p10_voice_over_music_db": 4},
         "script_compare": {"word_error_rate": 0.1, "matched": 9, "script_words": 10},
         "caption_sync": {"matched": 3, "median_offset_s": 0.1, "spread_s": 0.1},
         "cue_sync": {"matched": 1, "cues": 1, "global_lag_s": 0}, "av_sync": {"cuts": 1, "onsets": 2},
         "ai_review": {"ran": True, "segments": [{"start": 0, "end": 1, "parsed": {"notes": "fine"}}]},
         "skipped": ["Demucs: off"]}
    full, short = report.report_md(r, metrics()), report.summary_md(r, metrics())
    assert "Integrated loudness" in full and "Skipped: Demucs: off" in full and "fine" in full
    assert "AUTO_FIX" in short and "loudness" in short
    assert "No findings." in report.report_md({**r, "findings": [], "ai_review": {}}, metrics())
