import json

import numpy as np
import soundfile as sf
from conftest import SR, music_bed, needs_ffmpeg

from ears_audio_qc import autofix, findings, profiles, speech, sync


def transcript(words, t0=0.5, step=0.4):
    ws = [{"w": w, "start": round(t0 + i * step, 3), "end": round(t0 + i * step + 0.3, 3), "p": 0.95}
          for i, w in enumerate(words)]
    return {"language": "en", "language_probability": 0.99,
            "segments": [{"start": ws[0]["start"], "end": ws[-1]["end"], "text": " ".join(words), "words": ws}]}


def test_missing_word_is_found(tmp_path):
    script = tmp_path / "script.txt"
    script.write_text("Napoleon crowned himself emperor in eighteen oh four", encoding="utf-8")
    tr = transcript("Napoleon crowned himself in eighteen oh four".split())
    cmp = speech.compare_script(tr, script)
    assert any(i["type"] == "missing" and "emperor" in i["script_words"] for i in cmp["issues"])
    p = profiles.get("narrated")
    fs = findings.findings(p, _metrics(), tr, cmp, None, None, None, {"ran": False}, 5.0)
    assert findings.status_of(fs) == "HOLD"


def test_tagalog_profile_reviews_instead_of_hold(tmp_path):
    script = tmp_path / "script.txt"
    script.write_text("Paano ba talaga gumagana ang kuryente sa bahay", encoding="utf-8")
    tr = transcript("Paano ba talaga gumagana ang sa bahay".split())
    cmp = speech.compare_script(tr, script)
    p = profiles.get("narrated_tl")
    fs = findings.findings(p, _metrics(), tr, cmp, None, None, None, {"ran": False}, 5.0)
    assert findings.status_of(fs) == "HUMAN_REVIEW"


def test_non_latin_words_survive_normalisation():
    assert speech.words_of("Привет мир") == ["привет", "мир"]
    assert speech.words_of("Café déjà-vu") == ["cafe", "deja", "vu"]


def test_caption_shift_detected_and_fixed(tmp_path):
    words = "the quick brown fox jumps over the lazy dog again and again today".split()
    tr = transcript(words)
    srt = tmp_path / "caps.srt"
    lines = []
    for n, i in enumerate(range(0, len(words), 3), 1):
        s = tr["segments"][0]["words"][i]["start"] + 0.7
        e = s + 1.0
        lines += [str(n), f"{autofix._srt_ts(s)} --> {autofix._srt_ts(e)}", " ".join(words[i:i + 3]), ""]
    srt.write_text("\n".join(lines), encoding="utf-8")
    cap = speech.caption_sync(tr, srt)
    assert abs(cap["median_offset_s"] - 0.7) < 0.01
    fixed = tmp_path / "fixed.srt"
    autofix.shift_captions(srt, fixed, -cap["median_offset_s"])
    assert abs(speech.caption_sync(tr, fixed)["median_offset_s"]) < 0.01


def test_cue_sheet_lag(tmp_path):
    x = music_bed(10, level=0.02)
    cue_times = [0.8 + 0.7 * k for k in range(12)]
    for t in cue_times:  # SFX land 120 ms late
        i = int((t + 0.12) * SR)
        burst = np.random.default_rng(int(t * 100)).standard_normal(int(0.05 * SR)) * np.linspace(1, 0, int(0.05 * SR))
        x[i:i + len(burst)] += 0.6 * burst[:, None]
    wav = tmp_path / "sfx.wav"
    sf.write(wav, x, SR, subtype="FLOAT")
    cues = tmp_path / "cues.json"
    cues.write_text(json.dumps({"cues": [{"t": t, "name": f"hit {k}"} for k, t in enumerate(cue_times)]}))
    res = sync.cue_sync(str(wav), cues)
    assert abs(res["global_lag_s"] - 0.12) <= 0.03
    p = profiles.get("music_sfx")
    fs = findings.findings(p, _metrics(), speech.empty_transcript(), None, None, None, None, {"ran": False}, 10.0,
                           cue=res)
    av = [f for f in fs if f["category"] == "av_offset"]
    assert av and abs(av[0]["auto_fix"]["offset_s"] + 0.12) <= 0.03


def test_ai_findings_never_hold():
    fs = findings.sort_findings([findings.F("pronunciation", "HOLD", "AI_INFERRED", 0.9, 0, 1, "x")])
    assert fs[0]["severity"] == "HUMAN_REVIEW"


def test_custom_profile(tmp_path):
    f = tmp_path / "profiles.json"
    f.write_text(json.dumps({"podcast": {"base": "narrated", "lufs_target": -16, "description": "Podcast clips"}}))
    p = profiles.get("podcast", str(f))
    assert p["lufs_target"] == -16 and p["expects_narration"] is True
    names = [x["name"] for x in profiles.list_all(str(f))]
    assert {"narrated", "narrated_tl", "music_sfx", "podcast"} <= set(names)


@needs_ffmpeg
def test_path_restriction(tmp_path, monkeypatch, clean_wav):
    from ears_audio_qc import config, pipeline
    monkeypatch.setenv("EARS_ALLOWED_DIRS", str(tmp_path / "elsewhere"))
    try:
        pipeline.measure_only(clean_wav)
        raise AssertionError("should have been refused")
    except config.PathNotAllowed:
        pass


def _metrics():
    return {"integrated_lufs": -14.0, "true_peak_dbtp": -2.0,
            "clipping": {"clipped_runs": 0, "clipped_samples": 0, "clipped_pct": 0, "regions": []},
            "silences": [], "level_jumps": [], "rms_curve_100ms_db": [-20.0] * 100,
            "ending": {"abrupt": False, "loop_seam": False}}


def test_example_profiles_file_loads():
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / "examples" / "profiles.json"
    names = {p["name"] for p in profiles.list_all(str(f))}
    assert {"podcast_clip", "narrated_es", "loop_short"} <= names
