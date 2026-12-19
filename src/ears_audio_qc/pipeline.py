"""The EARS pipeline: one call runs every check and writes the report package.

Output folder (default ``<media folder>/<media name>_ears/``):
audio_qc.json, audio_qc_report.md, review_summary.md, transcript.json, audio_metrics.json, status.txt,
ears_log.txt and work/ (extracted original audio, model-ready copies, segments, stems).
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from . import (
    ENGINE_VERSION,
    __version__,
    ai_review,
    config,
    findings,
    measure,
    media,
    profiles,
    report,
    speech,
    sync,
    voice,
)
from . import stems as stems_mod

STEPS = 10


def default_output_dir(media_path: Path) -> Path:
    return media_path.parent / f"{media_path.stem}_ears"


def find_sidecar(media_path: Path, kind: str):
    if kind == "captions":
        cands = [media_path.with_suffix(".srt"), media_path.with_suffix(".vtt"),
                 media_path.with_name(media_path.stem + "_captions.json")]
    else:
        cands = [media_path.with_suffix(".cues.json"), media_path.with_name(media_path.stem + "_cues.json")]
    return next((str(c) for c in cands if c.exists()), None)


def _noop(*a, **k):
    pass


def measure_only(media_path, profile="narrated", profiles_file=None) -> dict:
    """Fast check with no models: loudness, true peak, clipping, silences, level jumps, ending.
    Writes nothing next to the media (uses a temporary folder)."""
    mp = config.safe_path(media_path)
    prof = profiles.get(profile, profiles_file)
    with tempfile.TemporaryDirectory(prefix="ears_") as tmp:
        files, info = media.extract_audio(mp, tmp)
        if files is None:
            fs = [findings.F("no_audio", "HOLD", "MEASURED", 1.0, 0, None, "The file has no audio stream.")]
            return {"media": str(mp), "profile": prof["name"], "status": "HOLD", "findings": fs}
        m = measure.measure_audio(files["wav48"], prof["silence_db"], prof["silence_min_s"])
    fs = findings.sort_findings(findings.measured_findings(prof, m, m["duration_s"]))
    m.pop("rms_curve_100ms_db", None)
    return {"media": str(mp), "profile": prof["name"], "status": findings.status_of(fs),
            "codec": files["codec"], "metrics": m, "findings": fs,
            "note": "Measurement-only check. Speech, script, caption, music-balance and sync checks need analyze."}


def analyze(media_path, profile="narrated", script=None, captions=None, cues=None, output_dir=None,
            language=None, whisper_model=None, use_whisper=True, use_demucs=True, use_ai_review=False,
            profiles_file=None, log=None, progress=None) -> dict:
    mp = config.safe_path(media_path)
    prof = profiles.get(profile, profiles_file, language=language)
    out = config.safe_path(output_dir, must_exist=False) if output_dir else default_output_dir(mp)
    if out == mp or out.is_file():
        raise ValueError(f"The output folder {out} is a file.")
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(exist_ok=True)
    script_p = str(config.safe_path(script)) if script else None
    caps_p = str(config.safe_path(captions)) if captions else find_sidecar(mp, "captions")
    cues_p = str(config.safe_path(cues)) if cues else find_sidecar(mp, "cues")
    progress = progress or _noop
    log_lines, timings, skipped = [], {}, []

    def _log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        log_lines.append(line)
        (log or (lambda s: print(s, file=sys.stderr, flush=True)))(line)

    def tick(name, t0):
        timings[name] = round(time.time() - t0, 1)

    t_start = time.time()
    _log(f"EARS {__version__} (engine {ENGINE_VERSION}) | {mp.name} | profile {prof['name']}")

    progress(1, STEPS, "Extracting audio")
    t0 = time.time()
    files, info = media.extract_audio(mp, work)
    tick("extract", t0)
    base = {"ears_version": __version__, "engine_version": ENGINE_VERSION, "name": mp.stem, "media": str(mp),
            "profile": prof["name"], "output_dir": str(out)}
    if files is None:
        fs = [findings.F("no_audio", "HOLD", "MEASURED", 1.0, 0, None, "The file has no audio stream.")]
        rep = {**base, "status": "HOLD", "findings": fs, "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out / "audio_qc.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        (out / "status.txt").write_text("HOLD\n", encoding="utf-8")
        _log("No audio stream -> HOLD")
        return rep

    progress(2, STEPS, "Measuring loudness, peaks, clipping and silences")
    t0 = time.time()
    m = measure.measure_audio(files["wav48"], prof["silence_db"], prof["silence_min_s"])
    tick("measure", t0)
    _log(f"Measured: {m['integrated_lufs']} LUFS, TP {m['true_peak_dbtp']} dBTP, "
         f"{m['clipping']['clipped_runs']} clip runs, {len(m['silences'])} silences")
    segs, dur = media.split_segments(files["wav16"], work / "segments")

    progress(3, STEPS, "Transcribing with Whisper")
    transcript = speech.empty_transcript()
    if use_whisper and (prof["expects_narration"] or caps_p):
        t0 = time.time()
        try:
            transcript = speech.whisper(files["wav16"], str(out / "transcript.json"), prof["language"], whisper_model)
            n = sum(len(s["words"]) for s in transcript["segments"])
            _log(f"Whisper {transcript.get('model')}: lang {transcript['language']} "
                 f"({transcript['language_probability']}), {n} words")
        except Exception as e:
            skipped.append(f"Whisper: {e}")
            _log(f"Whisper skipped: {e}")
        tick("whisper", t0)
    elif not use_whisper:
        skipped.append("Whisper: turned off")
    n_words = sum(len(s["words"]) for s in transcript["segments"])

    progress(4, STEPS, "Separating voice and music (Demucs)")
    st, bal, vc = None, None, None
    if use_demucs and prof["expects_narration"] and n_words >= 5:
        t0 = time.time()
        try:
            st = stems_mod.demucs(files["wav44"], str(work / "demucs"))
            bal = stems_mod.balance(st, transcript)
            vc = voice.voice_character(st["vocals"], speech.speech_regions(transcript))
            _log(f"Demucs balance: median voice over music {bal.get('median_voice_over_music_db')} dB")
        except Exception as e:
            skipped.append(f"Demucs: {e}")
            _log(f"Demucs skipped: {e}")
        tick("demucs", t0)
    elif not use_demucs:
        skipped.append("Demucs: turned off")

    progress(5, STEPS, "Comparing with the script")
    script_cmp = None
    if script_p and prof["expects_narration"] and not transcript.get("skipped"):
        script_cmp = speech.compare_script(transcript, script_p)
        _log(f"Script compare: WER {script_cmp['word_error_rate']}, {len(script_cmp['issues'])} differences")
    elif script_p and transcript.get("skipped"):
        skipped.append("Script comparison: needs Whisper")

    progress(6, STEPS, "Checking caption sync")
    cap = None
    if caps_p and n_words:
        cap = speech.caption_sync(transcript, caps_p, prof["caption_tolerance_s"])
        _log(f"Captions: {cap.get('matched')}/{cap.get('captions')} matched, median offset {cap.get('median_offset_s')} s")
    elif caps_p:
        skipped.append("Caption sync: needs Whisper words")

    progress(7, STEPS, "Checking SFX cue sync")
    cue = sync.cue_sync(files["wav48"], cues_p) if cues_p else None
    if cue:
        _log(f"Cue sync: {cue['matched']}/{cue['cues']} cues matched, global lag {cue['global_lag_s']} s")

    progress(8, STEPS, "Checking audio against visual cuts")
    t0 = time.time()
    av = sync.av_sync(mp, st["music"] if st else files["wav48"]) if media.has_video(info) else None
    tick("av_sync", t0)

    progress(9, STEPS, "AI listening review" if use_ai_review else "Combining findings")
    ai = {"ran": False, "error": "off"}
    if use_ai_review:
        t0 = time.time()
        ai = ai_review.review(segs, prof, _log, logdir=out)
        _log("AI review: " + ("ran" if ai.get("ran") else f"not run ({ai.get('error')})"))
        tick("ai_review", t0)

    progress(10, STEPS, "Writing reports")
    fs = findings.findings(prof, m, transcript, script_cmp, bal, cap, av, ai, dur, vc, cue)
    status = findings.status_of(fs)
    timings["total"] = round(time.time() - t_start, 1)
    files["stems"] = st
    rep = {**base, "script": script_p, "captions": caps_p, "cues": cues_p, "duration_s": round(dur, 2),
           "status": status, "findings": fs, "skipped": skipped,
           "transcript_info": None if transcript.get("skipped") else {
               "model": transcript.get("model"), "language": transcript.get("language"),
               "language_probability": transcript.get("language_probability"), "words": n_words},
           "script_compare": script_cmp, "balance": bal, "caption_sync": cap, "av_sync": av, "cue_sync": cue,
           "voice_character": vc, "ai_review": ai, "profile_settings": {k: v for k, v in prof.items() if k != "stopwords"},
           "segments": [{k: s[k] for k in ("i", "start", "end")} for s in segs],
           "files": files, "timings_s": timings, "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "audio_metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    (out / "audio_qc.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "audio_qc_report.md").write_text(report.report_md(rep, m), encoding="utf-8")
    (out / "review_summary.md").write_text(report.summary_md(rep, m), encoding="utf-8")
    (out / "status.txt").write_text(status + "\n", encoding="utf-8")
    _log(f"STATUS {status} | {len(fs)} findings | {timings['total']} s total -> {out}")
    (out / "ears_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return rep


def brief(rep: dict, max_findings: int = 15) -> dict:
    """A compact view of a report for chat clients."""
    fs = rep.get("findings", [])
    counts = {}
    for f in fs:
        counts[f["severity"]] = counts.get(f["severity"], 0) + 1
    out_dir = Path(rep.get("output_dir", "."))
    return {
        "status": rep.get("status"), "meaning": report.MEANING.get(rep.get("status"), ""),
        "media": rep.get("media"), "profile": rep.get("profile"), "duration_s": rep.get("duration_s"),
        "counts": counts,
        "findings": [{k: f.get(k) for k in ("severity", "label", "confidence", "category", "start", "end", "detail")}
                     | ({"fixable_with": f["auto_fix"]["fn"]} if f.get("auto_fix") else {})
                     for f in fs if f["severity"] != "INFO"][:max_findings],
        "info_notes": counts.get("INFO", 0), "skipped": rep.get("skipped", []),
        "report_json": str(out_dir / "audio_qc.json"), "report_md": str(out_dir / "audio_qc_report.md"),
        "summary_md": str(out_dir / "review_summary.md"), "timings_s": rep.get("timings_s"),
    }
