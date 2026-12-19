"""Markdown reports: the full timestamped report and the one-page review summary."""
from __future__ import annotations

MEANING = {
    "PASS": "No blocking audio issue found. A human listen is still recommended before publishing.",
    "AUTO_FIX": "Only fixable issues found. Run the fixes on a copy (apply_fixes / `ears fix`), then check again.",
    "HUMAN_REVIEW": "Something needs a human ear before this goes out.",
    "HOLD": "Do not publish: a measured defect EARS cannot fix (clipping, missing words, no speech, no audio).",
}


def _t(x):
    return "-" if x is None else f"{x:.2f}s"


def report_md(r, m):
    L = [f"# EARS audio QC: {r['name']} (profile {r['profile']})", "",
         f"**Status: {r['status']}**  |  duration {r['duration_s']} s  |  generated {r['generated']}", "",
         f"Media: `{r['media']}`  ", f"Script: `{r['script']}`  ", f"Captions: `{r['captions']}`  ",
         f"Cue sheet: `{r['cues']}`", "",
         "## Measurements (MEASURED)", "",
         f"- Integrated loudness: {m['integrated_lufs']} LUFS (LRA {m['lra_lu']} LU)",
         f"- True peak: {m['true_peak_dbtp']} dBTP; sample peak {m['sample_peak_dbfs']} dBFS",
         f"- Clipping: {m['clipping']['clipped_runs']} runs, {m['clipping']['clipped_pct']}% of samples",
         f"- Silences over {m['silence_threshold']['min_s']} s: {len(m['silences'])}",
         f"- Level jumps of 12 dB or more: {len(m['level_jumps'])}",
         f"- Ending: last 50 ms {m['ending']['last_50ms_db']} dBFS, abrupt = {m['ending']['abrupt']}"]
    tr = r.get("transcript_info") or {}
    if tr.get("words") is not None:
        L.append(f"- Whisper ({tr.get('model')}): language {tr.get('language')} ({tr.get('language_probability')}), "
                 f"{tr['words']} words")
    if r.get("balance") and r["balance"].get("speech_windows"):
        b = r["balance"]
        L.append(f"- Voice over music: median {b.get('median_voice_over_music_db')} dB, 10th percentile "
                 f"{b.get('p10_voice_over_music_db')} dB")
    if r.get("script_compare"):
        s = r["script_compare"]
        L.append(f"- Script vs heard: WER {s['word_error_rate']} ({s['matched']}/{s['script_words']} words matched)")
    if r.get("caption_sync") and r["caption_sync"].get("matched"):
        c = r["caption_sync"]
        L.append(f"- Captions: median offset {c['median_offset_s']:+.2f}s, spread {c['spread_s']}s")
    if r.get("cue_sync"):
        c = r["cue_sync"]
        L.append(f"- Cue sheet: {c['matched']}/{c['cues']} cues matched, global lag {c['global_lag_s']} s")
    if r.get("av_sync"):
        a = r["av_sync"]
        L.append(f"- AV: {a['cuts']} cuts, {a['onsets']} onsets, median lag {a.get('median_lag_s')}")
    ai = r.get("ai_review", {})
    L.append(f"- AI review: {'ran' if ai.get('ran') else 'not run (' + str(ai.get('error', 'off')) + ')'}")
    for s in r.get("skipped", []):
        L.append(f"- Skipped: {s}")
    L += ["", "## Findings", "", "| # | severity | label | conf | time | category | detail |",
          "|---|---|---|---|---|---|---|"]
    for i, f in enumerate(r["findings"], 1):
        L.append(f"| {i} | {f['severity']} | {f['label']} | {f['confidence']} | {_t(f['start'])} to {_t(f['end'])} | "
                 f"{f['category']} | {f['detail'].replace('|', '/')} |")
    if not r["findings"]:
        L.append("| - | - | - | - | - | - | No findings. |")
    if ai.get("ran"):
        L += ["", "## AI segment notes (AI_INFERRED)", ""]
        for s in ai["segments"]:
            p = s.get("parsed") or {}
            note = p.get("delivery") or p.get("notes") or (s.get("raw") or "")[:160].replace("\n", " ")
            L.append(f"- {s['start']:.1f} to {s['end']:.1f}s: {note}")
    L += ["", f"Timings (s): {r['timings_s']}", ""]
    return "\n".join(L)


def summary_md(r, m):
    by = {}
    for f in r["findings"]:
        by.setdefault(f["severity"], []).append(f)
    L = [f"# Review summary: {r['name']}", "", f"**{r['status']}**", "", MEANING[r["status"]], ""]
    for sev in ("HOLD", "HUMAN_REVIEW", "AUTO_FIX"):
        if by.get(sev):
            L.append(f"## {sev} ({len(by[sev])})")
            for f in by[sev][:12]:
                L.append(f"- [{f['label']} {f['confidence']}] {_t(f['start'])}: {f['detail']}")
            L.append("")
    L.append(f"Loudness {m['integrated_lufs']} LUFS, true peak {m['true_peak_dbtp']} dBTP. "
             f"Info notes: {len(by.get('INFO', []))}. Full detail in audio_qc_report.md.")
    return "\n".join(L) + "\n"
