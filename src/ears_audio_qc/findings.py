"""Turn measurements into findings and an overall status.

Severity per finding: HOLD > HUMAN_REVIEW > AUTO_FIX > INFO. Status = the worst severity found (INFO never
changes status). AI_INFERRED findings can raise HUMAN_REVIEW at most, never HOLD: the audio LLM hears speech well
but invents sounds for non-speech audio.
"""
from __future__ import annotations

import numpy as np

SEV_RANK = {"INFO": 0, "AUTO_FIX": 1, "HUMAN_REVIEW": 2, "HOLD": 3}
STATUS_OF_SEV = {0: "PASS", 1: "AUTO_FIX", 2: "HUMAN_REVIEW", 3: "HOLD"}


def F(category, severity, label, confidence, start, end, detail, fix=None):
    d = {"category": category, "severity": severity, "label": label, "confidence": round(float(confidence), 2),
         "start": None if start is None else round(float(start), 2),
         "end": None if end is None else round(float(end), 2), "detail": detail}
    if fix:
        d["auto_fix"] = fix
    return d


def measured_findings(p, m, dur):
    """Checks that need only the audio measurements (no models)."""
    out = []
    target, tol = p["lufs_target"], p["lufs_tol"]
    L = m.get("integrated_lufs")
    if L is not None and abs(L - target) > tol:
        out.append(F("loudness", "AUTO_FIX", "MEASURED", 0.95, 0, dur,
                     f"Integrated loudness {L} LUFS, target {target} +/- {tol}.",
                     {"fn": "normalize_loudness", "target_lufs": target}))
    tp = m.get("true_peak_dbtp")
    if tp is not None and tp > p["true_peak_max_dbtp"] and m["clipping"]["clipped_samples"] == 0:
        out.append(F("true_peak", "AUTO_FIX", "MEASURED", 0.9, 0, dur,
                     f"True peak {tp} dBTP is above {p['true_peak_max_dbtp']} dBTP.",
                     {"fn": "normalize_loudness", "target_lufs": target}))

    c = m["clipping"]
    if c["clipped_runs"] >= 3:
        sev = "HOLD" if (c["clipped_samples"] >= 200 or len(c["regions"]) >= 3) else "HUMAN_REVIEW"
        for r in c["regions"][:10]:
            out.append(F("clipping", sev, "MEASURED", 0.95, r["start"], r["end"] + 0.01,
                         f"{r['runs']} clipped runs ({r['samples']} samples at full scale). Clipping cannot be "
                         f"undone here; re-export the mix with headroom."))
        if len(c["regions"]) > 10:
            out.append(F("clipping", sev, "MEASURED", 0.95, None, None,
                         f"{len(c['regions']) - 10} more clipped regions ({c['clipped_pct']}% of samples)."))

    for s in m["silences"]:
        st, en = s["start"], s["end"] if s["end"] is not None else dur
        if st < 0.3:
            out.append(F("silence_start", "INFO", "MEASURED", 0.9, st, en, f"Starts with {en - st:.2f}s of silence."))
            continue
        if en >= dur - 0.05:
            out.append(F("silence_end", "INFO", "MEASURED", 0.9, st, en, f"Ends with {en - st:.2f}s of silence."))
            continue
        out.append(F("silence_gap", "AUTO_FIX", "MEASURED", 0.9, st, en,
                     f"Silence of {en - st:.2f}s inside the content (over {p['silence_min_s']} s).",
                     {"fn": "fix_silence", "start": st, "end": en, "keep_s": 0.25}))

    for j in m["level_jumps"]:
        sev = "HUMAN_REVIEW" if abs(j["delta_db"]) >= 20 else "INFO"
        out.append(F("level_jump", sev, "MEASURED", 0.7, j["t"] - 0.3, j["t"] + 0.3,
                     f"Level jumps {j['delta_db']:+.1f} dB ({j['from_db']} to {j['to_db']} dBFS RMS, 300 ms windows)."))

    e = m["ending"]
    if e["abrupt"] and e.get("loop_seam") and p["allow_loop_seam"]:
        out.append(F("loop_seam", "INFO", "MEASURED", 0.6, dur - 0.5, dur,
                     f"Ends loud ({e['last_500ms_db']} dB) but at the same level as the start "
                     f"({e['first_500ms_db']} dB): looks like an intended loop seam."))
    elif e["abrupt"]:
        out.append(F("abrupt_ending", "AUTO_FIX", "MEASURED", 0.8, dur - 0.5, dur,
                     f"Audio is still loud in the last 50 ms ({e['last_50ms_db']} dBFS) with no decay.",
                     {"fn": "smooth_ending", "fade_s": 0.35}))

    if p["sfx_checks"]:
        curve = np.array(m["rms_curve_100ms_db"])
        if len(curve) > 50:
            k = len(curve)
            first, last = float(np.mean(curve[: k // 3])), float(np.mean(curve[-k // 3:]))
            peak_pos = int(np.argmax(np.convolve(curve, np.ones(10) / 10, "same"))) / k
            if peak_pos < 0.25 and last < first:
                out.append(F("no_payoff", "HUMAN_REVIEW", "MEASURED", 0.4, 0, dur,
                             f"Loudest moment is at {peak_pos:.0%} of the runtime and the end is quieter than the "
                             f"start ({last:.1f} vs {first:.1f} dB): weak buildup and payoff."))
    return out


def findings(p, m, tr, script_cmp, bal, cap, av, ai, dur, vc=None, cue=None):
    out = measured_findings(p, m, dur)
    stop = set(p["stopwords"])
    words = [w for s in tr["segments"] for w in s["words"]]

    # --- speech presence + Whisper confidence
    if p["expects_narration"] and not tr.get("skipped"):
        if len(words) < 5:
            out.append(F("no_speech", "HOLD", "MEASURED", 0.85, 0, dur,
                         f"Whisper found only {len(words)} words; narration is expected for profile {p['name']}."))
        else:
            for s in tr["segments"]:
                ps = [w["p"] for w in s["words"]]
                if len(ps) >= 4 and float(np.mean(ps)) < 0.45:
                    out.append(F("unclear_speech", "HUMAN_REVIEW", "MEASURED", 0.6, s["start"], s["end"],
                                 f"Whisper word confidence is low here (mean {np.mean(ps):.2f}): '{s['text'][:80]}'."))

    # --- script comparison
    if script_cmp:
        hold_sev = "HOLD" if p["missing_words_can_hold"] else "HUMAN_REVIEW"
        for i in script_cmp["issues"]:
            sw = i["script_words"].split()
            content = [w for w in sw if w not in stop]
            if i["type"] == "missing":
                strong = [w for w in content if len(w) >= 4]
                sev, conf = (hold_sev, 0.8) if strong else (("HUMAN_REVIEW", 0.4) if content else ("INFO", 0.3))
                out.append(F("missing_words", sev, "MEASURED", conf, i["start"], i["end"],
                             f"Script words not heard: '{i['script_words']}'. EARS never regenerates narration."))
            elif i["type"] == "extra":
                sev = "HUMAN_REVIEW" if (i.get("min_p", 0) >= 0.6 and any(w not in stop for w in i["heard"].split())) else "INFO"
                out.append(F("extra_words", sev, "MEASURED", 0.5, i["start"], i["end"],
                             f"Heard words not in the script: '{i['heard']}'."))
            else:
                hw = i["heard"].split()
                if len(content) > len([w for w in hw if w not in stop]) and len(sw) > len(hw):
                    out.append(F("missing_words", "HUMAN_REVIEW", "MEASURED", 0.5, i["start"], i["end"],
                                 f"Script '{i['script_words']}' but only '{i['heard']}' heard: a word may be missing."))
                    continue
                sev = "HUMAN_REVIEW" if content and i.get("min_p", 0) >= 0.5 else "INFO"
                out.append(F("wrong_words", sev, "MEASURED", 0.5, i["start"], i["end"],
                             f"Script '{i['script_words']}' but heard '{i['heard']}' (check wording or pronunciation)."))

    # --- dialogue vs music balance (Demucs stems)
    if bal and bal.get("speech_windows"):
        want = p["voice_over_music_min_db"]
        regs = bal.get("masked_regions", [])
        broad = bal["median_voice_over_music_db"] < 4 or bal["pct_windows_under_4db"] >= 50
        soft = not broad and (bal["median_voice_over_music_db"] < want or bal["pct_windows_under_4db"] >= 30)
        if soft:
            out.append(F("music_balance", "HUMAN_REVIEW", "MEASURED", 0.5, 0, dur,
                         f"Music often close to the voice (median {bal['median_voice_over_music_db']} dB, "
                         f"{bal['pct_windows_under_4db']}% of speech windows under 4 dB): listen and decide on ducking.",
                         {"fn": "duck_music", "duck_db": 6}))
        if regs and not broad and not soft:
            out.append(F("music_masking_local", "INFO", "MEASURED", 0.5, regs[0]["start"], regs[-1]["end"],
                         f"{len(regs)} short spots where music nears the voice; overall balance is fine "
                         f"(median {bal['median_voice_over_music_db']} dB)."))
        if broad:
            for r in regs[:8] or [{"start": 0, "end": dur, "min_margin_db": bal["p10_voice_over_music_db"]}]:
                out.append(F("music_masking", "AUTO_FIX", "MEASURED", 0.8, r["start"], r["end"],
                             f"Music is within {r['min_margin_db']} dB of the voice (median voice over music "
                             f"{bal['median_voice_over_music_db']} dB; want about {want:g} dB or more).",
                             {"fn": "duck_music", "duck_db": 8}))

    # --- caption sync
    if cap and cap.get("matched"):
        med, spread = cap["median_offset_s"], cap["spread_s"]
        if abs(med) > cap["tolerance_s"]:
            out.append(F("caption_offset", "AUTO_FIX", "MEASURED", 0.85, None, None,
                         f"Captions are {med:+.2f}s off the spoken words (median over {cap['matched']} captions).",
                         {"fn": "shift_captions", "offset_s": -med}))
        elif spread > 0.5:
            out.append(F("caption_drift", "HUMAN_REVIEW", "MEASURED", 0.6, None, None,
                         f"Caption offsets vary by {spread:.2f}s (10th to 90th percentile): drift, not a single shift."))

    # --- AV / SFX sync (cuts vs onsets)
    if av:
        if cue is None and av.get("median_lag_s") is not None and av["cuts_near_onset"] >= 8 \
                and abs(av["median_lag_s"]) >= 0.06 and av["lag_iqr_s"] <= 0.08:
            out.append(F("av_offset", "AUTO_FIX", "MEASURED", 0.6, None, None,
                         f"Audio hits land {av['median_lag_s'] * 1000:+.0f} ms from visual cuts on "
                         f"{av['cuts_near_onset']} cuts (consistent lag).",
                         {"fn": "retime_audio", "offset_s": -av["median_lag_s"]}))
        if p["sfx_checks"]:
            dens = av["onset_density_per_10s"]
            if dens < 2:
                out.append(F("sfx_sparse", "HUMAN_REVIEW", "MEASURED", 0.5, 0, dur,
                             f"Only {dens} sound onsets per 10 s: action may be missing SFX."))
            elif dens > 60:
                out.append(F("sfx_excessive", "HUMAN_REVIEW", "MEASURED", 0.4, 0, dur,
                             f"{dens} sound onsets per 10 s: SFX may be excessive or cluttered."))

    # --- voice character (Demucs vocal stem)
    if vc and vc.get("voiced_frames", 0) >= 30:
        sh = vc.get("share_within_1st_of_mode")
        if sh is not None and sh >= 0.40:
            out.append(F("voice_quality", "HUMAN_REVIEW", "MEASURED", 0.7, 0, dur,
                         f"Robotic or monotone voice: {sh:.0%} of voiced frames sit within 1 semitone of "
                         f"{vc['pitch_mode_hz']} Hz (natural narration measured 17 to 26%)."))
        cr, fl = vc.get("crest_db_median"), vc.get("flatness_median")
        if (cr is not None and cr < 6.0) or (fl is not None and fl > 0.012):
            out.append(F("voice_quality", "HUMAN_REVIEW", "MEASURED", 0.7, 0, dur,
                         f"Distorted or saturated voice: crest factor {cr} dB (natural 7.5 to 11), spectral "
                         f"flatness {fl} (natural under 0.007)."))

    # --- SFX cue sync (cue sheet)
    if cue and cue.get("cues"):
        lag = cue["global_lag_s"]
        if cue["cues_aligned_at_global_lag"] >= max(4, cue["cues"] // 3) and abs(lag) >= 0.04 and \
                cue["cues_aligned_at_global_lag"] >= cue["cues_aligned_at_zero"] + 3:
            med = cue.get("median_offset_s", lag)
            out.append(F("av_offset", "AUTO_FIX", "MEASURED", 0.85, None, None,
                         f"SFX land {med * 1000:+.0f} ms off the cue sheet ({cue['cues_aligned_at_global_lag']} "
                         f"of {cue['cues']} cues line up at that shift, {cue['cues_aligned_at_zero']} at zero).",
                         {"fn": "retime_audio", "offset_s": -med}))
        for r in cue.get("late_or_early", [])[:8]:
            out.append(F("sfx_offset", "HUMAN_REVIEW", "MEASURED", 0.6, r["cue_t"], r["cue_t"] + 0.2,
                         f"SFX '{r['name']}' is {(r['offset_s'] - cue.get('median_offset_s', 0)) * 1000:+.0f} ms off "
                         f"the other cues.", {"fn": "retime_cues"}))
        miss = cue.get("missing", [])
        if len(miss) >= max(3, cue["cues"] // 2):
            out.append(F("sfx_missing", "HUMAN_REVIEW", "MEASURED", 0.5, None, None,
                         f"{len(miss)} of {cue['cues']} cued impacts have no audible onset."))
        elif miss:
            out.append(F("sfx_missing", "INFO", "MEASURED", 0.4, None, None,
                         f"No clear onset for: {', '.join(r['name'] for r in miss[:6])} (soft sounds can hide)."))

    # --- AI listening review (AI_INFERRED, never above HUMAN_REVIEW)
    if ai.get("ran"):
        for r in ai["segments"]:
            q = r.get("parsed") or {}
            try:
                conf = float(q.get("confidence") or 0.5)
            except (TypeError, ValueError):
                conf = 0.5
            if not p["expects_narration"]:
                if q.get("distortion_or_crackle"):
                    out.append(F("ai_distortion", "INFO", "AI_INFERRED", min(conf, 0.3), r["start"], r["end"],
                                 "AI review reports distortion or crackle (low trust on non-speech audio)."))
                if q.get("impacts_feel_synced") is False:
                    out.append(F("ai_sync", "INFO", "AI_INFERRED", min(conf, 0.3), r["start"], r["end"],
                                 "AI review says impacts do not feel synced (low trust on non-speech audio)."))
                continue
            if not q.get("speech_present", True):
                continue
            vq = str(q.get("voice_quality", "natural")).lower()
            try:
                vqc = float(q.get("voice_quality_confidence") or conf)
            except (TypeError, ValueError):
                vqc = conf
            if vq in ("robotic", "distorted", "muffled"):
                out.append(F("voice_quality", "HUMAN_REVIEW" if vqc >= 0.7 else "INFO", "AI_INFERRED", vqc,
                             r["start"], r["end"], f"AI review hears a {vq} voice."))
            if q.get("clipping_or_crackle"):
                out.append(F("ai_crackle", "INFO", "AI_INFERRED", conf, r["start"], r["end"],
                             "AI review reports clipping or crackle (cross-check the MEASURED clipping finding)."))
            if q.get("music_too_loud_over_voice"):
                out.append(F("ai_music_loud", "INFO", "AI_INFERRED", conf, r["start"], r["end"],
                             "AI review says the music is too loud over the voice (cross-check MEASURED balance)."))
            mis = [w for w in (q.get("mispronounced_words") or []) if isinstance(w, str) and w.strip()]
            if mis:
                out.append(F("pronunciation", "HUMAN_REVIEW" if conf >= 0.7 else "INFO", "AI_INFERRED", conf,
                             r["start"], r["end"], f"AI review flags pronunciation of: {', '.join(mis[:6])}."))
    return sort_findings(out)


def sort_findings(fs):
    for f in fs:  # hard rule, whatever produced the finding
        if f["label"] == "AI_INFERRED" and f["severity"] == "HOLD":
            f["severity"] = "HUMAN_REVIEW"
    fs.sort(key=lambda f: (-SEV_RANK[f["severity"]], f["start"] if f["start"] is not None else -1))
    return fs


def status_of(fs) -> str:
    worst = max([SEV_RANK[f["severity"]] for f in fs] or [0])
    return STATUS_OF_SEV[worst]
