"""MEASURED voice-character checks on the Demucs vocal stem, inside Whisper speech regions.

- pitch stability: per 40 ms voiced frame, f0 from autocorrelation (60 to 400 Hz). A robotic voice (vocoder,
  phase-zeroed FFT, stuck TTS) holds one pitch; natural speech moves. Reports the share of voiced frames within
  +/- 1 semitone of the most common pitch, and the pitch spread in semitones.
- saturation: per 50 ms speech frame, crest factor (peak over RMS, dB). Overdriven or bit-crushed voices are
  flattened (low crest) and gain extra harsh high-frequency energy relative to the 300 Hz to 3 kHz band.
"""
from __future__ import annotations

import numpy as np
import soundfile as sf


def _frames(x, n, hop):
    k = 1 + (len(x) - n) // hop if len(x) >= n else 0
    if k <= 0:
        return np.zeros((0, n), np.float32)
    idx = np.arange(n)[None, :] + hop * np.arange(k)[:, None]
    return x[idx]


def voice_character(vocals_wav, regions):
    x, sr = sf.read(vocals_wav, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:  # light decimation to 16 kHz-ish for pitch, keep sr for spectrum
        step = int(round(sr / 16000))
        xp, srp = x[::step], sr / step
    else:
        xp, srp = x, sr
    mask_p = np.zeros(len(xp), bool)
    mask = np.zeros(len(x), bool)
    for a, b in regions:
        mask_p[int(a * srp):int(b * srp)] = True
        mask[int(a * sr):int(b * sr)] = True
    # pitch
    n, hop = int(0.04 * srp), int(0.01 * srp)
    fr = _frames(xp, n, hop)
    fm = _frames(mask_p.astype(np.float32), n, hop).mean(axis=1) > 0.9 if len(fr) else np.array([])
    f0s = []
    if len(fr):
        rms = np.sqrt(np.mean(fr ** 2, axis=1))
        thr = np.percentile(rms[fm], 40) if fm.any() else 1
        lo, hi = int(srp / 400), int(srp / 60)
        for f, ok, r in zip(fr, fm, rms):
            if not ok or r < thr:
                continue
            f = f - f.mean()
            ac = np.correlate(f, f, "full")[n - 1:]
            if ac[0] <= 0:
                continue
            seg = ac[lo:hi] / ac[0]
            j = int(np.argmax(seg))
            if seg[j] > 0.5:
                f0s.append(srp / (lo + j))
    res = {"voiced_frames": len(f0s)}
    if len(f0s) >= 30:
        st = 12 * np.log2(np.array(f0s) / 100.0)
        hist, edges = np.histogram(st, bins=np.arange(st.min() - 0.5, st.max() + 1.0, 0.5))
        mode = edges[int(np.argmax(hist))] + 0.25
        res["pitch_mode_hz"] = round(float(100 * 2 ** (mode / 12)), 1)
        res["share_within_1st_of_mode"] = round(float(np.mean(np.abs(st - mode) <= 1.0)), 3)
        res["pitch_spread_st"] = round(float(np.percentile(st, 90) - np.percentile(st, 10)), 2)
    # saturation
    n2 = int(0.05 * sr)
    fr2 = _frames(x, n2, n2)
    m2 = _frames(mask.astype(np.float32), n2, n2).mean(axis=1) > 0.9 if len(fr2) else np.array([])
    if len(fr2) and m2.any():
        rms2 = np.sqrt(np.mean(fr2 ** 2, axis=1)) + 1e-9
        keep = m2 & (rms2 > np.percentile(rms2[m2], 50))
        crest = 20 * np.log10(np.max(np.abs(fr2[keep]), axis=1) / rms2[keep])
        res["crest_db_median"] = round(float(np.median(crest)), 2)
        spec = np.abs(np.fft.rfft(fr2[keep] * np.hanning(n2), axis=1)) ** 2
        fq = np.fft.rfftfreq(n2, 1 / sr)
        mid = spec[:, (fq >= 300) & (fq < 3000)].sum(axis=1) + 1e-12
        hf = spec[:, (fq >= 5000) & (fq < 10000)].sum(axis=1) + 1e-12
        res["hf_over_mid_db"] = round(float(np.median(10 * np.log10(hf / mid))), 2)
        # spectral flatness of speech frames (noise-like / buzzy spectra are flatter)
        s = spec[:, (fq >= 100) & (fq < 8000)] + 1e-12
        res["flatness_median"] = round(float(np.median(np.exp(np.mean(np.log(s), axis=1)) / np.mean(s, axis=1))), 4)
    return res
