# Validation

This summarises the study that tuned the EARS 1.1 detection rules this package ships (`engine_version` "1.1" in
every report). The study ran on one creator's production machine in December 2026. The test media are not in this
repository because they are excerpts of published videos.

## Method

- **Material:** 30-second excerpts of posted Shorts in three styles: English narration over music, Tagalog/Taglish
  narration over music, and an SFX-driven Short with no narration.
- **Defects:** each sample got exactly one defect, added with numpy and ffmpeg, or was left clean as a control.
- **Blind:** the answer keys were separate files that the tool never read.
- **Round 1:** 25 samples (EARS 1.0). The misses were studied and the rules tuned into EARS 1.1.
- **Round 2 (held out):** 25 new samples with different excerpts, defect types and strengths. Each used the
  episode's real script text and caption timings.
- **Scoring:** abrupt endings were scored only on full-length files (every excerpt is cut mid-sound), and AV offsets
  only on the SFX-driven Short.

## Results

| Category | Round 1 (1.0) found / false alarms | Round 2 held-out (1.1) found / false alarms |
|---|---|---|
| Clipping | 2/2, 0/23 | **2/2, 0/23** |
| Inserted silence | 2/2, 0/23 | **2/2, 0/23** |
| Caption timing shift | 2/2, 0/16 | 2/2, 4/15 |
| AV / SFX offset (cue sheet) | 0/1, 0/2 | **2/2, 0/2** |
| Music overpowering speech | 2/2, 6/23 | 1/2, 3/23 |
| Missing word | 1/2, 4/20 | 2/2, 10/19 |
| Robotic / distorted voice | 0/3, 0/22 | 2/4, 0/21 |
| Abrupt ending | 1/1, 2/2 | 0/1, 0/3 |
| **All** | **10/15 found, 12/131 false alarms** | **13/17 found, 17/129 false alarms** |

Notes on the false alarms:

- **Caption shift:** real Tagalog captions already ran 0.18 to 0.22 s early, which trips the 0.2 s tolerance. You can
  raise `caption_tolerance_s` to 0.25 in a custom profile (untested on held-out data).
- **Missing words:** reliable in English (every cut word was found). Most false alarms came from Tagalog spelling
  and compound variants, and from scripts that differed from the final edit. That is why `narrated_tl` sends missing
  words to review instead of HOLD. Use the exact final narration text as the script.
- **Music balance:** Demucs leaks loud music into the voice stem, and some posted masters already sit within 4 dB.
  Treat a balance finding as "listen", not "fix".

## Speech recognition

Word error rate of full posted episodes against their real scripts, Whisper medium:

| | Whisper medium | Audio LLM (Gemma 4 E4B) transcription |
|---|---|---|
| Tagalog / Taglish (3 episodes) | 11.5%, 16.1%, 21.5% | 15.4%, 19.0%, 57.7% |
| English (2 episodes) | 0.9%, 3.2% | 9.3%, 30.3% |

Whisper identified Tagalog with probability 0.99 or higher every time. About 1 Tagalog word in 6 came back spelled
differently from the script, mostly compounds and loanwords.

## The AI listening review

Gemma 4 E4B, with real audio input through llama.cpp, transcribed a known English clip at 96.6% recall. But in QC
it rated every voice "natural", including robotic ones, flagged no pronunciation issues across 50 runs, and invented
sounds for non-speech audio (a pure 440 Hz tone became "a dog barking"). Every detection in the table above is
MEASURED. That is why the AI review is off by default, can never raise HOLD, and is labelled experimental.

## Speed and resources (from the study machine)

- About 30 to 40 s for a 30 s Short, and an estimated 1.5 to 2 min for a 90 s video, with Whisper medium and
  Demucs on the CPU.
- The optional AI review used about 4.6 GB of VRAM for the model (6.8 GB peak on the whole card). It loaded in about
  5 s and took about 1 s per 22 s window. Memory is released after every run.

## What this means in practice

| Safe to automate | Needs a human listen |
|---|---|
| Clipping (HOLD) | Robotic or odd voices |
| Inserted silence (auto-fix) | Music balance |
| Loudness and true peak (auto-fix) | Missing words in Tagalog, or with an inexact script |
| SFX offset with a cue sheet (auto-fix) | Loop seam vs bad cut |
| Caption shift (auto-fix, check the tolerance for your caption style) | Pronunciation, comedic timing, naturalness |

## Listening (0.2.0)

A small first test on one creator's own files (December 2026), not a benchmark. The knock film was also used to choose the
thresholds, so expect somewhat lower numbers on new videos.

| Test | Result |
|---|---|
| Name 12 single recorded effects (`listen_to_media`) | 8 right first, 2 more as the second or third name. Wrong: footsteps called knocking, a candle being blown out called a breath |
| 24 knocks at known times in a 7.5 minute film with narration, rain and music (`find_sound`) | "clear": 5 found, 0 false. "clear" or "likely": 6 found, 3 not on the list. With "maybe": 13 found, 12 not on the list |
| The old tagger alone on the first 20 of those knocks | 0 found |
| Sounds that are not there ("an elephant", "a baby crying") in 3 minutes | not reported as found |
| Same narrator in 6 recordings from 4 videos (`compare_voices`, first 5 s to 60 s) | 0.67 to 0.97 |
| Different speakers | -0.04 to 0.43 |
| Who says each line, with a known recording per character (103 lines, narration in the mix) | 3 wrong, not counting a character who imitates another on purpose |

What this means: trust "clear", check "likely" by ear, and use "maybe" as a list of places to look. Sounds under speech are
often missed. Taking the talking out (`under_speech`) raised the knocks found by only one or two. Guessing the number of speakers
without example recordings was unreliable, so EARS does not offer it.
