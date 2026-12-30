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

## Listening (0.3.0)

Tested in December 2026 on four finished cartoon shorts by one creator, each about 70 seconds long, with narration,
character voices, music and effects. Two of the four are two mixes of the same film. The answer key is the build script of
each film, which says when every effect plays and what every line is. Three of them came with their separate tracks. The
thresholds were chosen on these films, so expect lower numbers on new videos. This is not a benchmark.

Same films and same questions, 0.2.0 against 0.3.0:

| | 0.2.0 | 0.3.0 |
|---|---|---|
| Effects at known times found by `find_sound` ("clear" or "likely"), of 110 | 14 | 24 |
| Found at a time where the key has nothing | 19 | 11 |
| Sounds that are in none of the films, reported as found (48 questions) | 25 | 9 |
| `found: false` together with a list of times | 17 | 0 |
| A match marked down because of the same sound in other words | 1 | 0 |
| Spoken lines written down by `listen_to_media`, of 133 | 129 | 130 |
| Named sounds that were wrong | 20 of 46 | 2 of 16 |
| Child, woman or man: right, wrong, "too short to tell" | 117, 12, 0 | 114, 5, 11 |
| The same with a known recording of each voice (one film, two mixes, 60 lines) | not measured | 57, 0, 3 |
| Part-listens that give the same words as the whole file, of 12 | 4 | 12 |
| Time to listen to the four films (16 GB graphics card) | 114 s | 98 s |

The quiet line. In one mix a key line sat about 12 dB under the narration. 0.2.0 wrote the words down and gave no warning;
listening from another start, it lost the line. 0.3.0 hears it from every start (13 of 13 part-listens; 0.2.0: 3) and says
"hard to hear: about 12 dB quieter than the other lines. Raise this line about 6 dB." In the remix, where the line is
about 6 dB under, it says "clear".

`checklist_check`, each need asked at its time:

| Asked | With the separate tracks (three films) | The finished mix alone (four films) |
|---|---|---|
| Real effects | of 76: 14 heard clearly, 7 there and loud enough, 9 there but covered, 34 there but unclear, 12 not heard | of 110: 24 heard clearly, 6 there but unclear, 80 not heard |
| Sounds that are not in the film | of 108: 68 not heard or missing, 37 there but unclear, 3 heard clearly | of 144: 139 not heard, 1 there but unclear, 4 heard clearly |
| Real lines | 102 of 102 heard clearly | 132 of 133 heard clearly, 1 there but quiet (the line above) |
| Made-up lines | 18 of 18 missing | of 24: 11 missing, 13 not heard |

A third of the not-there sounds were asked at the time of a real effect, a third at another time, a third with no time.
The 37 "there but unclear" answers were all asked at a time where an effect does play in the tracks: 28 at the time of a
real effect on purpose, 9 at three moments that were picked as empty and were not. Something does sound there, and EARS
cannot tell whether it is the sound that was asked for. All the false "heard clearly" answers were asked with no time.

A check on three films that played no part in choosing the limits (two more shorts and a 7-minute film by the same
creator): the words and the line ratings were the same from every start, in 9 of 9 part-listens. Against the long film's
own script, 98% of its 959 words were written down in the right order, and the 7 minutes took 2.3 minutes to listen to.
The first run on it showed a fault the four films above had not: twice, the second listen invented the same polite
sentence over a pause, and once EARS called that invented line "buried". The speaking-speed check and the phrase check
described in the changelog removed both. What is left on that film is one false warning: a line with two foreign words
came back as "the words came out unclear".

What this means:

- Trust the line ratings. They are measured, and the same from every start time.
- A warning that says "the words came out unclear" is a softer one: names and foreign words can cause it too.
- The checklist needs the separate tracks to tell covered from missing. Without them "not heard" means just that: it may
  be missing, or it may be covered.
- Finding short effects in a full mix is still the weak part. About one effect in five is found, and the gain over
  0.2.0 comes from one film: on another, 0.3.0 finds fewer (2 of 28, was 4), because the rule that removed most false
  finds also turns down a true find when a look-alike fits better (running tap water also fits "spraying"). Such moments
  are now reported as "fits it well, but fits spraying even better".
- The same rule turns down some clean single recordings. Of three recordings of one animal call that 0.2.0 called
  "likely", two now come back as "fits it well, but fits cat even better". That is what the model hears, but it reads as
  a miss when you know what the recording is.
- Even with the tracks, EARS can vouch for the name of fewer than half of the effects. For the rest it can only say that
  something sounds there, how loud it is next to everything else, and what to change if it is covered. Some effects are not
  recognised even alone (one recording of a hen, a designed "scare hit").
- Give the time. A sound asked for with no time is wrongly "heard clearly" about once in twelve.
- Fewer sounds get a name than in 0.2.0 (16 instead of 46), but the names are nearly all right. The rest are "unknown
  sound" with the names they could be.
- Child, woman or man is read from pitch. Without known voices 5 of 130 lines were wrong: four marked as a guess, and a
  low, growling woman read as a man. With a known recording of each voice, none.
- The limits (9 dB and 15 dB under the other lines, 6 dB over the rest for a sound) are rules of thumb that fit these
  films. All four films are by one maker, in one style, in English.

A bigger model does not fix the weak part. The large PE-A-Frame model (`facebook/pe-a-frame-large`, 5.8 GB) was tried in
place of the small one on the same four films and questions:

| | Small (default) | Large |
|---|---|---|
| Effects found by `find_sound`, of 110, with EARS's limits as they are | 24 | 29 |
| Found at a time where the key has nothing | 11 | 29 |
| Sounds that are in none of the films, reported as found (48 questions) | 9 | 24 |
| The same three counts with the large model's limit raised until it also reports 9 | 24, 11, 9 | 18, 7, 9 |
| A sound that is in the film scores higher than one that is not (0.5 is chance) | 0.57 | 0.59 |
| Single clean recordings it finds, of 13 | 5 | 8 |
| Time to find the asked sounds in one 74-second film | 13 s | 26 s |
| Graphics memory used while listening | 2.7 GB | 4.9 GB |

The large model scores everything higher, the sounds that are not there too, so with the same limits it finds a little
more and raises almost three times the false alarms. At the same strictness it finds no more than the small one. It does
recognise more clean single recordings. The small model stays the default; `EARS_SOUND_MODEL` points EARS at another one.

## Finding your own recording (0.3.0)

`find_recording` was tested in December 2026 against the build scripts of two films by one creator. Each script says which
sound file was put where, at which pitch and how loud, so every placement is known. This is not a benchmark: one maker,
two films.

The film the rule was set on: a 74-second short with 171 placements of 59 recordings. Most are short (clicks, clucks,
thumps, creaks), and many sit under narration and music.

| | The finished mix alone | With the separate tracks |
|---|---|---|
| Placements found, no times given | 134 of 171 | 146 of 171 |
| Placements found, times given | 139 of 171 | 151 of 171 |
| Finds at a place where the recording does not play | 0 | 0 |
| Finds at a wrong time that was given on purpose (212 times) | 0 | 0 |
| How well a find comes through (no times given) | 42 loud enough, 32 covered (an estimate), 60 just "there" | 93 loud enough, 51 covered, 2 just "there" |

A film that played no part in setting the rule: 7 minutes, 102 placements of 11 recordings, the mix alone. Its maker
mostly used pieces of longer files: one footstep out of a 14-second walk, the last of three knocks.

| What was given | Placements found | Finds at a place where the recording does not play |
|---|---|---|
| The piece that went in (`part`) and the pitch | 73 of 102 | 0 |
| The piece, but no pitch | 51 of 102 | 0 |
| The whole file and the pitch (77 placements tried) | 30 of 77 | 0 |
| The piece and the pitch, on those same 77 | 53 of 77 | 0 |

On this film 106 wrong times were given on purpose, and nothing was found at any of them.

Recordings that are not there. 872 searches were run for sound files that are in none of three films (other effects by
the same maker, each at two pitches). The decoy rule alone let 2 false finds through. Both were a single piano note that
matched a note of the same pitch played by a synthesizer. That is why a find must also be sharp in time: with that rule
both are refused (EARS says "a sound of the same pitch is there"), and not one true find on the first film was lost.

Speed, on a 10-core desktop CPU, no graphics card used: 0.8 seconds for one recording at one pitch in the 74-second film,
about 6 seconds for a short piece in the 7-minute film. Long recordings are slow: a 14-second file in the 7-minute film takes one to two minutes for each pitch.

What this means:

- A find can be trusted. No false find in about 1,100 searches (the 872 above and those for the two films' own
  recordings), and none at more than 500 wrong times given on purpose.
- "Not found" is not proof that a sound is missing. From the mix alone about one placement in five is missed even when
  everything is given right, with the tracks about one in eight. The usual misses: low thumps (floor creaks and stomps
  look like each other, so EARS asks more proof and does not get it), very quiet layers, short quiet paper noise, and
  sounds that had bass added afterwards.
- Give the piece and the pitch. From whole files 4 placements in 10 were found where the pieces gave 7 in 10. Without
  the pitch, every placement that went in higher or lower is missed.
- From the mix alone, how well a find comes through is settled for about half of them. The rest are just "there". With
  the tracks nearly every find gets a measured answer, and what covers it is named.
- A steady note or hum cannot be proven, as said above. Two cuts of the same take can match each other. A sound made in
  code has no recording to look for.
