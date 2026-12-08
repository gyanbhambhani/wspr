# wspr: turn any AirPods into a silent-speech input device

> This is the project spec as handed to the implementer. Implementation decisions that
> extend it are recorded in **Appendix A** at the end.

## 0. Working rules

wspr is an open-source, software-only system that lets a person dictate to their Mac by **whispering** or **silently mouthing** words while wearing AirPods. No camera, no custom hardware. Sensors: the AirPods **microphone** and **headphone motion** via `CMHeadphoneMotionManager` (attitude, rotation rate, user acceleration, gravity, sensor location). macOS 14+.

wspr is a Mac app only, delivered as a DMG from GitHub Releases or built from source with `make app` (`make dev` adds the ML tools).

The central bet, that jaw/face movement leaks into the AirPods motion stream strongly enough to classify mouthed words, is **unproven**. Milestone 1 measures it before anything else is built.

- Build milestones in order; after each, stop, summarize with numbers, wait for the human.
- Measure sensor properties (motion rate, jitter); never hard-code guesses.
- Never fabricate results; a clear negative result is valid.
- Recorded data stays local; `data/` is gitignored.
- Boring, well-known, pinned libraries.
- Tests for every data-format and alignment function.
- The shipped app never requires Python. Python is for research and training only.

## 1. Product vision

- **Whisper mode:** on-device whisper-tuned ASR.
- **Silent mode:** small motion model reads jaw movement from AirPods motion.
- **Self-labeling flywheel:** whisper-mode ASR word timestamps label simultaneous motion data.
- **Enrollment:** ~60 s of prompted NATO-alphabet mouthing personalizes the motion model on-device.
- **Delivery:** menu-bar `wspr.app` with push-to-talk hotkey that types into the focused app; signed, notarized DMG and buildable from source.

## 2. Platform

macOS 14+ on Apple Silicon; AirPods with head tracking; Xcode + Swift; Python 3.11+ with `uv`. Not sandboxed (Accessibility typing), hardened runtime. Developer ID + notarization needed for a warning-free DMG; until then releases ship unsigned with "right-click → Open" instructions.

## 3. Repository layout

```
wspr/
  SPEC.md  README.md  Makefile
  mac/  project.yml  WsprCore/  WsprLogger/  Wspr/  Models/
  release/  build_dmg.sh  dmg_background.png
  .github/workflows/  ci.yml  release.yml
  ml/  pyproject.toml
       wspr/  io.py align.py features.py datasets.py models/motion_cnn.py asr.py selflabel.py export_coreml.py
       scripts/  inspect_session.py feasibility.py eval_asr.py train_motion.py enroll.py
       tests/  test_io.py test_align.py synthetic.py
  data/sessions/   (gitignored)
  reports/         (gitignored except .gitkeep)
```

## 4. Session data format (Swift ↔ Python contract)

One directory per session: `data/sessions/<YYYYMMDD-HHMMSS>_<user>_<mode>/`

| File | Contents |
|---|---|
| `meta.json` | `schema_version`, `session_id`, `user_id`, `mode` (`voiced`\|`whisper`\|`mouthed`\|`mixed`), `airpods_model`, `macos_version`, `audio_sample_rate`, `audio_channels`, `prompt_set`, `app_version`, `notes` |
| `audio.wav` | Mono PCM from the AirPods mic at the device's native rate (no resampling in Swift). |
| `audio_timing.json` | Host time of the first audio sample in seconds since boot, plus raw `hostTime` and mach timebase numer/denom. |
| `motion.csv` | Per `CMDeviceMotion` sample: `t` (seconds since boot), `sensor_location` (`left`\|`right`\|`default`), `qw,qx,qy,qz`, `rot_x,rot_y,rot_z`, `uacc_x,uacc_y,uacc_z`, `grav_x,grav_y,grav_z` |
| `events.jsonl` | Per trial: `trial_idx`, `label`, `mode`, `t_cue`, `t_start`, `t_end` (seconds since boot); includes `rest` trials. |

### Clock rules

- `CMDeviceMotion.timestamp` is seconds since boot (same base as `ProcessInfo.systemUptime`).
- `AVAudioTime.hostTime` is mach ticks; convert with `mach_timebase_info`.
- Everything is stored as seconds since boot. UI events use `systemUptime`.
- Swift and Python tests verify the conversion on known values.
- `inspect_session.py` checks that a prompted nod lines up with a motion spike and reports the offset.

## 5. Milestones

### Milestone 1: Logger + feasibility test (the gate)

**1a. WsprLogger (Swift):** SwiftUI window app with `NSMotionUsageDescription` and `NSMicrophoneUsageDescription`. Shows AirPods motion connection status, audio input device, live motion rate and jitter. Session form: user id, mode, AirPods model, prompt set, reps per label. Protocol: calibration ("Sit still, look ahead" 5 s, then "Nod once now"); randomized balanced trials: fixation 1.0 s → word (`t_cue`) → response window 2.0 s → blank 0.8–1.5 s; `rest` trials; pause/resume; discard last trial (marked, not deleted). Prompt sets: `yesno`, `nato` (26 + rest), `commands` (space, delete, enter, send, cancel, rest). Continuous recording, incremental writes, no ML in the app.

**1b. Analysis (Python):** `inspect_session.py` (validation, motion rate per bud, gaps, jitter, plots with trial windows and audio RMS, nod offset). `feasibility.py` (epoch around response windows at the measured median rate; handcrafted features + raw-window CNN; logistic regression, random forest, 1D CNN; leave-one-session-out CV; accuracy, confusion matrix, permutation p-value with ≥1000 permutations for sklearn models; per mode, plus rest-vs-word; writes `reports/feasibility.md`).

**Human protocol:** 3 sessions × {voiced, whisper, mouthed} × `yesno` × 40 reps, seated, head still.

**Acceptance:** logger records ≥30 min without dropped files; validator passes; motion rate and nod offset reported; feasibility report with LOSO accuracy and permutation p-values per mode.

**Gate (human decides):** mouthed yes-vs-no LOSO ≥ 80% with p < 0.01 → proceed with silent mode. Mouthed fails but voiced/whisper succeed → continue whisper mode, silent mode stays research. Everything near chance → motion stream too smoothed; propose an external-IMU ceiling check.

### Milestone 2: Whisper mode (ASR)

Swift-native ASR (evaluate WhisperKit, whisper.cpp with Metal/Core ML) with word timestamps; choose by accuracy, latency, size, license. `asr.py` research harness; final WER/latency measured with the shipping engine via a Swift CLI `wspr-asr-eval`. Model downloaded on first launch with checksum to `~/Library/Application Support/wspr/models/`. Prompt set `sentences` (50 dictation sentences with reference text). `eval_asr.py` WER (jiwer) per mode and model size. Preprocessing experiments (gain, VAD) only if they measurably help. Stretch (ask first): LoRA fine-tune on whispered speech. **Acceptance:** WER table voiced vs whisper across ≥2 model sizes, latency, default-model recommendation.

### Milestone 3: Silent-mode motion model + enrollment (only if the gate passed)

Vocabulary: NATO + commands + rest. `motion_cnn.py` (< 1M params, < 5 MB). `train_motion.py` with LOSO, top-1/top-3, confusion matrix, augmentations. `selflabel.py` adds ASR-labeled whisper windows; report whether it helps. Encoder + classifier head exported separately to Core ML. Enrollment via prototype adaptation in Swift (mean embedding per word, blended with base-head probabilities). `enroll.py` reference implementation; on-device fine-tuning only if needed (ask first). **Acceptance:** LOSO table, enrollment before/after, Core ML export with parity test.

### Milestone 4: wspr.app

Menu-bar app (`LSUIElement`), configurable push-to-talk hotkey, onboarding (AirPods → mic → motion → Accessibility → ASR download → optional enrollment). On release: ASR if audio energy is above threshold, else motion model. Silent output v1: NATO → letters, commands → actions, prefix-match autocomplete. Typing via `CGEvent`. Shared prompt protocol in `WsprCore`. Settings: input device, hotkey, mode override, re-enroll, local session saving, open data folder, launch at login, hidden Research mode. **Acceptance:** end-to-end demo on a fresh user account with measured latency.

### Milestone 5: Packaging and release

Path A: `release/build_dmg.sh` (archive → Developer ID export → notarize → staple → DMG → notarize/staple DMG); `release.yml` on `v*` tags attaches DMG + SHA-256; documented secrets; unsigned fallback with right-click → Open; Sparkle auto-update (ask first). Path B: `make app`, `make dev`, `make test`; fresh clone with only Xcode reaches a running app, verified in CI.

## 6. Non-goals

Mobile apps; Mac App Store; Intel (unless free); open-vocabulary silent dictation; cameras/lip reading; servers, cloud sync, telemetry; multi-user training infrastructure.

## 7. Known risks

Smoothed/low-rate motion data; one bud at a time with switching; head-motion confounds at cue onset; Bluetooth call-profile audio quality when the AirPods mic is active; Apple API changes.

## 8. Decisions from the human (2026-12-07)

| Question | Answer |
|---|---|
| Hardware | AirPods Pro 3 (firmware 9B47), Apple M5 Pro, macOS 27.2.1 |
| Xcode | Xcode 27.2 installed |
| License | MIT |
| Apple Developer Program | No; ship unsigned for now |
| Repo | gyanbhambhani/wspr |

---

## Appendix A: implementation decisions (schema_version 1)

These extend section 4 without breaking it. `ml/wspr/io.py` is the reference reader.

**Extra `meta.json` fields:** `audio_device_name`, `prompt_labels`, `reps_per_label`, `schedule_seed` (reproduces the trial order), `timing` (fixation, response_window, blank_min/max, calibration_still, nod_window), `created_at`, and, written at close, `ended_at` and `end_reason` (`completed`, `stopped_by_user`, `no_audio`, `audio_format_changed`, ...). A missing `end_reason` means the logger did not close cleanly.

**`audio.wav`:** 16-bit PCM, mono (channel 0 of the input device), native rate. The header sizes are rewritten about once a second; after a crash the reader trusts the file length.

**`audio_timing.json`:** `first_sample_host_time`, `timebase_numer`, `timebase_denom`, `first_sample_t`, `sample_rate`.

**`audio_blocks.csv` (new):** `sample_index,frames,engine_sample_time,host_time`, one row per captured audio buffer. Each block is anchored to its own host time, so dropped audio, engine restarts, and clock drift can be detected and corrected offline (`align.audio_sample_times`, `align.audio_drift_report`).

**`events.jsonl`:** every line has a `kind`:
- `trial`: `trial_idx`, `label`, `mode`, `t_fixation`, `t_cue`, `t_start`, `t_end`. The word stays on screen for the whole response window, so `t_start == t_cue`. Times are taken when the UI state changes; the actual frame appears up to one display refresh later.
- `calibration`: `label` is `still` or `nod`, with `t_cue`, `t_start`, `t_end`.
- `discard`: `trial_idx` of a trial to exclude. Append-only, so a crash never corrupts earlier lines.
- `marker`: `label` ∈ `session_start`, `session_end`, `pause`, `resume`, `audio_config_change`, `motion_connect`, `motion_disconnect`, with `t`.

**Trial order:** block randomization (each block contains every label once; no repeat across block boundaries). Balanced throughout the session, which controls for fatigue and drift.

**Multiple buds:** analysis keeps the bud with the most samples per session (`align.primary_stream`). Samples from the other bud become gaps rather than being spliced in. Windows with gaps > 3× the median interval are dropped and counted in the report.

**Feasibility gate:** the gate reads the best of logistic regression / random forest with its permutation p-value (permuted within sessions). The CNN is reported with a binomial p-value but not used for the gate, because a binomial test treats correlated trials as independent. Each task also includes a **pre-cue control** (logistic regression on the 0.5 s before the word appears), which should be at chance.
