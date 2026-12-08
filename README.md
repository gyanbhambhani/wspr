# wspr

Dictate to your Mac by **whispering** into your AirPods. Hold a key, whisper, let go, and the text appears wherever your cursor is. Everything runs on your Mac. No camera, no cloud.

Silent mode, where you just *mouth* words, is a research bet. wspr includes everything needed to test and train it, but no silent-mode model ships until real recordings show it works.

## Download

Get `wspr-<version>.dmg` from [Releases](https://github.com/gyanbhambhani/wspr/releases), open it, and drag wspr to Applications.

Current builds are **unsigned**, so the first time: right-click wspr in Applications → **Open** → **Open**. On macOS 15 and later, if there's no Open button, try to open wspr once, then click **Open Anyway** in System Settings → Privacy & Security. You only do this once. Please don't disable Gatekeeper.

On first launch, wspr walks you through:
1. connecting your AirPods
2. microphone access
3. motion access
4. Accessibility access (needed to type into other apps)
5. downloading the speech model (about 650 MB, verified by checksum; the first load takes a couple of minutes while macOS prepares it)

## Use

- **Hold ⌥Space**, whisper, release. The text is typed into the focused app. You can change the hotkey in Settings.
- **Silent mode** (once a model is installed): hold the key, mouth one NATO word (Alpha, Bravo, …), release. Commands:

  | Mouth | Does |
  |---|---|
  | space | types a space |
  | delete | backspace |
  | enter | accepts the autocomplete suggestion if there is one, otherwise Return |
  | send | ⌘↩ |
  | cancel | erases the word you're spelling |

- **Mode**: Auto uses whisper mode when it hears sound and silent mode otherwise. You can force one in the menu.
- **Settings**:
  - microphone, and a "keep mic open" option for faster starts
  - speech model size
  - local session saving
  - launch at login
  - Research mode, which adds the session logger to the menu

## Build from source

You need Apple Silicon, macOS 14 or later, and Xcode.

```sh
git clone https://github.com/gyanbhambhani/wspr.git && cd wspr
make app          # ./build/wspr.app (fetches a pinned XcodeGen if needed)
make run          # build and open
make logger       # ./build/WsprLogger.app, the research logger
make dev          # also sets up the Python research tools (needs uv: brew install uv)
make test         # Swift + Python tests
make dmg          # ./build/wspr-<version>.dmg (see RELEASING.md)
```

## Status

| Milestone | State |
|---|---|
| 1. Logger + feasibility test | Built and tested on synthetic data. **Waiting on real recordings** (protocol below). |
| 2. Whisper mode | Built. WhisperKit, pinned and checksummed models. Evaluated so far on macOS text-to-speech only (below). |
| 3. Silent-mode model + enrollment | Pipeline built and parity-tested (Python ⇄ Swift ⇄ Core ML). **No model trained**: needs recordings, and depends on milestone 1. |
| 4. wspr.app | Built: menu bar, hotkey, onboarding, typing, enrollment, settings. End-to-end demo on real AirPods pending. |
| 5. DMG + release | `make dmg` and the tag-triggered release workflow work, unsigned. Signing is ready once secrets exist. |

### Whisper mode so far (text-to-speech proxy, not real whispering)

50 sentences spoken by macOS `say` (voice "Samantha") and by its "Whisper" voice, transcribed by the shipping engine on an M5 Pro:

| Model | Voiced WER | Whispered WER | Median latency |
|---|---|---|---|
| tiny.en | 1.7% | 29.9% | 0.04 s |
| base.en | 2.8% | 16.3% | 0.05 s |
| small.en | 1.1% | 10.2% | 0.13 s |
| large-v3 turbo (default) | 1.1% | 6.9% | 0.39 s |

Real whispering through the AirPods' call-mode microphone will be harder. Re-run with recorded `sentences` sessions (below).

## Research protocol

Do these with the logger (`make run-logger`, or Research mode in wspr). In System Settings → Sound, set the AirPods as the input. Sit still and keep your head still.

1. **Is the jaw signal there? (Milestone 1)** Record 3 sessions each of *voiced*, *whisper* and *mouthed*, using the **Yes / No** set with 40 reps per label (about 5 min each). Then run:
   ```sh
   cd ml
   uv run python scripts/inspect_session.py ../data/sessions/<one session>
   uv run python scripts/feasibility.py ../data/sessions/*
   ```
2. **Whisper accuracy (Milestone 2)**: record 1 *voiced* and 1 *whisper* session with the **Sentences** set. Then run:
   ```sh
   make asr-eval && cd ml
   uv run python scripts/eval_asr.py ../data/sessions/*   # only `sentences` sessions are used
   ```
3. **Silent mode (Milestone 3, only if step 1 passes)**: record at least 3 *mouthed* sessions with the **NATO** and **Commands** sets. Then run:
   ```sh
   uv run python scripts/train_motion.py ../data/sessions/*_mouthed --selflabel ../data/sessions/*_whisper
   uv run python scripts/enroll.py --checkpoint checkpoints/motion-v1 --enroll <session> --test <session>
   uv run python scripts/export_coreml.py checkpoints/motion-v1          # → mac/Models, bundled by make app
   ```
   To try a model without rebuilding, copy the exported files to `~/Library/Application Support/wspr/motion/`.

Reports go to `reports/`. Recordings stay in `data/`. Both are gitignored, and nothing is uploaded.

## Layout

- `mac/WsprCore`: Swift package
  - capture, clock, session format, prompts
  - motion preprocessing and classifier, prototypes, spelling
  - `WsprASR`: WhisperKit and the model store
  - `wspr-asr-eval` CLI
- `mac/Wspr`: the menu-bar app
- `mac/WsprLogger`: the research logger
- `ml/`: Python research and training (the app never needs Python)
- `release/`: DMG script and art
- `site/`: website
- `SPEC.md`, `RELEASING.md`

## License

MIT. See [LICENSE](LICENSE). WhisperKit and the OpenAI Whisper weights are MIT-licensed as well.
