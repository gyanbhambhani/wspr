# wspr

Dictate to your Mac by **whispering** or **silently mouthing** words while wearing AirPods. No camera, no extra hardware: wspr uses only the AirPods microphone and the head-motion sensors that macOS already exposes.

> **Status: Milestone 1, research.** The core bet (that jaw movement during speech shows up in AirPods motion data) is unproven. Right now the repo contains a research logger and the analysis that tests this bet. There is no dictation app to download yet.

## Download

There is no release yet. When there is, it will be a DMG on the [Releases page](https://github.com/gyanbhambhani/wspr/releases). Releases are currently **unsigned**, so the first launch takes one extra step: right-click wspr in Applications, choose **Open**, then click **Open** again. You only do this once. Don't disable Gatekeeper.

## Build from source

Requirements: a Mac with Apple Silicon, macOS 14 or later, and Xcode. AirPods with head tracking (AirPods Pro, AirPods 3/4, AirPods Max).

```sh
git clone https://github.com/gyanbhambhani/wspr.git
cd wspr
make app          # builds ./build/WsprLogger.app (fetches a pinned XcodeGen if you don't have it)
make run-logger   # same, but saves sessions to ./data/sessions and opens the app
make dev          # also sets up the Python research tools (needs uv: brew install uv)
make test         # Swift + Python tests
```

## Milestone 1: is the signal there?

### 1. Record

1. Put in your AirPods. In **System Settings → Sound → Input**, select the AirPods.
2. Run `make run-logger`. Allow **Motion & Fitness** and **Microphone** access when asked.
3. Check the left panel: "AirPods motion: connected", a live motion rate, and the audio input showing your AirPods.
4. Fill in your user id, choose a mode, and press **Start session** (⌘↩). Keyboard shortcuts during a session: **P** pause (takes effect after the current trial), **⌫** discard the last trial, **Esc** stop.

Each session starts with 5 s of sitting still, then a single nod (used to check timing). After that, words appear one at a time. When a word appears, respond to it for 2 seconds:

- **voiced**: say it normally
- **whisper**: whisper it
- **mouthed**: move your mouth as if speaking, with no sound and no breath
- **rest** (shown as the word "rest"): do nothing

Keep your head still and look at the screen.

**Protocol:** record 3 sessions of each mode (voiced, whisper, mouthed), using the **Yes / No** prompt set with 40 reps per label. That's 9 sessions of about 5 minutes each. Take breaks between sessions. Seated, head still.

### 2. Analyze

```sh
cd ml
uv run python scripts/inspect_session.py ../data/sessions/<session>   # per-session check
uv run python scripts/feasibility.py ../data/sessions/*              # the gate
```

`inspect_session.py` validates the files and reports the measured motion sample rate, jitter, gaps, and which bud the data came from. It also reports the nod timing and audio-vs-motion onset alignment, and plots everything to `reports/<session>/`.

`feasibility.py` trains logistic regression, random forest, and a small CNN with leave-one-session-out cross-validation and permutation tests. It writes `reports/feasibility.md`.

## Privacy

Recordings stay on your Mac. `data/` and `reports/` are gitignored, and nothing is ever uploaded.

## Layout

- `mac/WsprCore`: Swift package with capture, clock handling, session file format, and prompt protocol
- `mac/WsprLogger`: the research logger app
- `ml/`: Python analysis and training (research only; the shipped app never needs Python)
- `SPEC.md`: full project spec and milestones

## License

MIT. See [LICENSE](LICENSE).
