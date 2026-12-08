"""Self-labeling: ASR word timestamps from whispered speech label the simultaneous motion.

Each recognized vocabulary word becomes a weakly-labeled motion window, anchored so it
lines up with prompted windows (prompted windows are anchored at the cue; speech starts
roughly `onset_offset` seconds after the cue, measured in Milestone 1)."""
from __future__ import annotations

import numpy as np

from .asr import Utterance, transcribe, utterances
from .datasets import LabeledWindows, WindowSpec, windows_for_anchors
from .vocab import normalize_word


def words_to_anchors(utts: list[Utterance], asr_result: dict, onset_offset: float, min_prob: float):
    """Returns per-session lists of (anchor time, label, weight)."""
    by_id = {u.id: u for u in utts}
    out: dict[str, list[tuple[float, str, float]]] = {}
    for it in asr_result["items"]:
        u = by_id[it["id"]]
        for w in it["transcript"]["words"]:
            label = normalize_word(w["word"])
            if label is None or w["probability"] < min_prob:
                continue
            anchor = u.t0 + float(w["start"]) - onset_offset
            out.setdefault(u.session_id, []).append((anchor, label, float(w["probability"])))
    return out


def selflabel_windows(sessions, spec: WindowSpec, model_id: str, onset_offset: float = 0.45,
                      min_prob: float = 0.5, weight: float = 0.5, asr_result: dict | None = None) -> LabeledWindows:
    """Weakly-labeled windows from whisper/mixed sessions. `asr_result` can be injected (tests)."""
    sess = [s for s in sessions if s.mode in ("whisper", "mixed", "voiced")]
    utts = [u for s in sess for u in utterances(s)]
    if not utts:
        return LabeledWindows(np.empty((0, len(spec.channels), spec.n_samples)), np.array([]), np.array([]), np.array([]))
    res = asr_result if asr_result is not None else transcribe(utts, model_id)
    anchors = words_to_anchors(utts, res, onset_offset, min_prob)
    parts = []
    for s in sess:
        a = anchors.get(s.session_id, [])
        if not a:
            continue
        times = np.array([x[0] for x in a])
        X, ok = windows_for_anchors(s.motion, times, spec)
        labels = np.array([x[1] for x in a])[ok]
        probs = np.array([x[2] for x in a])[ok]
        parts.append(LabeledWindows(X, labels, np.full(len(labels), f"selflabel:{s.session_id}"), weight * probs))
    if not parts:
        return LabeledWindows(np.empty((0, len(spec.channels), spec.n_samples)), np.array([]), np.array([]), np.array([]))
    return LabeledWindows.concat(parts)
