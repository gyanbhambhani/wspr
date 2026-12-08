"""Shared analysis logic for inspect_session.py and feasibility.py."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .align import (FEATURE_CHANNELS, add_magnitudes, audio_sample_times, baseline_correct,
                    detect_onset, epoch, measured_rate, primary_stream, rms_envelope)
from .features import window_features
from .io import Session

REST = "rest"


# ---------------------------------------------------------------- alignment checks

def nod_alignment(s: Session, k: float = 5.0) -> dict:
    """Finds the nod in rotation-rate magnitude after the 'Nod once now' cue.

    Returns onset/peak latency relative to the cue. The latency includes human
    reaction time (typically 250–500 ms to movement onset), so a clock error shows up
    as a latency far outside that range, or as disagreement with the audio check.
    """
    nod = s.calibration("nod")
    if nod is None:
        return {"error": "no nod calibration event"}
    m, loc = primary_stream(s.motion)
    m = add_magnitudes(m)
    t, rot = m["t"].to_numpy(), m["rot_mag"].to_numpy()
    still = s.calibration("still")
    if still is not None:
        base = rot[(t >= still["t_start"] + 0.5) & (t <= still["t_end"])]
    else:
        base = rot[(t >= nod["t_cue"] - 1.0) & (t < nod["t_cue"])]
    win = (t >= nod["t_cue"]) & (t <= nod["t_end"])
    if not win.any():
        return {"error": "no motion samples in nod window"}
    onset = detect_onset(t, rot, nod["t_cue"], nod["t_end"], base, k=k)
    i_peak = np.flatnonzero(win)[np.argmax(rot[win])]
    return {
        "bud": loc,
        "t_cue": float(nod["t_cue"]),
        "onset_latency_s": None if onset is None else onset - float(nod["t_cue"]),
        "peak_latency_s": float(t[i_peak] - nod["t_cue"]),
        "peak_rot_mag": float(rot[i_peak]),
        "baseline_mean": float(np.mean(base)) if len(base) else None,
        "baseline_std": float(np.std(base)) if len(base) else None,
        "snr": float((rot[i_peak] - np.mean(base)) / max(np.std(base), 1e-9)) if len(base) else None,
    }


def audio_onsets(s: Session, env_s: float = 0.01, k: float = 6.0) -> pd.DataFrame:
    """Per non-rest trial: first time after the cue that the audio RMS envelope exceeds
    the trial's own fixation-period baseline by k·std."""
    at = audio_sample_times(len(s.audio), s.audio_timing, s.audio_blocks, s.audio_rate)
    tc, rms = rms_envelope(s.audio, at, env_s, s.audio_rate)
    rows = []
    for _, tr in s.trials.iterrows():
        if tr["label"] == REST:
            continue
        b0 = tr["t_fixation"] if pd.notna(tr["t_fixation"]) else tr["t_cue"] - 0.8
        base = rms[(tc >= b0) & (tc < tr["t_cue"])]
        on = detect_onset(tc, rms, tr["t_cue"], tr["t_end"], base, k=k)
        rows.append({"trial_idx": tr["trial_idx"], "label": tr["label"],
                     "latency_s": None if on is None else on - tr["t_cue"]})
    return pd.DataFrame(rows, columns=["trial_idx", "label", "latency_s"]).astype({"latency_s": float})


def motion_onsets(s: Session, channel: str = "uacc_mag", k: float = 5.0) -> pd.DataFrame:
    m, _ = primary_stream(s.motion)
    m = add_magnitudes(m)
    t, x = m["t"].to_numpy(), m[channel].to_numpy()
    rows = []
    for _, tr in s.trials.iterrows():
        if tr["label"] == REST:
            continue
        b0 = tr["t_fixation"] if pd.notna(tr["t_fixation"]) else tr["t_cue"] - 0.8
        base = x[(t >= b0) & (t < tr["t_cue"])]
        on = detect_onset(t, x, tr["t_cue"], tr["t_end"], base, k=k)
        rows.append({"trial_idx": tr["trial_idx"], "label": tr["label"],
                     "latency_s": None if on is None else on - tr["t_cue"]})
    return pd.DataFrame(rows, columns=["trial_idx", "label", "latency_s"]).astype({"latency_s": float})


# ---------------------------------------------------------------- feasibility

@dataclass
class Dataset:
    X: np.ndarray          # (n, c, s), baseline-corrected
    X_raw: np.ndarray      # (n, c, s), not baseline-corrected
    offsets: np.ndarray    # (s,), seconds relative to cue
    labels: np.ndarray     # (n,) str
    groups: np.ndarray     # (n,) session id
    rate: float
    channels: list[str]
    dropped: dict          # session_id -> number of trials dropped for gaps


def build_dataset(sessions: list[Session], pre: float = 0.5, post: float = 0.5,
                  channels: list[str] | None = None, rate: float | None = None) -> Dataset:
    """Epochs every session at a common rate (median of measured per-session rates)."""
    channels = channels or FEATURE_CHANNELS
    streams = [primary_stream(s.motion)[0] for s in sessions]
    if rate is None:
        rate = float(np.median([measured_rate(m) for m in streams]))
    durs = np.concatenate([(s.trials["t_end"] - s.trials["t_cue"]).to_numpy() for s in sessions])
    dur = float(np.median(durs))
    Xs, labs, grps, dropped = [], [], [], {}
    for s, m in zip(sessions, streams):
        X, offsets, valid = epoch(m, s.trials, rate, pre=pre, post=post, channels=channels,
                                  fixed_duration=dur)
        dropped[s.session_id] = int((~valid).sum())
        Xs.append(X[valid])
        labs.append(s.trials["label"].to_numpy()[valid])
        grps.append(np.full(valid.sum(), s.session_id))
    X_raw = np.concatenate(Xs) if Xs else np.empty((0, len(channels), 0))
    return Dataset(X=baseline_correct(X_raw, offsets), X_raw=X_raw, offsets=offsets,
                   labels=np.concatenate(labs), groups=np.concatenate(grps), rate=rate,
                   channels=channels, dropped=dropped)


def sklearn_models(seed: int = 0) -> dict:
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
        "random_forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=seed),
    }


def loso_predict(model, F: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    pred = np.empty_like(y)
    for tr, te in LeaveOneGroupOut().split(F, y, groups):
        pred[te] = clone(model).fit(F[tr], y[tr]).predict(F[te])
    return pred


def summarize(y: np.ndarray, pred: np.ndarray, groups: np.ndarray, classes: list) -> dict:
    per_fold = {str(g): float(np.mean(pred[groups == g] == y[groups == g])) for g in np.unique(groups)}
    majority = float(max(np.mean(y == c) for c in classes))
    acc = float(np.mean(pred == y))
    return {
        "n": int(len(y)),
        "accuracy": acc,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "chance_majority": majority,
        "per_fold_accuracy": per_fold,
        "confusion": confusion_matrix(y, pred, labels=classes).tolist(),
        "classes": list(map(str, classes)),
        "binomial_p": float(binomtest(int(np.sum(pred == y)), len(y), majority, alternative="greater").pvalue),
    }


def evaluate_task(F: np.ndarray, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  n_permutations: int = 1000, scoring: str = "accuracy", cnn: bool = True,
                  cnn_epochs: int = 60, seed: int = 0, n_jobs: int = -1) -> dict:
    """LOSO evaluation of logreg, random forest and the CNN on one task."""
    from .models.motion_cnn import train_eval_cnn

    classes = sorted(np.unique(y).tolist())
    out = {}
    for name, model in sklearn_models(seed).items():
        pred = loso_predict(model, F, y, groups)
        res = summarize(y, pred, groups, classes)
        if n_permutations > 0:
            score, _, p = permutation_test_score(
                model, F, y, groups=groups, cv=LeaveOneGroupOut(), n_permutations=n_permutations,
                scoring=scoring, random_state=seed, n_jobs=n_jobs)
            res["perm_score"] = float(score)
            res["perm_scoring"] = scoring
            res["perm_p"] = float(p)
            res["n_permutations"] = n_permutations
        out[name] = res
    if cnn:
        yi = np.array([classes.index(v) for v in y])
        pred = np.empty_like(yi)
        for tr, te in LeaveOneGroupOut().split(X, yi, groups):
            pred[te] = train_eval_cnn(X[tr], yi[tr], X[te], len(classes), epochs=cnn_epochs, seed=seed)
        out["cnn"] = summarize(yi, pred, groups, list(range(len(classes))))
        out["cnn"]["classes"] = classes
    return out


def task_arrays(ds: Dataset, task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (mask, y) selection for a task: 'words' (non-rest labels) or 'rest_vs_word'."""
    if task == "words":
        mask = ds.labels != REST
        y = ds.labels[mask]
    elif task == "rest_vs_word":
        mask = np.ones(len(ds.labels), dtype=bool)
        y = np.where(ds.labels == REST, REST, "word")
    else:
        raise ValueError(task)
    return mask, y, ds.X[mask], ds.groups[mask]


def pre_cue_features(ds: Dataset, mask: np.ndarray) -> np.ndarray:
    """Features from the pre-cue period only. The label is unknown to the participant
    then, so decoding above chance here signals leakage or a confound."""
    sel = ds.offsets < 0
    F, _ = window_features(ds.X_raw[mask][:, :, sel], ds.rate, bands=[])
    return F
