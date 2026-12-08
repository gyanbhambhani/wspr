"""Prototype enrollment, the reference for Swift's `Prototypes`/`MotionClassifier`.

Frozen encoder → one mean L2-normalized embedding per word from the user's enrollment
windows. At inference: p = (1 − α)·softmax(head logits) + α·softmax(cos(e, P) / τ),
where labels without a prototype get prototype-probability 0."""
from __future__ import annotations

import numpy as np


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def build_prototypes(embeddings: np.ndarray, labels: np.ndarray, vocab: list[str]) -> dict[str, np.ndarray]:
    protos = {}
    E = l2n(np.asarray(embeddings, dtype=np.float64))
    for lab in vocab:
        sel = labels == lab
        if sel.any():
            protos[lab] = l2n(E[sel].mean(axis=0))
    return protos


def blend_probs(logits: np.ndarray, embeddings: np.ndarray, vocab: list[str],
                protos: dict[str, np.ndarray], alpha: float, tau: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    embeddings = np.asarray(embeddings, dtype=np.float64)
    p_head = softmax(logits)
    if alpha <= 0 or not protos:
        return p_head
    have = np.array([lab in protos for lab in vocab])
    P = np.stack([protos.get(lab, np.zeros(embeddings.shape[1])) for lab in vocab])
    sims = l2n(embeddings) @ P.T / tau
    sims[:, ~have] = -np.inf
    p_proto = softmax(sims)
    return (1 - alpha) * p_head + alpha * p_proto


def prototypes_json(model_id: str, vocab: list[str], protos: dict[str, np.ndarray], counts: dict[str, int],
                    alpha: float, tau: float) -> dict:
    return {"version": 1, "model_id": model_id, "alpha": alpha, "tau": tau, "labels": vocab,
            "prototypes": {k: [float(x) for x in v] for k, v in protos.items()}, "counts": counts}
