"""Checkpoint loading and Core ML export (encoder and head as separate models)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models.motion_cnn import MotionCNN


def load_checkpoint(path: Path) -> tuple[MotionCNN, dict]:
    cfg = json.loads((Path(path) / "config.json").read_text())
    model = MotionCNN(len(cfg["spec"]["channels"]), len(cfg["classes"]), width=cfg.get("width", 32),
                      embed_dim=cfg.get("embed_dim", 64))
    model.load_state_dict(torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, cfg


class EncoderExport(nn.Module):
    """Raw baseline-corrected window → embedding. Standardization is baked in."""
    def __init__(self, model: MotionCNN, mu, sd):
        super().__init__()
        self.encoder = model.encoder
        self.register_buffer("mu", torch.tensor(np.asarray(mu, dtype=np.float32)).view(1, -1, 1))
        self.register_buffer("sd", torch.tensor(np.asarray(sd, dtype=np.float32)).view(1, -1, 1))

    def forward(self, window):
        return self.encoder((window - self.mu) / self.sd)


class HeadExport(nn.Module):
    def __init__(self, model: MotionCNN):
        super().__init__()
        self.linear = model.head[1]  # Dropout is identity at inference

    def forward(self, embedding):
        return self.linear(embedding)


def export(checkpoint: Path, out_dir: Path, blend_alpha: float = 0.5, blend_tau: float = 0.1) -> dict:
    import coremltools as ct

    model, cfg = load_checkpoint(checkpoint)
    C, N = len(cfg["spec"]["channels"]), cfg["spec"]["n_samples"]
    enc = EncoderExport(model, cfg["mu"], cfg["sd"]).eval()
    head = HeadExport(model).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    common = dict(convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
                  minimum_deployment_target=ct.target.macOS14)
    with torch.no_grad():
        ex = torch.zeros(1, C, N)
        enc_ml = ct.convert(torch.jit.trace(enc, ex), inputs=[ct.TensorType(name="window", shape=(1, C, N))],
                            outputs=[ct.TensorType(name="embedding")], **common)
        emb = enc(ex)
        head_ml = ct.convert(torch.jit.trace(head, emb), inputs=[ct.TensorType(name="embedding", shape=tuple(emb.shape))],
                             outputs=[ct.TensorType(name="logits")], **common)
    for name, m in [("MotionEncoder", enc_ml), ("MotionHead", head_ml)]:
        m.short_description = f"wspr silent-mode {name} ({cfg.get('name', 'motion')})"
        dest = out_dir / f"{name}.mlpackage"
        if dest.exists():
            shutil.rmtree(dest)
        m.save(str(dest))
    meta = {"version": 1, "name": cfg.get("name", Path(checkpoint).name), "classes": cfg["classes"],
            "spec": cfg["spec"], "embed_dim": int(emb.shape[1]), "blend_alpha": blend_alpha, "blend_tau": blend_tau,
            "trained_on": cfg.get("trained_on", []), "loso_top1": cfg.get("loso_top1")}
    (out_dir / "motion_model.json").write_text(json.dumps(meta, indent=2))
    return meta


def parity(checkpoint: Path, out_dir: Path, n: int = 8, seed: int = 0) -> dict:
    """Max |PyTorch − Core ML| on random windows, for both models."""
    import coremltools as ct

    model, cfg = load_checkpoint(checkpoint)
    C, N = len(cfg["spec"]["channels"]), cfg["spec"]["n_samples"]
    enc = EncoderExport(model, cfg["mu"], cfg["sd"]).eval()
    head = HeadExport(model).eval()
    enc_ml = ct.models.MLModel(str(out_dir / "MotionEncoder.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
    head_ml = ct.models.MLModel(str(out_dir / "MotionHead.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
    rng = np.random.default_rng(seed)
    sd = np.array(cfg["sd"])[:, None]
    d_emb = d_log = 0.0
    for _ in range(n):
        x = (rng.normal(0, 1, (1, C, N)) * sd).astype(np.float32)
        with torch.no_grad():
            e_t = enc(torch.from_numpy(x)).numpy()
            l_t = head(torch.from_numpy(e_t)).numpy()
        e_c = enc_ml.predict({"window": x})["embedding"]
        l_c = head_ml.predict({"embedding": e_t.astype(np.float32)})["logits"]
        d_emb = max(d_emb, float(np.max(np.abs(e_t - e_c))))
        d_log = max(d_log, float(np.max(np.abs(l_t - l_c))))
    return {"max_abs_diff_embedding": d_emb, "max_abs_diff_logits": d_log, "n": n}
