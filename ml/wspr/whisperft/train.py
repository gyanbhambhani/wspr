"""Encoder-only LoRA fine-tuning of Whisper on whispered speech through a simulated
AirPods channel, and a matched base-vs-finetuned evaluation.

Why encoder-only: whispering is an acoustic problem (no voicing, low energy). Adapting
only the encoder leaves Whisper's decoder (its language model and timestamp behaviour,
which WhisperKit relies on) untouched, and stops the model from memorising the training
texts (every EARS speaker reads the same 12 passages).
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..asr import normalize_text, wer
from .channel import RATE, airpods_channel, prepare
from .sources import Row, read_audio

BASE_MODEL = "openai/whisper-large-v3-turbo"
BASE_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
ENCODER_LORA_TARGETS = r"model\.encoder\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|fc1|fc2)"
MAX_SECONDS = 29.5


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_base(dtype=torch.float32):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=dtype)
    return proc, model


def add_lora(model, r: int = 32, alpha: int = 64, dropout: float = 0.05):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=ENCODER_LORA_TARGETS, bias="none")
    return get_peft_model(model, cfg)


def load_clip(row: Row) -> np.ndarray:
    x, r = read_audio(row.path)
    assert r == RATE, (row.path, r)
    return x.astype(np.float32)


def condition(x: np.ndarray, rng: np.random.Generator, clean_prob: float) -> np.ndarray:
    if rng.random() >= clean_prob:
        x = airpods_channel(x, rng)
    return prepare(x)


class Batcher:
    def __init__(self, proc, rows: list[Row], clips: dict[str, np.ndarray]):
        self.proc, self.rows, self.clips = proc, rows, clips
        tok = proc.tokenizer
        tok.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
        self.labels = {r.id: tok(" " + r.text.strip()).input_ids for r in rows}
        self.start = proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")

    def features(self, audios: list[np.ndarray]) -> torch.Tensor:
        f = self.proc.feature_extractor(audios, sampling_rate=RATE, return_tensors="pt")
        return f.input_features

    def make(self, batch: list[Row], rng: np.random.Generator, clean_prob: float):
        feats = self.features([condition(self.clips[r.id], rng, clean_prob) for r in batch])
        seqs = [self.labels[r.id] for r in batch]
        seqs = [s[1:] if s and s[0] == self.start else s for s in seqs]  # model re-adds the start token
        n = max(map(len, seqs))
        labels = torch.full((len(seqs), n), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            labels[i, : len(s)] = torch.tensor(s)
        return feats, labels


@dataclass
class TrainConfig:
    epochs: int = 4
    batch: int = 4
    accum: int = 2
    lr: float = 1e-4
    warmup: int = 50
    clean_prob: float = 0.2
    rank: int = 32
    seed: int = 0
    max_steps: int | None = None
    log_every: int = 10
    sources: list[str] = field(default_factory=lambda: ["ears", "hebrish", "tts"])


def train(rows: list[Row], out_dir: Path, cfg: TrainConfig, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    train_rows = [r for r in rows if r.split == "train" and r.source in cfg.sources]
    clips = {r.id: load_clip(r) for r in train_rows}
    train_rows = [r for r in train_rows if len(clips[r.id]) / RATE <= MAX_SECONDS]
    dev = device()
    proc, model = load_base()
    model.config.forced_decoder_ids = None
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = add_lora(model, r=cfg.rank)
    model.print_trainable_parameters()
    model.to(dev).train()
    b = Batcher(proc, train_rows, clips)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_rows) / (cfg.batch * cfg.accum))
    total = cfg.max_steps or steps_per_epoch * cfg.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg.warmup) * max(0.0, 0.5 * (1 + math.cos(math.pi * s / total))))
    log(f"train items {len(train_rows)} ({', '.join(cfg.sources)}), {steps_per_epoch} steps/epoch, {total} steps on {dev}")
    step, t0, hist = 0, time.time(), []
    while step < total:
        order = list(train_rows); random.shuffle(order)
        chunk = cfg.batch * cfg.accum
        for i in range(0, len(order), chunk):
            if step >= total:
                break
            loss_sum = 0.0
            for j in range(i, min(i + chunk, len(order)), cfg.batch):
                feats, labels = b.make(order[j: j + cfg.batch], rng, cfg.clean_prob)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "mps"):
                    loss = model(input_features=feats.to(dev), labels=labels.to(dev)).loss / cfg.accum
                loss.backward()
                loss_sum += float(loss.detach())
            loss = torch.tensor(loss_sum)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            hist.append(float(loss)); step += 1
            if step % cfg.log_every == 0 or step == total:
                log(f"step {step}/{total} loss {np.mean(hist[-cfg.log_every:]):.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.2f}s/step")
    model.save_pretrained(out_dir / "adapter")
    info = {"base_model": BASE_MODEL, "base_revision": BASE_REVISION, "config": cfg.__dict__, "steps": step,
            "train_items": len(train_rows), "loss_curve": hist, "seconds": time.time() - t0}
    (out_dir / "train.json").write_text(json.dumps(info, indent=1))
    return info


# ------------------------------------------------------------------ evaluation

def eval_conditions(rows: list[Row], seed: int = 1234) -> dict[str, dict[str, np.ndarray]]:
    """Fixed test audio per condition, so every model is scored on identical inputs."""
    out = {"clean": {}, "airpods": {}}
    for k, r in enumerate(rows):
        x = load_clip(r)
        out["clean"][r.id] = prepare(x)
        out["airpods"][r.id] = prepare(airpods_channel(x, np.random.default_rng(seed + k)))
    return out


@torch.no_grad()
def transcribe(model, proc, audios: list[np.ndarray], batch: int = 8) -> list[str]:
    dev = next(model.parameters()).device
    texts = []
    for i in range(0, len(audios), batch):
        f = proc.feature_extractor(audios[i: i + batch], sampling_rate=RATE, return_tensors="pt").input_features
        ids = model.generate(input_features=f.to(dev), language="en", task="transcribe", max_new_tokens=200)
        texts += proc.tokenizer.batch_decode(ids, skip_special_tokens=True)
    return [t.strip() for t in texts]


def evaluate(rows: list[Row], adapter_dir: Path | None, log=print) -> dict:
    from peft import PeftModel
    test = [r for r in rows if r.split == "test" and len(load_clip(r)) / RATE <= MAX_SECONDS]
    conds = eval_conditions(test)
    proc, model = load_base()
    model.to(device()).eval()
    models = {"base": model}
    if adapter_dir is not None:
        models["finetuned"] = PeftModel.from_pretrained(model, adapter_dir).to(device()).eval()
    results = {"n": {}, "wer": {}, "examples": []}
    for name, m in models.items():
        hyps = {}
        for cond, audio in conds.items():
            ids = list(audio)
            if name == "base" and adapter_dir is not None:
                with models["finetuned"].disable_adapter():
                    out = transcribe(models["finetuned"], proc, [audio[i] for i in ids])
            else:
                out = transcribe(m, proc, [audio[i] for i in ids])
            hyps[cond] = dict(zip(ids, out))
        for cond in conds:
            for src in sorted({r.source for r in test}):
                sel = [r for r in test if r.source == src]
                key = f"{src}/{cond}"
                results["n"][key] = len(sel)
                results["wer"].setdefault(key, {})[name] = wer([r.text for r in sel], [hyps[cond][r.id] for r in sel])
            log(f"{name} {cond}: " + ", ".join(f"{k.split('/')[0]} {v[name] * 100:.1f}%"
                                               for k, v in results["wer"].items() if k.endswith(cond) and name in v))
        for r in test[:: max(1, len(test) // 12)]:
            results["examples"].append({"model": name, "id": r.id, "ref": r.text,
                                        "airpods": hyps["airpods"][r.id], "clean": hyps["clean"][r.id]})
    return results
