"""Turn an encoder-only LoRA adapter into a WhisperKit model folder wspr can load.

Runs in this isolated env (whisperkittools pins torch 2.5 / transformers 4.53):

  cd ml/whisperkit_export
  uv run python export_encoder.py --adapter ../checkpoints/whisperft/run1/adapter --name run1

Steps:
 1. Load openai/whisper-large-v3-turbo at the pinned revision, apply the adapter, merge.
 2. Convert only the audio encoder with whisperkittools' own conversion + parity test
    (PyTorch vs Core ML PSNR > 35), giving AudioEncoder.mlmodelc.
 3. Copy the stock wspr turbo model folder (its TextDecoder, MelSpectrogram, prefill and
    tokenizer are unchanged because the decoder was not trained) and swap in the new
    encoder. Output: <models-dir>/local-whisper-ft-<name>/ with a wspr-local.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

BASE_MODEL = "openai/whisper-large-v3-turbo"
BASE_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
STOCK_ID = "openai_whisper-large-v3-v20240930_turbo_632MB"
MODELS_DIR = Path.home() / "Library/Application Support/wspr/models"


def merge(adapter: Path, out: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, revision=BASE_REVISION, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.save_pretrained(out)
    WhisperProcessor.from_pretrained(BASE_MODEL, revision=BASE_REVISION).save_pretrained(out)


def convert_encoder(merged: Path, cache: Path) -> Path:
    os.environ["TEST_WHISPER_VERSION"] = str(merged)
    os.environ["TEST_CACHE_DIR"] = str(cache)
    from tests import test_audio_encoder as t  # whisperkittools' test module (installed with the package)
    t.TEST_WHISPER_VERSION, t.TEST_CACHE_DIR = str(merged), str(cache)
    t.argmaxtools_test_utils.TEST_COMPILE_COREML = False  # keep the .mlpackage; we compress + compile it
    suite = unittest.TestSuite()
    suite.addTest(t.TestWhisperAudioEncoder("test_torch2torch_correctness"))
    suite.addTest(t.TestWhisperAudioEncoder("test_torch2coreml_correctness_and_speedup"))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise SystemExit("encoder conversion/parity failed")
    found = list(cache.rglob("AudioEncoder.mlpackage"))
    if not found:
        raise SystemExit(f"no AudioEncoder.mlpackage under {cache}")
    return found[0]


def psnr(ref, x) -> float:
    import numpy as np
    ref, x = np.asarray(ref, np.float64), np.asarray(x, np.float64)
    return float(10 * np.log10(np.max(np.abs(ref)) ** 2 / (np.mean((ref - x) ** 2) + 1e-20)))


def compress(pkg: Path, nbits: int | None, out_dir: Path) -> tuple[Path, float | None]:
    """Optionally palettize (k-means, per-tensor LUTs), check PSNR vs the fp16
    model on a random input, and compile to .mlmodelc."""
    import subprocess
    import coremltools as ct
    import numpy as np
    out_dir.mkdir(parents=True, exist_ok=True)
    score = None
    if nbits is not None:
        fp16 = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_ONLY)
        cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpPalettizerConfig(
            mode="kmeans", nbits=nbits, granularity="per_tensor"))  # per-tensor LUTs: loadable on macOS 14
        small = ct.optimize.coreml.palettize_weights(fp16, config=cfg)
        pkg = out_dir / f"AudioEncoder_{nbits}bit.mlpackage"
        small.save(str(pkg))
        small = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_ONLY)
        x = {"melspectrogram_features": np.random.default_rng(0).standard_normal((1, 128, 1, 3000)).astype(np.float16)}
        score = psnr(fp16.predict(x)["encoder_output_embeds"], small.predict(x)["encoder_output_embeds"])
        print(f"{nbits}-bit palettized encoder: PSNR vs fp16 {score:.1f} dB", flush=True)
    comp = out_dir / f"c{nbits or 16}"
    comp.mkdir(exist_ok=True)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(comp)], check=True, capture_output=True)
    return next(comp.glob("*.mlmodelc")), score


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--nbits", nargs="+", default=["16"], help="16 (fp16) and/or palettization bits, e.g. 16 6 4")
    args = ap.parse_args(argv)
    stock = args.models_dir / STOCK_ID
    if not (stock / "TextDecoder.mlmodelc").exists():
        raise SystemExit(f"stock model not installed at {stock}; install it from wspr first")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        print("merging adapter…", flush=True)
        merge(args.adapter, td / "merged")
        print("converting encoder…", flush=True)
        pkg = convert_encoder(td / "merged", td / "coreml")
        for nb in args.nbits:
            bits = None if nb == "16" else int(nb)
            suffix = "" if bits is None else f"-{bits}bit"
            enc, score = compress(pkg, bits, td / f"out{nb}")
            dest = args.models_dir / f"local-whisper-ft-{args.name}{suffix}"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(stock, dest, ignore=shutil.ignore_patterns("AudioEncoder.mlmodelc", ".wspr-verified"))
            shutil.copytree(enc, dest / "AudioEncoder.mlmodelc")
            label = "" if bits is None else f", {bits}-bit"
            (dest / "wspr-local.json").write_text(json.dumps({
                "name": f"Whisper turbo, whisper-tuned ({args.name}{label})",
                "base": STOCK_ID, "base_hf": f"{BASE_MODEL}@{BASE_REVISION}", "encoder_nbits": bits or 16,
                "encoder_psnr_vs_fp16_db": score,
                "adapter": str(args.adapter.resolve()), "created": dt.datetime.now().isoformat(timespec="seconds"),
                "note": "Local fine-tune; encoder-only LoRA. Not for redistribution if trained on CC BY-NC data.",
            }, indent=1))
            print(dest, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
