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
    suite = unittest.TestSuite()
    suite.addTest(t.TestWhisperAudioEncoder("test_torch2torch_correctness"))
    suite.addTest(t.TestWhisperAudioEncoder("test_torch2coreml_correctness_and_speedup"))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise SystemExit("encoder conversion/parity failed")
    found = list(cache.rglob("AudioEncoder.mlmodelc"))
    if not found:
        raise SystemExit(f"no AudioEncoder.mlmodelc under {cache}")
    return found[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = ap.parse_args(argv)
    stock = args.models_dir / STOCK_ID
    if not (stock / "TextDecoder.mlmodelc").exists():
        raise SystemExit(f"stock model not installed at {stock}; install it from wspr first")
    dest = args.models_dir / f"local-whisper-ft-{args.name}"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        print("merging adapter…", flush=True)
        merge(args.adapter, td / "merged")
        print("converting encoder…", flush=True)
        enc = convert_encoder(td / "merged", td / "coreml")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(stock, dest, ignore=shutil.ignore_patterns("AudioEncoder.mlmodelc", ".wspr-verified"))
        shutil.copytree(enc, dest / "AudioEncoder.mlmodelc")
    (dest / "wspr-local.json").write_text(json.dumps({
        "name": f"Whisper turbo, whisper-tuned ({args.name})",
        "base": STOCK_ID, "base_hf": f"{BASE_MODEL}@{BASE_REVISION}",
        "adapter": str(args.adapter.resolve()), "created": dt.datetime.now().isoformat(timespec="seconds"),
        "note": "Local fine-tune; encoder-only LoRA. Not for redistribution if trained on CC BY-NC data.",
    }, indent=1))
    print(dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
