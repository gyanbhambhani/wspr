"""Fetch the whispered-speech training/eval corpora into data/corpora (local only).

Usage: uv run python scripts/fetch_whisper_data.py [--root ../data/corpora] [--sources ears hebrish tts]
       [--ears-speakers 1-107]

EARS: only the *_whisper.wav members are pulled out of each speaker zip (HTTP range
requests), about 32 MB per speaker instead of ~590 MB.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wspr.whisperft.sources import fetch_ears, fetch_hebrish, fetch_tts, write_manifest

REPO = Path(__file__).resolve().parents[2]


def parse_range(s: str) -> range:
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "data/corpora")
    ap.add_argument("--sources", nargs="+", default=["ears", "hebrish", "tts"])
    ap.add_argument("--ears-speakers", type=parse_range, default=range(1, 108))
    args = ap.parse_args(argv)
    rows = []
    if "tts" in args.sources:
        rows += fetch_tts(args.root)
    if "hebrish" in args.sources:
        rows += fetch_hebrish(args.root)
    if "ears" in args.sources:
        rows += fetch_ears(args.root, args.ears_speakers)
    p = write_manifest(args.root, rows)
    print(p)
    for k, v in sorted(Counter((r.source, r.split) for r in rows).items()):
        print(f"  {k[0]:8s} {k[1]:5s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
