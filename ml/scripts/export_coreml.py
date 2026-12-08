"""Export a trained motion checkpoint to Core ML (encoder + head) and check parity.

Usage: uv run python scripts/export_coreml.py checkpoints/motion-v1 [--out ../mac/Models]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wspr.export import export, parity

REPO = Path(__file__).resolve().parents[2]
TOL = 1e-3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "mac" / "Models")
    ap.add_argument("--alpha", type=float, default=0.5, help="default prototype blend weight (from enroll.py)")
    ap.add_argument("--tau", type=float, default=0.1)
    args = ap.parse_args(argv)
    meta = export(args.checkpoint, args.out, args.alpha, args.tau)
    p = parity(args.checkpoint, args.out)
    print(json.dumps({"exported": str(args.out), "classes": len(meta["classes"]), **p}, indent=2))
    if max(p["max_abs_diff_embedding"], p["max_abs_diff_logits"]) > TOL:
        print(f"PARITY FAILED (tolerance {TOL})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
