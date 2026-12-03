#!/usr/bin/env python3
"""Acquire the reviewed generation candidate using the shared pinned downloader."""

import argparse
import json
import sys
from pathlib import Path

from acquire_part_06_7_models import GIB, acquire

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_chatbot.grounded.inventory import MODEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(".rag-models"))
    parser.add_argument("--seconds", type=int, choices=range(1, 911), default=480, metavar="1..910")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    return int(not acquire(
        args.root, ("qwen3-instruct",), models={"qwen3-instruct": MODEL}, prefix="part-07",
        model_limit=2 * GIB, transfer_limit=3 * GIB, headroom=2 * GIB,
        seconds=args.seconds, workers=args.workers, emit=lambda row: print(json.dumps(row), flush=True),
    ))


if __name__ == "__main__":
    raise SystemExit(main())
