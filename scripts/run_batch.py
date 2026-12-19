from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts.config import INPUTS_DIR
from scripts.run_job import run_pipeline


def run_all_inputs(
    inputs_dir: Path = INPUTS_DIR,
    patterns: int = 3,
    max_retries: int = 3,
    default_speaker: str = "none",
    speed: float = 1.0,
    force: bool = False,
) -> None:
    txt_files = sorted(p for p in inputs_dir.glob("*.txt") if p.is_file())
    if not txt_files:
        print(f"No .txt files found in {inputs_dir}")
        return

    print(f"Found {len(txt_files)} script(s) in {inputs_dir}: {[p.name for p in txt_files]}")
    for idx, fpath in enumerate(txt_files, start=1):
        print(f"\n==================== [{idx}/{len(txt_files)}] {fpath.name} ====================")
        run_pipeline(
            input_file=fpath,
            job_name=fpath.stem,
            patterns=patterns,
            max_retries=max_retries,
            default_speaker=default_speaker,
            speed=speed,
            force=force,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process all .txt scripts in inputs/ sequentially.")
    parser.add_argument("--inputs-dir", type=Path, default=INPUTS_DIR)
    parser.add_argument("--patterns", type=int, default=3)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--default-speaker", default="none")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    try:
        run_all_inputs(
            inputs_dir=args.inputs_dir,
            patterns=args.patterns,
            max_retries=args.retries,
            default_speaker=args.default_speaker,
            speed=args.speed,
            force=args.force,
        )
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)