"""Arrange the public ESC-50 dataset into the fold layout this package expects.

The official ESC-50 release (https://github.com/karoldvl/ESC-50) ships a flat
``audio/`` folder with files named ``<fold>-<clip>-<take>-<target>.wav`` (e.g.
``1-100032-A-0.wav``).  This pipeline instead reads
``data/audio/ESC50/train/<fold>/`` with one sub-folder per fold (1..5).

This script copies (or moves) each WAV into the matching fold sub-folder, using
the leading number of the filename as the fold id.

Example:

    # after downloading & unzipping ESC-50-master.zip
    python code/prepare_esc50_data.py \
        --src ESC-50-master/audio \
        --dst data/audio/ESC50/train
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else BASE_DIR / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Arrange ESC-50 WAVs into train/<fold>/ folders.")
    parser.add_argument("--src", required=True,
                        help="Folder with the flat ESC-50 *.wav files (e.g. ESC-50-master/audio).")
    parser.add_argument("--dst", default="data/audio/ESC50/train",
                        help="Destination train/ folder (default: data/audio/ESC50/train).")
    parser.add_argument("--move", action="store_true",
                        help="Move files instead of copying (saves disk, but consumes --src).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src = _resolve(args.src)
    dst = _resolve(args.dst)

    if not src.is_dir():
        raise FileNotFoundError(f"Source audio folder not found: {src}")

    wavs = sorted(src.glob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"No .wav files in {src}")

    counts: dict[str, int] = {}
    for wav in wavs:
        fold = wav.name.split("-")[0]
        if not fold.isdigit():
            print(f"  skip (cannot parse fold): {wav.name}")
            continue
        fold_dir = dst / fold
        fold_dir.mkdir(parents=True, exist_ok=True)
        target = fold_dir / wav.name
        if args.move:
            shutil.move(str(wav), str(target))
        else:
            shutil.copy2(wav, target)
        counts[fold] = counts.get(fold, 0) + 1

    total = sum(counts.values())
    print(f"Placed {total} WAV(s) into {dst}")
    for fold in sorted(counts):
        print(f"  fold {fold}: {counts[fold]} files")


if __name__ == "__main__":
    main()
