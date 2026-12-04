# SPDX-License-Identifier: CC-BY-NC-4.0
"""Cut the ColonoWorld training and benchmark windows from a local REAL-Colon copy.

The window index (``train_windows.csv``, ``val_windows.csv``, ``test_windows.csv``) is published
with the model on Hugging Face. Each row names a REAL-Colon video, the first and last frame of the
window (frame numbers as in the REAL-Colon file names ``<video>_frames/<video>_<frame>.jpg``, both
inclusive, every frame in between; an index with a ``frames`` column lists the frames
explicitly) and the affine that maps the native frame onto the 1104x832
clip canvas.

REAL-Colon: https://figshare.com/articles/media/REAL-colon_dataset/22202866

Example:
    python scripts/cut_realcolon_windows.py --index train_windows.csv \\
        --realcolon /path/to/REAL-Colon --out ${COLONOWORLD_DATA}/windows/train
    python scripts/cut_realcolon_windows.py --index test_windows.csv \\
        --realcolon /path/to/REAL-Colon --out ${COLONOWORLD_DATA}/windows/test --format png

Clips are written as 1104x832 mp4 at 24 fps, the frame rate used for training and evaluation
(``--fps native`` keeps the recording frame rate of each video, ``--fps <value>`` sets another
rate), or with ``--format png`` as numbered frames ``<window_id>/0000.png``, ``0001.png``, ...
"""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np

CANVAS = (1104, 832)


def read_index(path: str | Path) -> list[dict]:
    """Rows of a window index CSV with typed fields."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for key in ("first_frame", "last_frame", "num_frames"):
                row[key] = int(row[key])
            for key in ("native_fps", "duration_s"):
                if key in row:
                    row[key] = float(row[key])
            frames = row.get("frames")
            row["frames"] = [int(f) for f in frames.split()] if frames else None
            row["affine"] = np.array(
                [[float(row[f"affine_{i}{j}"]) for j in range(3)] for i in range(2)]
            )
            rows.append(row)
    return rows


def frame_path(root: Path, video: str, frame: int) -> Path:
    """Path of one REAL-Colon frame."""
    return root / f"{video}_frames" / f"{video}_{frame}.jpg"


def window_frames(root: Path, row: dict) -> Iterator[np.ndarray]:
    """RGB frames of one window on the 1104x832 canvas."""
    import cv2

    frames = row["frames"] or range(row["first_frame"], row["last_frame"] + 1)
    for frame in frames:
        path = frame_path(root, row["video_id"], frame)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        yield cv2.warpAffine(rgb, row["affine"], CANVAS, flags=cv2.INTER_LINEAR)


def _open_video(path: Path, fps: float):
    """H.264 mp4 writer (mp4v when H.264 is unavailable), as in ``colonoworld.utils.io``."""
    import cv2

    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, CANVAS)
        if writer.isOpened():
            return writer
    raise OSError(f"cannot open a video writer for {path}")


def cut_window(root: Path, row: dict, out: Path, fmt: str, fps: float | None) -> Path:
    """Write one window as an mp4 or as PNG frames ``0000.png``...; returns the output path.

    ``fps`` is the mp4 frame rate; ``None`` uses the recording frame rate of the video.
    """
    import cv2

    count = len(row["frames"]) if row["frames"] else row["last_frame"] - row["first_frame"] + 1
    if count != row["num_frames"]:
        raise ValueError(f"{row['window_id']}: frame list does not match num_frames")
    if fmt == "png":
        target = out / row["window_id"]
        target.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(window_frames(root, row)):
            path = target / f"{i:04d}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
                raise OSError(f"cannot write {path}")
        return target
    target = out / f"{row['window_id']}.mp4"
    writer = _open_video(target, row["native_fps"] if fps is None else fps)
    try:
        for frame in window_frames(root, row):
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return target


def parse_fps(value: str) -> float | None:
    """``native`` or a positive frame rate."""
    if value == "native":
        return None
    fps = float(value)
    if not math.isfinite(fps) or fps <= 0:
        raise argparse.ArgumentTypeError(f"invalid frame rate: {value}")
    return fps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", required=True, help="train/val/test_windows.csv")
    parser.add_argument("--realcolon", required=True, help="REAL-Colon root with <video>_frames/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--format", choices=("mp4", "png"), default="mp4")
    parser.add_argument(
        "--fps", type=parse_fps, default="24", help="mp4 frame rate, or 'native' (default 24)"
    )
    parser.add_argument("--group", nargs="*", help="only these groups (e.g. base polyp nbi)")
    parser.add_argument("--ids", nargs="*", help="only these window ids")
    args = parser.parse_args()

    root, out = Path(args.realcolon), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_index(args.index)
    if args.group:
        rows = [r for r in rows if r["group"] in set(args.group)]
    if args.ids:
        rows = [r for r in rows if r["window_id"] in set(args.ids)]
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] {cut_window(root, row, out, args.format, args.fps)}", flush=True)


if __name__ == "__main__":
    main()
