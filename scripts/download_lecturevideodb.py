#!/usr/bin/env python3
"""Download LectureVideoDB (IIIT-CVid) and prepare word images with a manifest for the CRNN.

LectureVideoDB holds word crops cut from lecture video frames: blackboards, whiteboards, paper
and slides. The archive already pairs every crop with its transcription, so this script only
copies the crops it keeps and writes ``manifest.tsv`` with ``image`` and ``text`` columns.

The data is used for training only and is not committed: the output folder ignores itself.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import zipfile
from pathlib import Path

REPO = "staghado/IIIT-CVid"  # a copy of the official archive; the official site is unreachable
ARCHIVE = "IIIT-CVid.zip"  # about 2.4 GB
ROOT = "IIIT-CVid/"
SPLITS = ("train", "val", "test")
ALLOWED = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ".,!?;:'\"()-_[]{}+/=<>%#$&* "
)


def parse_label_line(line: str) -> tuple[str, str] | None:
    """Split one line of train.txt into (archive member, text); None when the line is unusable.

    A line is the crop's path, one space, then the transcription, which may itself contain
    spaces. Paths in train.txt and test.txt have a doubled slash that the archive does not.
    """
    path, separator, text = line.rstrip("\r\n").partition(" ")
    text = text.strip()
    if not separator or not text or any(character not in ALLOWED for character in text):
        return None
    return ROOT + re.sub(r"/+", "/", path), text


def prepare(archive: Path, output: Path, split: str = "train", max_samples: int = 20000, seed: int = 42) -> int:
    """Copy up to max_samples word crops of one split out of the archive and write the manifest."""
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    manifest = output / "manifest.tsv"

    saved = 0
    with zipfile.ZipFile(archive) as source, manifest.open("w", encoding="utf-8", newline="") as file:
        members = set(source.namelist())
        lines = source.read(f"{ROOT}{split}.txt").decode("utf-8").splitlines()
        random.Random(seed).shuffle(lines)  # spread the sample over every course and video
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["image", "text"])
        for line in lines:
            parsed = parse_label_line(line)
            if parsed is None or parsed[0] not in members:
                continue
            member, text = parsed
            path = image_dir / f"lecturevideodb_{split}_{saved:07d}.png"
            path.write_bytes(source.read(member))
            writer.writerow([path.relative_to(output).as_posix(), text])
            saved += 1
            if max_samples and saved >= max_samples:
                break
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=Path("data/lecturevideodb"))
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--max-samples", type=int, default=20000,
                        help="Maximum usable samples; 0 means all usable samples (default: 20000).")
    parser.add_argument("--archive", type=Path, default=None,
                        help=f"Use an {ARCHIVE} that is already on disk instead of downloading it.")
    args = parser.parse_args()

    archive = args.archive
    if archive is None:
        try:
            from huggingface_hub import hf_hub_download  # installed together with the datasets package
        except ImportError:
            raise SystemExit("Downloading needs the datasets package (pip install datasets), "
                             f"or pass --archive with an {ARCHIVE} that is already on disk.")

        print(f"Downloading {ARCHIVE} (about 2.4 GB) from {REPO}...")
        archive = Path(hf_hub_download(repo_id=REPO, filename=ARCHIVE, repo_type="dataset"))

    saved = prepare(archive, args.output, args.split, args.max_samples)
    print(f"Saved {saved:,} word images to {args.output / 'manifest.tsv'}")
    print("Most labels are lower case even where the writing has capitals, and about a third of the")
    print("words are printed slide text. LectureVideoDB states no license; cite Dutta et al., ICFHR 2018,")
    print("use it for training only and do not redistribute the images.")


if __name__ == "__main__":
    main()
