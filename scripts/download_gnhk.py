#!/usr/bin/env python3
"""Download GNHK from Hugging Face and prepare word images with a manifest for the CRNN.

GNHK (GoodNotes Handwriting Kollection) is phone photos of handwritten English notes. Every word
has its text and a four-point outline, so this script cuts each handwritten word out of its page
and writes ``manifest.tsv`` with ``image`` and ``text`` columns.

The outlines are drawn on the upright page, and about one photo in five is stored sideways with a
rotation tag, so every page is turned upright before it is cut.

The data is used for training only and is not committed: the output folder ignores itself.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from PIL import ImageOps

REPO = "radhakrishnadeshpande/gnhk-pagelevel"  # the official download no longer works
ALLOWED = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ".,!?;:'\"()-_[]{}+/=<>%#$&* "
)
HANDWRITTEN = "H"  # annotations of printed text carry "P"
Box = tuple[int, int, int, int]  # left, top, right, bottom


def is_marker(text: str) -> bool:
    """GNHK writes %math%, %SC% and %NA% where a word is math, a scribble or unreadable."""
    return len(text) > 2 and text.startswith("%") and text.endswith("%")


def word_box(polygon: dict, width: int, height: int, margin: int = 2) -> Box:
    """The upright box around a word's four outline points, grown by a margin and kept on the page."""
    xs = [polygon[f"x{corner}"] for corner in range(4)]
    ys = [polygon[f"y{corner}"] for corner in range(4)]
    return (
        max(min(xs) - margin, 0),
        max(min(ys) - margin, 0),
        min(max(xs) + margin, width),
        min(max(ys) + margin, height),
    )


def outlines_fit(annotations: list[dict], width: int, height: int, slack: float = 0.02) -> bool:
    """False when an outline lies off the page, which means the page is not the way up they expect."""
    return all(
        annotation["polygon"][f"x{corner}"] <= width * (1 + slack)
        and annotation["polygon"][f"y{corner}"] <= height * (1 + slack)
        for annotation in annotations
        for corner in range(4)
    )


def handwritten_words(
    annotations: list[dict], width: int, height: int, min_size: int = 12
) -> Iterator[tuple[str, Box]]:
    """Yield (text, box) for every usable handwritten word on one page."""
    for annotation in annotations:
        text = str(annotation.get("text", "")).strip()
        if annotation.get("type") != HANDWRITTEN or not text or is_marker(text):
            continue
        if any(character not in ALLOWED for character in text):
            continue
        box = word_box(annotation["polygon"], width, height)
        if box[2] - box[0] >= min_size and box[3] - box[1] >= min_size:
            yield text, box


def prepare(
    pages: Iterable[dict], output: Path, max_samples: int = 20000, min_size: int = 12
) -> tuple[int, int]:
    """Cut the words out of the pages and write the manifest; a page is a row of the dataset.

    Returns the number of words saved and the number of pages skipped because their outlines do
    not fit them. Cutting such a page would pair blank paper with real labels.
    """
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    manifest = output / "manifest.tsv"

    saved = skipped_pages = 0
    with manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["image", "text"])
        for page in pages:
            image = ImageOps.exif_transpose(page["image"])  # no change when the page is already upright
            annotations = json.loads(page["annotations"])
            if not outlines_fit(annotations, image.width, image.height):
                skipped_pages += 1
                continue
            for text, box in handwritten_words(annotations, image.width, image.height, min_size):
                path = image_dir / f"gnhk_{saved:07d}.png"
                image.crop(box).convert("RGB").save(path, format="PNG")
                writer.writerow([path.relative_to(output).as_posix(), text])
                saved += 1
                if max_samples and saved >= max_samples:
                    return saved, skipped_pages
    return saved, skipped_pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=Path("data/gnhk"))
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--max-samples", type=int, default=20000,
                        help="Maximum usable samples; 0 means all usable samples (default: 20000).")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("This script needs the datasets package: pip install datasets")

    pages = load_dataset(REPO, split=args.split).shuffle(seed=42)
    saved, skipped_pages = prepare(pages, args.output, args.max_samples)
    print(f"Saved {saved:,} handwritten word images to {args.output / 'manifest.tsv'}")
    if skipped_pages:
        print(f"Skipped {skipped_pages} pages whose word outlines do not fit the page.")
    print("GNHK is licensed CC BY 4.0; cite Lee, Chung and Lee, ICDAR 2021.")


if __name__ == "__main__":
    main()
