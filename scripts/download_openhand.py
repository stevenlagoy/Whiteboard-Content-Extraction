#!/usr/bin/env python3
"""Download and prepare the English subset of OpenHand-Synth from Hugging Face."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from datasets import load_dataset

ALLOWED = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ".,!?;:'\"()-_[]{}+/=<>%#$&* "
)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/openhand_synth"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=20000,
                        help="Maximum usable samples; 0 means all usable samples (default: 20000).")
    args = parser.parse_args()

    dataset = load_dataset("to-be/OpenHand-Synth", split=args.split).shuffle(seed=42)
    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.output / "images"
    image_dir.mkdir(exist_ok=True)
    manifest = args.output / "manifest.tsv"

    saved = 0
    with manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["image", "text"])
        for index, sample in enumerate(dataset):
            text = str(sample.get("text", "")).replace("\r", " ").strip()
            # This CRNN is a single-line recognizer with an ASCII vocabulary.
            if not text or "\n" in text or any(ch not in ALLOWED for ch in text):
                continue
            if sample.get("language") not in ("eng", "en", "English"):
                continue
            image = sample["image"]
            if image is None:
                continue
            path = image_dir / f"openhand_{index:07d}.png"
            image.convert("RGB").save(path, format="PNG")
            writer.writerow([path.resolve(), text])
            saved += 1
            if args.max_samples and saved >= args.max_samples:
                break

    print(f"Saved {saved:,} English single-line samples to {manifest}")
    print("OpenHand-Synth is listed as CC BY 4.0; retain attribution to its dataset card.")

if __name__ == "__main__":
    main()
