#!/usr/bin/env python3
"""Prepare the IAM offline handwriting word dataset.

IAM requires registration and acceptance of its non-commercial research terms.
Download words.tgz and words.txt yourself, then run this script.
"""
from __future__ import annotations

import argparse
import csv
import tarfile
from pathlib import Path

def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        root = destination.resolve()
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Unsafe archive path: {member.name}")
        tar.extractall(destination)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--words-archive", type=Path, required=True,
                        help="IAM words.tgz downloaded after registration")
    parser.add_argument("--words-txt", type=Path, required=True,
                        help="IAM ascii/words.txt downloaded after registration")
    parser.add_argument("--output", type=Path, default=Path("data/iam"))
    args = parser.parse_args()

    image_root = args.output / "words"
    safe_extract(args.words_archive, image_root)
    manifest = args.output / "manifest.tsv"
    manifest.parent.mkdir(parents=True, exist_ok=True)

    accepted = skipped = 0
    with args.words_txt.open("r", encoding="utf-8", errors="replace") as source, \
         manifest.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, delimiter="\t")
        writer.writerow(["image", "text"])
        for line in source:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split(maxsplit=9)
            # IAM releases appear with either 9 fields (without the component
            # count) or 10 fields (with it).
            if len(fields) == 10:
                word_id, status, _gray, _components, _x, _y, _w, _h, _tag, text = fields
            elif len(fields) == 9:
                word_id, status, _gray, _x, _y, _w, _h, _tag, text = fields
            else:
                skipped += 1
                continue
            if status != "ok" or not text:
                skipped += 1
                continue

            matches = list(image_root.rglob(f"{word_id}.png"))
            if not matches:
                skipped += 1
                continue
            writer.writerow([matches[0].resolve(), text])
            accepted += 1

    print(f"IAM manifest: {manifest}")
    print(f"Accepted {accepted:,} word images; skipped {skipped:,} entries.")
    print("IAM is for non-commercial research; follow its registration and citation terms.")

if __name__ == "__main__":
    main()
