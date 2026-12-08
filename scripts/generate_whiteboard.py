#!/usr/bin/env python3
"""Generate synthetic single-word whiteboard crops using handwriting-style fonts.

Synthetic data is useful for augmentation/pretraining, not a substitute for real
whiteboard photographs. Supply a UTF-8 text file with one word per line.
"""
from __future__ import annotations

import argparse
import csv
import random
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
import numpy as np

FONT_URLS = {
    "Caveat": "https://raw.githubusercontent.com/google/fonts/main/ofl/caveat/Caveat%5Bwght%5D.ttf",
    "Kalam": "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Regular.ttf",
    "PatrickHand": "https://raw.githubusercontent.com/google/fonts/main/ofl/patrickhand/PatrickHand-Regular.ttf",
    "ArchitectsDaughter": "https://raw.githubusercontent.com/google/fonts/main/ofl/architectsdaughter/ArchitectsDaughter-Regular.ttf",
    "ShadowsIntoLight": "https://raw.githubusercontent.com/google/fonts/main/ofl/shadowsintolight/ShadowsIntoLight-Regular.ttf",
}

DEFAULT_WORDS = """classroom
whiteboard
algorithm
computer
science
function
variable
matrix
equation
example
therefore
calculate
derivative
integral
probability
network
training
validation
recognition
classification
""".split()

def download_fonts(font_dir: Path) -> list[Path]:
    font_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url in FONT_URLS.items():
        path = font_dir / f"{name}.ttf"
        if not path.exists():
            try:
                urllib.request.urlretrieve(url, path)
            except Exception as exc:
                print(f"Could not download {name}: {exc}")
                continue
        try:
            ImageFont.truetype(str(path), 24)
            paths.append(path)
        except OSError:
            path.unlink(missing_ok=True)
    return paths

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--words", type=Path, help="One UTF-8 word or short token per line.")
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_whiteboard"))
    parser.add_argument("--count", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    words = [line.strip() for line in args.words.read_text(encoding="utf-8").splitlines()
             if line.strip()] if args.words else DEFAULT_WORDS
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:'\"()-_[]{}+/=<>%#$&* ")
    words = [word for word in words if all(ch in allowed for ch in word)]
    if not words:
        raise ValueError("No words compatible with the CRNN vocabulary were supplied.")

    font_paths = download_fonts(args.output / "fonts")
    if not font_paths:
        raise RuntimeError("No handwriting fonts available. Check your internet connection.")

    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.tsv"
    inks = [(20, 20, 24), (25, 45, 90), (35, 55, 110), (45, 35, 75)]

    with manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["image", "text"])
        for index in range(args.count):
            text = random.choice(words)
            font_path = random.choice(font_paths)
            font_size = random.randint(30, 48)
            font = ImageFont.truetype(str(font_path), font_size)
            bbox = font.getbbox(text, stroke_width=0)
            text_w = max(12, bbox[2] - bbox[0])
            text_h = max(12, bbox[3] - bbox[1])
            pad_x, pad_y = random.randint(12, 24), random.randint(12, 20)
            width, height = text_w + 2 * pad_x, text_h + 2 * pad_y

            # Slightly warm whiteboard background and low-frequency illumination.
            base = random.randint(242, 255)
            canvas = Image.new("RGB", (width, height), (base, base, base))
            draw = ImageDraw.Draw(canvas)
            ink = random.choice(inks)
            x = pad_x - bbox[0] + random.randint(-2, 2)
            y = pad_y - bbox[1] + random.randint(-2, 2)
            draw.text((x, y), text, font=font, fill=ink)

            if random.random() < 0.25:
                canvas = canvas.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.8)))
            if random.random() < 0.35:
                arr = np.asarray(canvas).astype(np.int16)
                noise = np.random.normal(0, random.uniform(1.0, 5.0), arr.shape[:2])[:, :, None]
                canvas = Image.fromarray(np.uint8(np.clip(arr + noise, 0, 255)))

            if random.random() < 0.25:
                canvas = canvas.rotate(random.uniform(-2.0, 2.0), resample=Image.Resampling.BICUBIC,
                                       expand=True, fillcolor=(base, base, base))

            path = image_dir / f"wb_{index:07d}.png"
            canvas.save(path)
            writer.writerow([path.resolve(), text])

    print(f"Generated {args.count:,} synthetic word images: {manifest}")
    print("These are handwriting-font simulations, not genuine human handwriting.")

if __name__ == "__main__":
    main()
