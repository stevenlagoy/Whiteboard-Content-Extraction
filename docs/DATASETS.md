# Datasets for text recognition

Issue #3. These are labeled datasets for training the text recognition stage, mainly the CRNN
(issue #40), which learns from images of single words paired with their text.

Three rules apply to every dataset here:

1. Training only. Evaluation and test footage stay on PFW lecture recordings.
2. Nothing is committed. Each script writes into `data/<name>/`, and that folder ignores itself.
3. Keep the license. Several sets are for research or non-commercial use only.

Everything below was checked on 2026-12-03.

## Overview

| Dataset | Samples | What it is | License | Status |
|---|---|---|---|---|
| LectureVideoDB | 137,745 words | Word crops from lecture videos: boards, paper, slides | none stated | script here |
| GNHK | 37,317 usable words | Phone photos of handwritten notes | CC BY 4.0 | script here |
| IAM words | about 115,000 words | Scanned handwriting on forms | research, non-commercial | script on the CRNN branch |
| OpenHand-Synth | not checked | Synthetic handwriting | listed as CC BY 4.0 | script on the CRNN branch |
| ICDAR 2013 | 1,095 words used | Printed text in street scenes | not checked | script on the CRNN branch |
| SSL-HWD-Words | 2.08 million words | Handwritten words | Apache 2.0 | candidate |
| IMGUR5K | about 230,000 words | Handwriting photos from Imgur | CC BY-NC 4.0 | candidate |
| MathWriting | 230,000 expressions | Handwritten math with LaTeX | CC BY-NC-SA 4.0 | candidate, math only |
| CROHME 2023 | about 20,000 expressions | Handwritten math with LaTeX | CC BY-NC-SA 3.0 | candidate, math only |
| Aida Calculus | 100,000 images | Synthetic handwritten calculus with LaTeX | CDLA Sharing | candidate, math only |
| whiteboard-notes-v1 | 9,455 images | Marker on a real whiteboard | none stated | too small alone |

## Using the scripts

Both scripts need the `datasets` package (`pip install datasets`), the same one the CRNN branch
adds to the project.

```bash
python scripts/download_lecturevideodb.py
python scripts/download_gnhk.py
```

Each one writes `data/<name>/images/*.png` and `data/<name>/manifest.tsv`. The manifest is
tab-separated with an `image` column (a path relative to the manifest) and a `text` column, which
is the format the CRNN's `--manifest` option reads on `feature/40-CRNN-OCR`:

```bash
python -m whiteboard_extraction.recognition.crnn_ocr \
    --manifest data/lecturevideodb/manifest.tsv --manifest data/gnhk/manifest.tsv
```

Options shared by both: `--output`, `--split`, and `--max-samples` (default 20000, 0 means all).
Words with a character outside the recognizer's ASCII vocabulary are left out.

## Selected datasets

### LectureVideoDB

The closest match to our footage: the words come from real lecture videos.

| | |
|---|---|
| Samples | 137,745 word crops: 82,263 train, 15,379 validation, 40,103 test |
| Labels | One transcription per crop. Words only, no equations |
| Organization | One archive. `Crops/<split>/<course>/<video>/<n>.png`, and `train.txt`, `val.txt`, `test.txt` with one `path text` line per crop |
| Access | `IIIT-CVid.zip`, 2.4 GB, from the Hugging Face copy `staghado/IIIT-CVid`. The official IIIT Hyderabad page did not load |
| Preprocessing | `scripts/download_lecturevideodb.py` copies the crops of one split and writes the manifest. `--archive` uses a zip that is already on disk |
| License | None stated. Cite Dutta et al., "Localizing and Recognizing Text in Lecture Videos", ICFHR 2018, and do not redistribute the images |

Things to know before training on it:

1. Most labels are lower case even where the writing has capitals ("Volume" is labeled
   `volume`). Only 2,630 of the 137,745 labels contain a capital letter.
2. A large share is printed slide text, not handwriting. Only the test split says which is which:
   6,479 blackboard, 5,946 whiteboard, 10,581 paper and 17,097 slide words.
3. A few labels are wrong (a crop showing "11" labeled `ll`).

### GNHK

| | |
|---|---|
| Samples | 687 page photos (515 train, 172 test) with 42,561 labeled words. 37,317 are usable handwritten words: 28,499 train, 8,818 test |
| Labels | Text and a four-point outline for every word, and whether it is handwritten or printed |
| Organization | Parquet files with one row per page: the photo and its annotations as JSON |
| Access | Hugging Face `radhakrishnadeshpande/gnhk-pagelevel`. The first run downloads both splits, about 1.1 GB, and the library keeps its own copy, so allow 2 GB of disk. The official download no longer works |
| Preprocessing | `scripts/download_gnhk.py` cuts every handwritten word out of its page and writes the manifest. It skips printed words and the markers `%math%`, `%SC%` and `%NA%` (math, scribbles, unreadable) |
| License | CC BY 4.0. Cite Lee, Chung and Lee, "GNHK: A Dataset for English Handwriting in the Wild", ICDAR 2021 |

About one photo in five is stored sideways with a rotation tag, while the outlines are drawn on
the upright page. The script turns every page upright first and skips a page if its outlines
still do not fit.

### Handled on the CRNN branch

`feature/40-CRNN-OCR` already has scripts for these, in the same manifest format.

| Dataset | Script | Notes |
|---|---|---|
| IAM words | `scripts/prepare_iam.py` | About 115,000 handwritten words. Needs a free registration and a manual download; research and non-commercial use only |
| OpenHand-Synth | `scripts/download_openhand.py` | Synthetic handwriting from Hugging Face `to-be/OpenHand-Synth`, English lines only |
| ICDAR 2013 | `scripts/download_icdar2013.py` | Printed words from street scenes. Not handwriting, and only 1,095 crops |

## Candidates not added yet

| Dataset | Samples and labels | Access | Why not yet |
|---|---|---|---|
| SSL-HWD-Words | 2.08 million handwritten word images with text | Hugging Face `Shree10/SSL-HWD-Words`, one 14.5 GB zip, Apache 2.0 | Large download. Worth sampling 100,000 to 300,000 words if the CRNN needs more data |
| IMGUR5K | About 230,000 handwritten words with text | Hugging Face `jhc90/IMGUR5K_handwriting_cropped_data`, CC BY-NC 4.0 | Non-commercial license |
| MathWriting | 230,000 handwritten expressions plus synthetic ones, LaTeX labels | Direct download from Google, 2.9 GB, CC BY-NC-SA 4.0. Rendered copy at Hugging Face `deepcopy/MathWriting-human` | Pen strokes that must be drawn into images first, and whole expressions only |
| CROHME 2023 | About 20,000 handwritten expressions plus synthetic ones, LaTeX labels | Zenodo record 8428035, CC BY-NC-SA 3.0 | Whole expressions only |
| Aida Calculus | 100,000 synthetic images of handwritten calculus, LaTeX labels | Kaggle and Hugging Face, CDLA Sharing | Synthetic, whole expressions only |
| whiteboard-notes-v1 | 9,455 photos of marker writing on a whiteboard | Hugging Face `TYW02/whiteboard-notes-v1` | Only 630 different strings, and no license or author |

The math sets label whole expressions with LaTeX. A recognizer that reads one word at a time
cannot learn two-dimensional formulas from them, so they only become useful with a model built
for expressions. No lecture or whiteboard dataset with LaTeX labels was found.

## Suggested in the issue

These hold single characters or symbols. The recognizer reads whole words, so they do not fit
without building words out of them. Sizes are the ones their authors report and were not
rechecked.

| Dataset | Samples and labels |
|---|---|
| MNIST | 70,000 images of single digits |
| EMNIST | 814,255 images of single digits and letters, 62 classes |
| HASYv2 | 168,233 images of single math symbols, 369 classes |
| UNIPEN | Pen strokes of single characters and words, not images |
| CROHME | See CROHME 2023 above |

## Ruled out

| Dataset | Reason |
|---|---|
| EchoBoard | Needs a paid IEEE DataPort subscription |
| IAM-OnDB | Registration on a site whose certificate had expired |
| HME100K | Needs an account with the publisher, research use only |
| AccessMath, LectureMath | Mark where the writing is but have no transcriptions |
