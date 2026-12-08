# Whiteboard Content Extraction: An Accessibility Tool for Lecture Video

CS 59300: Application of Deep Learning, Fall 2026

## Team

- Steven LaGoy, lagosm01@pfw.edu
- Dalton Lybarger, lybads01@pfw.edu
- Pranav Rao, raops01@pfw.edu
- Om Singhal, singo01@pfw.edu

## Overview

A deep learning application that extracts handwritten content from recorded lecture video and converts it into an accessible, machine-readable format. The system accepts a full lecture recording, locates the whiteboard or blackboard within the frame, and reconstructs the board's content over time as it is written, including equations and prose. Output is exported as a Word document and a PDF and delivered through a Flask web application usable from a computer or a mobile device.

For the full requirements, stakeholders, and system design, see [`docs/PROJECT-PROPOSAL.md`](docs/PROJECT-PROPOSAL.md).

## Pipeline

1. Accept an uploaded lecture video (up to 150 minutes).
2. Sample frames and segment the whiteboard/blackboard from the rest of the scene.
3. Reduce sampled frames to stable, timestamped keyframes.
4. Recognize equations and prose on each keyframe with a swappable DL backend.
5. Reconstruct recognized blocks into one ordered, timestamped document.
6. Export the document to Word and PDF (LaTeX as a nice-to-have).
7. Serve the whole flow through a Flask web app.

## Project Structure

```
whiteboard-content-extraction/
├── data/
│   ├── raw/                     # Untracked raw video and test footage
│   └── processed/               # Untracked processed data
├── docs/
│   └── project-proposal.md
├── scripts/
│   ├── train.py                 # Train the custom CNN recognition backend
│   ├── evaluate.py              # Run accuracy/precision/recall/F1/WER across DL methods
│   └── benchmark.py             # Measure end-to-end processing time vs. video length
├── src/
│   └── whiteboard_extraction/
│       ├── video/               # Frame sampling, board segmentation, keyframe extraction
│       ├── recognition/         # Swappable DL backends: OCR, custom CNN, multimodal LLM
│       ├── reconstruction/      # Assembling recognized blocks into one ordered document
│       ├── export/              # Word, PDF, and LaTeX export
│       ├── evaluation/          # Recognition metrics
│       ├── web/                 # Flask app, templates, static assets
│       ├── data/                # Dataset paths and loading
│       └── utils/               # Shared helpers
├── tests/
├── pyproject.toml
└── .gitignore
```

## Setup

**Linux / macOS**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

**Windows (cmd)**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -e .
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

### Train the CRNN with native Windows CUDA

After activating the project virtual environment, install the CUDA-enabled PyTorch wheels and verify that the GPU is visible:

```powershell
python -m pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu128 torch torchvision
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

Then run training from the repository root. The CRNN defaults to CUDA and exits with an installation hint if the active PyTorch build cannot access it:

```powershell
python -m whiteboard_extraction.recognition.crnn_ocr
```

The current default corpus is `Challenge2_Test_Task3_Images`, an ICDAR scene-text set (1,095 word crops), not whiteboard handwriting. Its deterministic 70/15/15 split is useful for iteration, but it is not an independent ICDAR benchmark evaluation or a representative measure of whiteboard accuracy. Use source-disjoint, labeled whiteboard examples for model selection and final evaluation. Training CLA/WLA and clean training loss are measured without augmentation so they can be compared with validation metrics; the augmented training loss is also shown separately. Training stops early when validation loss plateaus and reports the held-out split at the end. If you tune based on that score, treat it as validation and reserve a new held-out set.

## Run the web app

The simplest cross-platform option, once the virtual environment is active:

```bash
python src/whiteboard_extraction/web/app.py
```

Or use the Flask CLI:

**Linux / macOS**
```bash
export FLASK_APP=src/whiteboard_extraction/web/app.py
flask run
```

**Windows (cmd)**
```cmd
set FLASK_APP=src\whiteboard_extraction\web\app.py
flask run
```

**Windows (PowerShell)**
```powershell
$env:FLASK_APP = "src\whiteboard_extraction\web\app.py"
flask run
```

Visit `http://127.0.0.1:5000` in a browser to upload a video.

## Run the video extraction pipeline

The Feature 7 keyframe selector and Feature 8 board-processing stages are combined in one pipeline. The pipeline samples frames, detects and crops the board in each sampled frame, then selects keyframes by comparing small grayscale board thumbnails (pixel-change threshold plus SSIM). Full-resolution frames are written to disk and reloaded only when selected, limiting memory use for long videos.

```bash
python -m whiteboard_extraction.video.pipeline data/raw/test_footage/calculus_clip_1.mp4
```

Useful options:

```bash
python -m whiteboard_extraction.video.pipeline --help
python -m whiteboard_extraction.video.pipeline data/raw/test_footage/calculus_clip_1.mp4 --interval 1.5 --threshold 0.02 --quota 20
```

Use `--skip-occlusion` to avoid downloading/running YOLO while testing sampling, board detection, and enhancement. Use `--skip-inpainting` or `--skip-enhancement` to disable those stages. Results are written beneath `data/processed/` and should not be committed.

**Current reconstruction limitation:** when a person covers writing, the default OpenCV inpainting stage can only estimate pixels from nearby content. Reliable recovery from other video frames requires board alignment and validation that the writing has not changed; that is not yet enabled in this merged version.

## Run tests

Same command on every platform, once the virtual environment is active:

```bash
pytest
```

## Run scripts

Also the same across platforms:

```bash
python scripts/train.py
python scripts/evaluate.py --write-sample data/processed/eval_sample --method oracle blank
python scripts/benchmark.py
```

`scripts/evaluate.py` scores every recognition backend on one labeled test set and prints a comparison table; see [`docs/EVALUATION.md`](docs/EVALUATION.md) for the test-set format and options.

## TextBoxes Dependencies

Text detection uses the AccessMath TextBoxes implementation:
https://github.com/bhargavaurala/accessmath-textboxes

Pretrained ICDAR 2013 weights:
TextBoxes_icdar13.caffemodel

VGGNet initialization weights:
VGG_ILSVRC_16_layers_fc_reduced.caffemodel

The runtime detector uses OpenCV's Caffe DNN compatibility and does not require a Caffe build or a Linux-specific environment:

```bash
pip install opencv-contrib-python-headless
python scripts/download_textboxes_assets.py
python scripts/detect_textboxes.py --help
```

Inference assets are stored under `data/models/textboxes/` and are ignored by Git. VGG weights are only needed for retraining; add `--include-vgg` to download them.

Download and verify the pinned ICDAR 2013 mirror with:

```bash
python scripts/download_icdar2013.py
```

### Running TextBoxes through the video pipeline

Native Caffe TextBoxes is not available from a normal Windows `pip` environment.
Use WSL2/Linux with a working Caffe Python build:

```bash
git clone https://github.com/bhargavaurala/accessmath-textboxes.git
bash scripts/textboxes/setup_textboxes.sh
python -m pip install -e .
python -m whiteboard_extraction.video.pipeline data/raw/test_footage/calculus_clip_1.mp4 \
  --detector textboxes
```

The `accessmath-textboxes/` checkout must contain:

```text
accessmath-textboxes/examples/TextBoxes/deploy.prototxt
accessmath-textboxes/examples/TextBoxes/TextBoxes_icdar13.caffemodel
```

OpenCV 5.x cannot load the legacy Caffe model; the project pins OpenCV 4.10-4.11,
but the native Caffe route is required for a reliable Windows/WSL evaluation.

`scripts/evaluate.py` scores every recognition backend on one labeled test set and prints a comparison table; see [`docs/EVALUATION.md`](docs/EVALUATION.md) for the test-set format and options.
