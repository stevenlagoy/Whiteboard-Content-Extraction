"""Tests for the dataset preparation scripts, on small stand-ins for the real archives.

Nothing is downloaded: LectureVideoDB is replaced by a tiny zip with the real layout (including
the doubled slash its label files carry) and GNHK by one drawn page with the real annotation form.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_manifest(output: Path) -> list[dict[str, str]]:
    """Read a manifest the way the CRNN trainer does: tab-separated, with image and text columns."""
    with (output / "manifest.tsv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        assert {"image", "text"} <= set(reader.fieldnames)
        return list(reader)


def png(width: int = 40, height: int = 20) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


# ------------------------------------------------------------------------ LectureVideoDB

@pytest.fixture
def lecture_archive(tmp_path) -> Path:
    labels = [
        "Crops/train/1//1/1.png hierarchy",   # the doubled slash of the real train.txt
        "Crops/train/1//1/2.png two words",   # a transcription may contain spaces
        "Crops/train/1//1/3.png gone",        # listed but not in the archive
        "Crops/train/1//1/4.png café",   # outside the recognizer's characters
        "Crops/train/1//1/5.png",             # no transcription
    ]
    path = tmp_path / "IIIT-CVid.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("IIIT-CVid/train.txt", "\n".join(labels) + "\n")
        for number in (1, 2, 4, 5):
            archive.writestr(f"IIIT-CVid/Crops/train/1/1/{number}.png", png())
    return path


def test_lecturevideodb_label_lines():
    script = load_script("download_lecturevideodb")
    assert script.parse_label_line("Crops/train/1//1/1.png hierarchy\n") == ("IIIT-CVid/Crops/train/1/1/1.png", "hierarchy")
    assert script.parse_label_line("Crops/val/11/1/2.png two words") == ("IIIT-CVid/Crops/val/11/1/2.png", "two words")
    assert script.parse_label_line("Crops/val/11/1/3.png") is None
    assert script.parse_label_line("Crops/val/11/1/4.png café") is None


def test_lecturevideodb_prepare_writes_images_and_a_manifest(lecture_archive, tmp_path):
    script = load_script("download_lecturevideodb")
    output = tmp_path / "out"
    assert script.prepare(lecture_archive, output) == 2
    rows = read_manifest(output)
    assert sorted(row["text"] for row in rows) == ["hierarchy", "two words"]
    for row in rows:
        with Image.open(output / row["image"]) as image:  # paths are relative to the manifest
            assert image.size == (40, 20)
    assert (output / ".gitignore").read_text() == "*\n"  # the data never shows up in git


def test_lecturevideodb_max_samples(lecture_archive, tmp_path):
    script = load_script("download_lecturevideodb")
    assert script.prepare(lecture_archive, tmp_path / "one", max_samples=1) == 1
    assert len(read_manifest(tmp_path / "one")) == 1
    assert script.prepare(lecture_archive, tmp_path / "all", max_samples=0) == 2


def test_lecturevideodb_command_line_with_an_archive_on_disk(lecture_archive, tmp_path, monkeypatch, capsys):
    script = load_script("download_lecturevideodb")
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--archive", str(lecture_archive), "--output", str(output)])
    script.main()  # nothing is downloaded when the archive is given
    assert "Saved 2 word images" in capsys.readouterr().out
    assert len(read_manifest(output)) == 2


# ---------------------------------------------------------------------------------- GNHK

def outline(left: int, top: int, right: int, bottom: int) -> dict:
    return {"x0": left, "y0": top, "x1": left, "y1": bottom, "x2": right, "y2": bottom, "x3": right, "y3": top}


def page(image: Image.Image | None = None) -> dict:
    annotations = [
        {"text": "Picture", "polygon": outline(10, 10, 90, 40), "line_idx": 0, "type": "H"},
        {"text": "%math%", "polygon": outline(100, 10, 150, 40), "line_idx": 0, "type": "H"},   # a marker, not a word
        {"text": "Memory", "polygon": outline(10, 50, 90, 80), "line_idx": 1, "type": "P"},     # printed text
        {"text": "naïve", "polygon": outline(100, 50, 150, 80), "line_idx": 1, "type": "H"},  # outside the characters
        {"text": "i", "polygon": outline(160, 50, 164, 54), "line_idx": 1, "type": "H"},        # too small to read
        {"text": "ID.", "polygon": outline(170, 60, 199, 99), "line_idx": 2, "type": "H"},      # touches the page edge
    ]
    image = image or Image.new("RGB", (200, 100), "white")
    return {"image": image, "annotations": json.dumps(annotations), "filename": "p.jpg"}


def sideways_page() -> Image.Image:
    """A page as a phone stores it: the pixels on their side, with a tag that says how to turn it.

    Upright, the page is white with the word "Picture" filled in black where its outline says.
    """
    upright = Image.new("RGB", (200, 100), "white")
    upright.paste("black", (10, 10, 90, 40))
    stored = upright.transpose(Image.Transpose.ROTATE_90)  # what the camera saved
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: turn a quarter clockwise to view
    buffer = io.BytesIO()
    stored.save(buffer, format="PNG", exif=exif)
    return Image.open(io.BytesIO(buffer.getvalue()))


def test_gnhk_markers_and_boxes():
    script = load_script("download_gnhk")
    assert script.is_marker("%math%") and script.is_marker("%NA%")
    assert not script.is_marker("50%") and not script.is_marker("%")
    assert script.word_box(outline(10, 10, 90, 40), 200, 100) == (8, 8, 92, 42)
    assert script.word_box(outline(170, 60, 199, 99), 200, 100) == (168, 58, 200, 100)  # kept on the page
    slanted = {"x0": 20, "y0": 12, "x1": 18, "y1": 40, "x2": 80, "y2": 44, "x3": 84, "y3": 10}
    assert script.word_box(slanted, 200, 100, margin=0) == (18, 10, 84, 44)


def test_gnhk_keeps_only_usable_handwritten_words():
    script = load_script("download_gnhk")
    words = list(script.handwritten_words(json.loads(page()["annotations"]), 200, 100))
    assert [text for text, _ in words] == ["Picture", "ID."]


def test_gnhk_prepare_crops_words_and_writes_a_manifest(tmp_path):
    script = load_script("download_gnhk")
    output = tmp_path / "out"
    assert script.prepare([page(), page()], output) == (4, 0)
    rows = read_manifest(output)
    assert [row["text"] for row in rows] == ["Picture", "ID.", "Picture", "ID."]
    with Image.open(output / rows[0]["image"]) as image:
        assert image.size == (84, 34) and image.mode == "RGB"
    assert (output / ".gitignore").read_text() == "*\n"
    assert script.prepare([page(), page()], tmp_path / "three", max_samples=3) == (3, 0)


def test_gnhk_turns_a_sideways_page_upright_before_cutting(tmp_path):
    script = load_script("download_gnhk")
    stored = sideways_page()
    assert stored.size == (100, 200)  # on its side, so the outlines would land on the wrong pixels
    assert script.prepare([page(stored)], tmp_path / "out") == (2, 0)
    rows = read_manifest(tmp_path / "out")
    with Image.open(tmp_path / "out" / rows[0]["image"]) as crop:
        assert rows[0]["text"] == "Picture" and crop.size == (84, 34)
        assert crop.getpixel((42, 17)) == (0, 0, 0)  # the word itself, not blank paper


def test_gnhk_skips_a_page_its_outlines_do_not_fit(tmp_path):
    script = load_script("download_gnhk")
    sideways_without_a_tag = Image.new("RGB", (100, 200), "white")
    assert not script.outlines_fit(json.loads(page()["annotations"]), 100, 200)
    assert script.outlines_fit(json.loads(page()["annotations"]), 200, 100)
    assert script.prepare([page(sideways_without_a_tag), page()], tmp_path / "out") == (2, 1)
    assert [row["text"] for row in read_manifest(tmp_path / "out")] == ["Picture", "ID."]


# ---------------------------------------------------------------------------------- both

@pytest.mark.parametrize("name", ["download_lecturevideodb", "download_gnhk"])
def test_help_works_without_the_download_libraries(name, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [name, "--help"])
    with pytest.raises(SystemExit) as stop:
        load_script(name).main()
    assert stop.value.code == 0 and "--max-samples" in capsys.readouterr().out
