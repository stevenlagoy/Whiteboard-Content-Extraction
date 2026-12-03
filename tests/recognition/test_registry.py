# tests/recognition/test_registry.py

from pathlib import Path

import numpy as np
import pytest

from whiteboard_extraction.recognition import registry
from whiteboard_extraction.recognition.crnn_recognizer import CRNNRecognizer


def test_build_crnn_recognizer_receives_region_extractor(
    monkeypatch,
    tmp_path,
):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()

    def extract_regions(image):
        return []

    # Avoid loading a real model in this registry test.
    class FakeCRNNRecognizer:
        def __init__(self, checkpoint_path, region_extractor, **kwargs):
            self.checkpoint_path = checkpoint_path
            self.region_extractor = region_extractor

    monkeypatch.setattr(
        "whiteboard_extraction.recognition.crnn_recognizer.CRNNRecognizer",
        FakeCRNNRecognizer,
    )

    recognizer = registry.build_recognizer(
        "crnn",
        crnn_checkpoint=str(checkpoint),
        region_extractor=extract_regions,
    )

    assert isinstance(recognizer, FakeCRNNRecognizer)
    assert recognizer.checkpoint_path == checkpoint
    assert recognizer.region_extractor is extract_regions


def test_build_crnn_requires_checkpoint():
    with pytest.raises(ValueError, match="checkpoint"):
        registry.build_recognizer(
            "crnn",
            crnn_checkpoint="",
            region_extractor=lambda image: [],
        )


def test_build_crnn_requires_region_extractor():
    with pytest.raises((TypeError, ValueError)):
        registry.build_recognizer(
            "crnn",
            crnn_checkpoint="model.pt",
        )

def test_environment_builds_crnn_with_region_extractor(monkeypatch):
    extractor = lambda image: []
    captured = {}

    class FakeCRNNRecognizer:
        def recognize(self, timestamp, image):
            return []

    def fake_crnn_recognizer(**kwargs):
        captured.update(kwargs)
        return FakeCRNNRecognizer()

    monkeypatch.setattr(
        registry,
        "CRNNRecognizer",
        fake_crnn_recognizer,
    )

    recognizer = registry.recognizer_from_env(
        {
            "WCE_RECOGNIZER": "crnn",
            "WCE_CRNN_CHECKPOINT": "best_model.pt",
        },
        region_extractor=extractor,
    )

    assert isinstance(recognizer, FakeCRNNRecognizer)
    assert captured["checkpoint_path"] == Path("best_model.pt")
    assert captured["region_extractor"] is extractor
    