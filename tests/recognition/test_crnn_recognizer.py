from pathlib import Path

import numpy as np
import pytest
import torch

import whiteboard_extraction.recognition.crnn_recognizer as crnn_module
from whiteboard_extraction.recognition.base import RecognizedBlock


class FakeCRNN:
    """Small stand-in for the trained CRNN."""

    instances = []

    def __init__(self):
        self.input = None
        self.output_lengths_input = None
        self.instances.append(self)

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.evaluating = True
        return self

    def load_state_dict(self, state_dict):
        self.state_dict = state_dict

    def __call__(self, images):
        self.input = images
        return torch.zeros((1, 20, 10), device=images.device)

    def output_lengths(self, widths):
        self.output_lengths_input = widths
        return torch.div(widths + 3, 4, rounding_mode="floor")


@pytest.fixture
def recognizer_dependencies(monkeypatch):
    """Replace checkpoint loading, model inference, and decoding."""

    FakeCRNN.instances.clear()

    checkpoint = {
        "character_vocabulary": crnn_module.CHARACTER_VOCABULARY,
        "image_height": crnn_module.IMAGE_HEIGHT,
        "model_state_dict": {"fake_parameter": torch.tensor(1)},
    }

    monkeypatch.setattr(
        crnn_module.torch,
        "load",
        lambda *args, **kwargs: checkpoint,
    )
    monkeypatch.setattr(crnn_module, "CRNN", FakeCRNN)

    decoded = []

    def fake_decode(log_probs, input_lengths, beam_size):
        decoded.append({
            "log_probs": log_probs,
            "input_lengths": input_lengths,
            "beam_size": beam_size,
        })
        # Character IDs 2 and 3 correspond to the first two
        # characters in CHARACTER_VOCABULARY.
        return [[2, 3]]

    monkeypatch.setattr(
        crnn_module,
        "_beam_search_decode",
        fake_decode,
    )

    return checkpoint, decoded


@pytest.fixture
def recognizer(recognizer_dependencies):
    return crnn_module.CRNNRecognizer(
        checkpoint_path=Path("fake-checkpoint.pt"),
        region_extractor=lambda image: [],
        device="cpu",
        beam_size=12,
    )


def test_loads_checkpoint_and_enters_eval_mode(recognizer):
    model = FakeCRNN.instances[-1]

    assert model.evaluating
    assert model.state_dict == {"fake_parameter": torch.tensor(1)}
    assert model.device == torch.device("cpu")


def test_rejects_checkpoint_with_wrong_vocabulary(
    monkeypatch,
):
    checkpoint = {
        "character_vocabulary": "incorrect",
        "image_height": crnn_module.IMAGE_HEIGHT,
        "model_state_dict": {},
    }

    monkeypatch.setattr(
        crnn_module.torch,
        "load",
        lambda *args, **kwargs: checkpoint,
    )

    with pytest.raises(ValueError, match="vocabulary"):
        crnn_module.CRNNRecognizer(
            Path("fake.pt"),
            region_extractor=lambda image: [],
            device="cpu",
        )


def test_rejects_checkpoint_with_wrong_image_height(
    monkeypatch,
):
    checkpoint = {
        "character_vocabulary": crnn_module.CHARACTER_VOCABULARY,
        "image_height": crnn_module.IMAGE_HEIGHT + 1,
        "model_state_dict": {},
    }

    monkeypatch.setattr(
        crnn_module.torch,
        "load",
        lambda *args, **kwargs: checkpoint,
    )

    with pytest.raises(ValueError, match="image height"):
        crnn_module.CRNNRecognizer(
            Path("fake.pt"),
            region_extractor=lambda image: [],
            device="cpu",
        )


def test_recognizes_crop_and_preprocesses_correctly(
    recognizer,
    recognizer_dependencies,
):
    crop = np.full((20, 41), 255, dtype=np.uint8)

    text = recognizer._recognize_crop(crop)

    model = FakeCRNN.instances[-1]

    # 20x41 is resized to 32x66, preserving aspect ratio.
    # Width is padded to the next multiple of four: 68.
    assert model.input.shape == (1, 1, 32, 68)
    assert model.input.dtype == torch.float32
    assert model.input.device.type == "cpu"

    # The padded area should be white.
    assert torch.all(model.input[:, :, :, 66:] == 1.0)

    # The original crop is white, so its normalized pixels are also 1.
    assert torch.all(model.input[:, :, :, :66] == 1.0)

    assert model.output_lengths_input.tolist() == [66]

    _, decoded = recognizer_dependencies
    assert decoded[0]["beam_size"] == 12

    assert text == crnn_module.CHARACTER_VOCABULARY[:2]


def test_recognizes_color_crop(recognizer):
    # OpenCV input is BGR. A valid color image should be converted to grayscale.
    crop = np.zeros((32, 64, 3), dtype=np.uint8)
    crop[:, :, 2] = 255

    text = recognizer._recognize_crop(crop)

    assert text == crnn_module.CHARACTER_VOCABULARY[:2]


@pytest.mark.parametrize(
    "crop",
    [
        None,
        np.empty((0, 0), dtype=np.uint8),
    ],
)
def test_empty_crop_returns_empty_string(recognizer, crop):
    assert recognizer._recognize_crop(crop) == ""


def test_recognize_calls_region_extractor_and_preserves_metadata(
    recognizer_dependencies,
):
    crop = np.full((32, 64), 255, dtype=np.uint8)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    calls = []

    def extract_regions(image):
        calls.append(image)
        return [
            (crop, "equation"),
            (crop, "prose"),
        ]

    recognizer = crnn_module.CRNNRecognizer(
        Path("fake.pt"),
        region_extractor=extract_regions,
        device="cpu",
    )

    blocks = recognizer.recognize(12.5, frame)

    assert calls == [frame]
    assert len(blocks) == 2

    assert all(isinstance(block, RecognizedBlock) for block in blocks)

    assert [block.kind for block in blocks] == [
        "equation",
        "prose",
    ]

    assert [block.text for block in blocks] == [
        crnn_module.CHARACTER_VOCABULARY[:2],
        crnn_module.CHARACTER_VOCABULARY[:2],
    ]

    assert all(block.timestamp == 12.5 for block in blocks)
    assert all(block.confidence is None for block in blocks)


def test_recognize_ignores_empty_predictions(
    recognizer_dependencies,
    monkeypatch,
):
    crop = np.zeros((32, 64), dtype=np.uint8)

    recognizer = crnn_module.CRNNRecognizer(
        Path("fake.pt"),
        region_extractor=lambda image: [(crop, "equation")],
        device="cpu",
    )

    monkeypatch.setattr(
        recognizer,
        "_recognize_crop",
        lambda crop: "   ",
    )

    assert recognizer.recognize(1.0, np.zeros((100, 100, 3))) == []


def test_recognize_rejects_unsupported_region_kind(
    recognizer_dependencies,
):
    crop = np.zeros((32, 64), dtype=np.uint8)

    recognizer = crnn_module.CRNNRecognizer(
        Path("fake.pt"),
        region_extractor=lambda image: [(crop, "diagram")],
        device="cpu",
    )

    with pytest.raises(ValueError, match="Unsupported content kind"):
        recognizer.recognize(1.0, np.zeros((100, 100, 3)))