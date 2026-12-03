# tests/recognition/test_board_detection.py

import cv2
import numpy as np
import pytest

from whiteboard_extraction.recognition.board_detection import (
    crop_to_board,
    detect_board_region,
    detect_textboxes,
)


def test_crop_to_board_returns_expected_region():
    frame = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(
        100, 100, 3
    )

    crop = crop_to_board(frame, (10, 20, 30, 40))

    assert crop.shape == (40, 30, 3)
    np.testing.assert_array_equal(
        crop,
        frame[20:60, 10:40],
    )


def test_crop_to_board_clamps_box_to_frame():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    crop = crop_to_board(frame, (80, 80, 40, 40))

    assert crop.shape == (20, 20, 3)


def test_crop_to_board_rejects_box_outside_frame():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="outside the frame"):
        crop_to_board(frame, (150, 150, 20, 20))


@pytest.mark.parametrize(
    "frame",
    [
        None,
        np.empty((0, 0, 3), dtype=np.uint8),
    ],
)
def test_detect_board_region_rejects_empty_frame(frame):
    with pytest.raises(ValueError, match="Frame is empty"):
        detect_board_region(frame)


def test_detect_textboxes_uses_detect_interface():
    class FakeDetector:
        def detect(self, frame):
            return (
                np.array([
                    [10, 20, 100, 30],
                    [50, 80, 120, 25],
                    [0, 0, 20, 10],
                ]),
                np.array([0.9, 0.8, 0.2]),
            )

    frame = np.zeros((200, 300, 3), dtype=np.uint8)

    boxes = detect_textboxes(
        frame,
        FakeDetector(),
        threshold=0.5,
    )

    assert boxes == [
        (10, 20, 100, 30),
        (50, 80, 120, 25),
    ]


def test_detect_textboxes_rejects_empty_frame():
    class FakeDetector:
        pass

    with pytest.raises(ValueError, match="Frame is empty"):
        detect_textboxes(
            np.empty((0, 0, 3), dtype=np.uint8),
            FakeDetector(),
        )


def test_detect_textboxes_ignores_invalid_boxes():
    class FakeDetector:
        def detect(self, frame):
            return (
                np.array([
                    [10, 20, 0, 30],
                    [10, 20, 30, 0],
                    [10, 20, 30, 40],
                ]),
                np.array([0.9, 0.9, 0.9]),
            )

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    assert detect_textboxes(frame, FakeDetector()) == [
        (10, 20, 30, 40),
    ]