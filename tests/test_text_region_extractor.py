# tests/recognition/test_text_region_extractor.py

import numpy as np

from whiteboard_extraction.recognition.text_region_extractor import (
    extract_text_regions,
)


def test_extractor_returns_valid_crops_and_kinds():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    regions = extract_text_regions(frame)

    assert isinstance(regions, list)

    for crop, kind in regions:
        assert isinstance(crop, np.ndarray)
        assert crop.size > 0
        assert crop.ndim in (2, 3)
        assert kind in ("equation", "prose")