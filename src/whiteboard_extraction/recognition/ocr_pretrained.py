"""Recognition backend using a pretrained OCR model."""

import cv2
import numpy as np
from PIL import Image

from whiteboard_extraction.recognition.base import RecognizedBlock

_EQUATION_TYPES = {"isolated"}


def _onnx_device() -> str:
    """Pix2Text runs its formula model through ONNX Runtime, so match that provider list."""
    try:
        import onnxruntime as ort
    except ImportError:
        return "cpu"
    return "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"


def _reading_key(region: dict) -> tuple[float, float]:
    """(top, left) of a region's box, so output runs top to bottom, then left to right.

    A region without a position sorts last; the sort is stable, so those keep detector order.
    """
    position = region.get("position")
    if position is None:
        return (float("inf"), float("inf"))
    points = np.asarray(position, dtype=float).reshape(-1, 2)
    return (float(points[:, 1].min()), float(points[:, 0].min()))


def _default_device() -> str:
    """Use CUDA only when both PyTorch and ONNX Runtime can see it; Pix2Text breaks otherwise."""
    try:
        import onnxruntime
        import torch
    except ImportError:
        return "cpu"
    has_ort_cuda = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    return "cuda" if torch.cuda.is_available() and has_ort_cuda else "cpu"


class PretrainedOCRRecognizer:
    """Wraps a pretrained OCR engine (Pix2Text by default)."""

    def __init__(self, engine: str = "pix2text", device: str | None = None):
        self.engine = engine
        if engine == "pix2text":
            from pix2text import Pix2Text
            # Was hallucinating Chinese characters, restrict to English only
            self._p2t = Pix2Text.from_config(
                total_configs={"text_formula": {"languages": ("en",)}},
                device=device or _default_device(),
            )
        else:
            raise ValueError(f"Unsupported OCR engine {engine!r}.")

    def recognize(self, timestamp: float, image: np.ndarray) -> list[RecognizedBlock]:
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        regions = sorted(self._p2t.recognize(rgb, return_text=False), key=_reading_key)
        
        blocks = []
        for region in regions:
            text = region["text"].strip()
            if not text:
                continue
            kind = "equation" if region["type"] in _EQUATION_TYPES else "prose"
            score = region.get("score")
            blocks.append(RecognizedBlock(
                text=text,
                kind=kind,
                timestamp=timestamp,
                confidence=float(score) if score is not None else None,
            ))
        return blocks