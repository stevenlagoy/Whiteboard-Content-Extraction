from pathlib import Path
from collections.abc import Callable

import cv2
import numpy as np
import torch
from PIL import Image

from .base import RecognizedBlock
from .crnn_ocr import (
    CRNN,
    IMAGE_HEIGHT,
    CHARACTER_VOCABULARY,
    CHAR_TO_INDEX,
    CTC_BLANK,
    _beam_search_decode,
)


# Each region contains:
# (cropped image, recognized content kind)
RegionExtractor = Callable[
    [np.ndarray],
    list[tuple[np.ndarray, str]],
]


class CRNNRecognizer:
    """CRNN implementation of the common Recognizer interface."""

    def __init__(
        self,
        checkpoint_path: Path,
        region_extractor: RegionExtractor,
        device: str = "cuda",
        beam_size: int = 30,
    ):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            self.device = torch.device("cpu")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        if checkpoint["character_vocabulary"] != CHARACTER_VOCABULARY:
            raise ValueError("Checkpoint vocabulary does not match CRNN vocabulary.")

        if checkpoint["image_height"] != IMAGE_HEIGHT:
            raise ValueError("Checkpoint image height does not match CRNN configuration")

        self.model = CRNN().to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.region_extractor = region_extractor
        self.beam_size = beam_size

    @torch.inference_mode()
    def _recognize_crop(self, crop: np.ndarray) -> str:
        if crop is None or crop.size == 0:
            return ""
        
        if crop.ndim == 3:
            grayscale = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            grayscale = crop

        height, width = grayscale.shape
        resized_width = max(
            1,
            round(width * IMAGE_HEIGHT / height),
        )

        resized = Image.fromarray(grayscale).resize(
            (resized_width, IMAGE_HEIGHT),
            Image.Resampling.BILINEAR,
        )

        pixels = np.asarray(resized, dtype=np.float32) / 255.0

        image = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
        padded_width = ((resized_width + 3) // 4) * 4

        padded = torch.ones(
            (1, 1, IMAGE_HEIGHT, padded_width),
            dtype=torch.float32,
        )
        padded[:, :, :, :resized_width] = image

        padded = padded.to(self.device)
        widths = torch.tensor([resized_width], dtype=torch.long, device=self.device)

        log_probabilities = self.model(padded)
        input_lengths = self.model.output_lengths(widths)

        prediction = _beam_search_decode(
            log_probabilities,
            input_lengths,
            beam_size=self.beam_size,
        )[0]

        index_to_char = {
            index + 2: character
            for index, character in enumerate(CHARACTER_VOCABULARY)
        }

        return "".join(
            index_to_char[index]
            for index in prediction
            if index != CTC_BLANK and index in index_to_char
        )

    def recognize(
        self,
        timestamp: float,
        image: np.ndarray,
    ) -> list[RecognizedBlock]:
        blocks = []

        regions = self.region_extractor(image)

        for crop, kind in regions:
            if kind not in ("equation", "prose"):
                raise ValueError(f"Unsupported content kind: {kind!r}")

            text = self._recognize_crop(crop).strip()

            if text:
                blocks.append(
                    RecognizedBlock(
                        text=text,
                        kind=kind,
                        timestamp=timestamp,
                        confidence=None,
                    )
                )

        return blocks