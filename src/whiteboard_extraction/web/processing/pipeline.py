"""Engine that sends the video through video/pipeline.py, then recognizes its board images."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from whiteboard_extraction.recognition.base import RecognizedBlock, Recognizer
from whiteboard_extraction.reconstruction.document import BoardDocument
from whiteboard_extraction.recognition.pipeline import recognize_keyframes

from .base import ProcessingRequest, ProgressReporter

VIDEO_SHARE = 0.6  # fraction of the progress bar given to the video stages; recognition gets the rest


@dataclass(frozen=True)
class VideoSettings:
    """Options forwarded to video.pipeline.run_pipeline."""

    interval: float = 2.0
    threshold: float = 0.02
    quota: int = 0
    detector: str = "cv2"
    skip_occlusion: bool = True
    skip_inpainting: bool = True
    skip_enhancement: bool = False


@dataclass(frozen=True)
class PipelineStages:
    """The swappable stages. Replace any field to change one step."""

    extract_boards: Callable[..., list]  # video.pipeline.run_pipeline: video -> BoardKeyframe list
    read_image: Callable[[Path], np.ndarray | None]
    build: Callable[[list[list[RecognizedBlock]]], BoardDocument]

    @classmethod
    def default(cls) -> PipelineStages:
        # Imported here so the web app starts without OpenCV unless this engine is used.
        import cv2

        from whiteboard_extraction.reconstruction.document import build_document
        from whiteboard_extraction.video.pipeline import run_pipeline

        return cls(run_pipeline, cv2.imread, build_document)


class PipelineEngine:
    name = "Pipeline engine"

    def __init__(
        self,
        recognizer: Recognizer,
        stages: PipelineStages | None = None,
        settings: VideoSettings | None = None,
        seconds_per_media_second: float = 0.5,
        work_dir: Path | None = None,
    ) -> None:
        self._recognizer = recognizer
        self._stages = stages or PipelineStages.default()
        self._settings = settings or VideoSettings()
        self._rate = seconds_per_media_second
        self._work_dir = work_dir

    def estimate_seconds(self, clip_seconds: float) -> float:
        return clip_seconds * self._rate

    def process(self, request: ProcessingRequest, reporter: ProgressReporter) -> BoardDocument:
        if request.media_path is None:
            raise RuntimeError("The original video file is not available for processing.")
        stages, settings = self._stages, self._settings
        if self._work_dir is not None:
            self._work_dir.mkdir(parents=True, exist_ok=True)

        # The video pipeline writes every stage to disk, so each job gets a scratch folder
        # that is removed when the job ends, whether it finishes, fails, or is cancelled.
        with tempfile.TemporaryDirectory(prefix="wce-", dir=self._work_dir) as scratch:
            keyframes = stages.extract_boards(
                request.media_path,
                output_root=Path(scratch),
                interval=settings.interval,
                threshold=settings.threshold,
                quota=settings.quota,
                detector=settings.detector,
                skip_occlusion=settings.skip_occlusion,
                skip_inpainting=settings.skip_inpainting,
                skip_enhancement=settings.skip_enhancement,
                start_seconds=request.start_seconds,
                end_seconds=request.end_seconds,
                on_progress=lambda fraction: reporter.report(VIDEO_SHARE * fraction),
                contact_sheets=False,
            )
            reporter.report(VIDEO_SHARE)

            recognized: list[list[RecognizedBlock]] = []
            for index, keyframe in enumerate(keyframes, start=1):
                image = stages.read_image(keyframe.image_path)
                if image is None:
                    raise RuntimeError(f"Could not read the board image {keyframe.image_path.name}.")
                # One frame per call keeps memory flat; recognize_keyframes checks every block's kind.
                recognized.extend(recognize_keyframes(self._recognizer, [(keyframe.timestamp, image)]))
                reporter.report(VIDEO_SHARE + (1 - VIDEO_SHARE) * index / len(keyframes))
                
        reporter.report(1.0)
        return stages.build(recognized)