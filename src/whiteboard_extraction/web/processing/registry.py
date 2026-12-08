"""Choose the processing engine by name. Add an entry to register a new engine."""

from __future__ import annotations

from collections.abc import Callable

from whiteboard_extraction.recognition.base import Recognizer
from whiteboard_extraction.recognition.registry import build_recognizer

from ..config import AppConfig
from .base import ProcessingEngine
from .pipeline import PipelineEngine
from .simulated import SimulatedEngine
from .pipeline import PipelineEngine, VideoSettings


def _video_settings(config: AppConfig) -> VideoSettings:
    return VideoSettings(
        interval=config.sample_interval,
        threshold=config.keyframe_threshold,
        detector=config.board_detector,
        skip_occlusion=config.skip_occlusion,
        skip_inpainting=config.skip_inpainting,
        skip_enhancement=config.skip_enhancement,
    )


ENGINE_FACTORIES: dict[str, Callable[[AppConfig], ProcessingEngine]] = {
    "simulated": lambda config: SimulatedEngine(),
    "pipeline": lambda config: PipelineEngine(
        _recognizer(config),
        settings=_video_settings(config),
        work_dir=config.data_dir / "work",
    ),
}


def _recognizer(config: AppConfig):
    # build_recognizer imports each backend on demand, so PyTorch loads only for "crnn".
    from whiteboard_extraction.recognition import build_recognizer

    settings = {"llm_model": config.llm_model, "crnn_checkpoint": config.crnn_checkpoint}
    if config.recognizer == "crnn":
        from whiteboard_extraction.recognition.line_extraction import extract_lines
        return build_recognizer("crnn", region_extractor=extract_lines, **settings)
    return build_recognizer(config.recognizer, **settings)

    settings = {"llm_model": config.llm_model, "crnn_checkpoint": config.crnn_checkpoint}
    if config.recognizer == "crnn":
        from whiteboard_extraction.recognition.line_extraction import extract_lines
        return build_recognizer("crnn", region_extractor=extract_lines, **settings)
    return build_recognizer(config.recognizer, **settings)

ENGINE_FACTORIES: dict[str, Callable[[AppConfig], ProcessingEngine]] = {
    "simulated": lambda config: SimulatedEngine(),
    "pipeline": lambda config: PipelineEngine(_recognizer(config)),
}


def build_engine(config: AppConfig) -> ProcessingEngine:
    try:
        factory = ENGINE_FACTORIES[config.engine]
    except KeyError:
        known = ", ".join(sorted(ENGINE_FACTORIES))
        raise ValueError(f"Unknown engine {config.engine!r}; use one of: {known}.") from None
    return factory(config)
