"""Settings for the web app, read from environment variables."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

_FALSE = {"0", "false", "no", "off", ""}


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() not in _FALSE


@dataclass(frozen=True)
class AppConfig:
    data_dir: Path = Path("instance")
    secret_key: str = field(default_factory=lambda: secrets.token_hex(32))
    engine: str = "simulated"
    recognizer: str = "ocr"
    llm_model: str = ""
    crnn_checkpoint: str = ""
    seed_demo: bool = True
    start_runner: bool = True
    max_upload_bytes: int = 4 * 1024**3
    max_concurrent_jobs: int = 1
    recent_limit: int = 8
    sample_interval: float = 2.0
    keyframe_threshold: float = 0.02
    board_detector: str = "cv2"
    skip_occlusion: bool = True
    skip_inpainting: bool = True
    skip_enhancement: bool = False

    @classmethod
    def from_env(cls) -> AppConfig:
        env = os.environ
        return cls(
            data_dir=Path(env.get("UPLOAD_ROOT", "instance")),
            secret_key=env.get("SECRET_KEY") or secrets.token_hex(32),
            engine=env.get("WCE_ENGINE", "simulated"),
            recognizer=env.get("WCE_RECOGNIZER", "ocr"),
            llm_model=env.get("WCE_LLM_MODEL", ""),
            crnn_checkpoint=env.get("WCE_CRNN_CHECKPOINT", ""),
            seed_demo=_flag("WCE_SEED_DEMO", True),
            max_upload_bytes=int(float(env.get("WCE_MAX_UPLOAD_GB", "4")) * 1024**3),
            max_concurrent_jobs=int(env.get("WCE_MAX_CONCURRENT_JOBS", "1")),
            sample_interval=float(env.get("WCE_SAMPLE_INTERVAL", "2.0")),
            keyframe_threshold=float(env.get("WCE_KEYFRAME_THRESHOLD", "0.02")),
            board_detector=env.get("WCE_BOARD_DETECTOR", "cv2"),
            skip_occlusion=_flag("WCE_SKIP_OCCLUSION", True),
            skip_inpainting=_flag("WCE_SKIP_INPAINTING", True),
            skip_enhancement=_flag("WCE_SKIP_ENHANCEMENT", False),
        )
