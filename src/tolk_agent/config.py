from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    deepseek_api_key: str | None
    deepseek_base_url: str
    deepseek_model: str
    deepseek_timeout_sec: int
    deepseek_max_retries: int
    output_dir: Path
    tesseract_command: str
    ocr_languages: str
    ocr_psm_modes: str
    ocr_preprocess: bool
    source_language_hint: str
    ocr_backend: str = "tesseract"
    paddle_auto_crop: bool = True
    paddle_doc_orientation: bool = True
    paddle_doc_unwarping: bool = True
    paddle_textline_orientation: bool = True
    paddle_crop_padding: float = 0.02
    vision_api_key: str | None = None
    vision_base_url: str = ""
    vision_model: str = ""
    vision_timeout_sec: int = 120
    vision_max_retries: int = 2


def _env_flag(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def load_settings() -> Settings:
    return Settings(
        deepseek_api_key=os.getenv("TOLK_AGENT_DEEPSEEK_API_KEY"),
        deepseek_base_url=os.getenv("TOLK_AGENT_DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        deepseek_model=os.getenv("TOLK_AGENT_DEEPSEEK_MODEL", "deepseek-chat"),
        deepseek_timeout_sec=int(os.getenv("TOLK_AGENT_DEEPSEEK_TIMEOUT_SEC", "60")),
        deepseek_max_retries=max(0, int(os.getenv("TOLK_AGENT_DEEPSEEK_MAX_RETRIES", "2"))),
        output_dir=Path(os.getenv("TOLK_AGENT_OUTPUT_DIR", str(Path.cwd() / "output"))).expanduser().resolve(),
        tesseract_command=os.getenv("TOLK_AGENT_TESSERACT_COMMAND", "tesseract"),
        ocr_languages=os.getenv("TOLK_AGENT_OCR_LANGUAGES", "swe+eng"),
        ocr_psm_modes=os.getenv("TOLK_AGENT_OCR_PSM_MODES", "3,4,6"),
        ocr_preprocess=_env_flag("TOLK_AGENT_OCR_PREPROCESS", default=True),
        source_language_hint=os.getenv("TOLK_AGENT_SOURCE_LANGUAGE_HINT", "sv"),
        ocr_backend=os.getenv("TOLK_AGENT_OCR_BACKEND", "tesseract"),
        paddle_auto_crop=_env_flag("TOLK_AGENT_PADDLE_AUTO_CROP", default=True),
        paddle_doc_orientation=_env_flag("TOLK_AGENT_PADDLE_DOC_ORIENTATION", default=True),
        paddle_doc_unwarping=_env_flag("TOLK_AGENT_PADDLE_DOC_UNWARPING", default=True),
        paddle_textline_orientation=_env_flag("TOLK_AGENT_PADDLE_TEXTLINE_ORIENTATION", default=True),
        paddle_crop_padding=float(os.getenv("TOLK_AGENT_PADDLE_CROP_PADDING", "0.02")),
        vision_api_key=os.getenv("TOLK_AGENT_VISION_API_KEY"),
        vision_base_url=os.getenv("TOLK_AGENT_VISION_BASE_URL", ""),
        vision_model=os.getenv("TOLK_AGENT_VISION_MODEL", ""),
        vision_timeout_sec=int(os.getenv("TOLK_AGENT_VISION_TIMEOUT_SEC", "120")),
        vision_max_retries=max(0, int(os.getenv("TOLK_AGENT_VISION_MAX_RETRIES", "2"))),
    )
