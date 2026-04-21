from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    deepseek_api_key: str | None
    deepseek_base_url: str
    deepseek_model: str
    output_dir: Path
    tesseract_command: str
    ocr_languages: str
    source_language_hint: str


def load_settings() -> Settings:
    return Settings(
        deepseek_api_key=os.getenv("TOLK_AGENT_DEEPSEEK_API_KEY"),
        deepseek_base_url=os.getenv("TOLK_AGENT_DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        deepseek_model=os.getenv("TOLK_AGENT_DEEPSEEK_MODEL", "deepseek-chat"),
        output_dir=Path(os.getenv("TOLK_AGENT_OUTPUT_DIR", str(Path.cwd() / "output"))).expanduser().resolve(),
        tesseract_command=os.getenv("TOLK_AGENT_TESSERACT_COMMAND", "tesseract"),
        ocr_languages=os.getenv("TOLK_AGENT_OCR_LANGUAGES", "swe+eng"),
        source_language_hint=os.getenv("TOLK_AGENT_SOURCE_LANGUAGE_HINT", "sv"),
    )
