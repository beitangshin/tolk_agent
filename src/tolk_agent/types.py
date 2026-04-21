from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class OcrResult:
    source_path: str
    extracted_text: str
    detected_language: str
    confidence_notes: str = ""


@dataclass(slots=True)
class TranslationResult:
    source_path: str
    file_name: str
    detected_language: str
    original_text: str
    chinese_translation: str
    english_translation: str
    confidence_notes: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)
