from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class OcrRegion:
    id: str
    text: str
    bbox: tuple[int, int, int, int]
    confidence: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "text": self.text,
            "bbox": list(self.bbox),
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "OcrRegion":
        return cls(
            id=str(data.get("id", "")),
            text=str(data.get("text", "")),
            bbox=_parse_bbox(data.get("bbox")),
            confidence=_parse_optional_float(data.get("confidence")),
        )


@dataclass(slots=True)
class TranslationRegion:
    id: str
    original_text: str
    chinese_translation: str
    english_translation: str
    bbox: tuple[int, int, int, int]
    confidence: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "original_text": self.original_text,
            "chinese_translation": self.chinese_translation,
            "english_translation": self.english_translation,
            "bbox": list(self.bbox),
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "TranslationRegion":
        return cls(
            id=str(data.get("id", "")),
            original_text=str(data.get("original_text", "")),
            chinese_translation=str(data.get("chinese_translation", "")),
            english_translation=str(data.get("english_translation", "")),
            bbox=_parse_bbox(data.get("bbox")),
            confidence=_parse_optional_float(data.get("confidence")),
        )


@dataclass(slots=True)
class OcrResult:
    source_path: str
    extracted_text: str
    detected_language: str
    confidence_notes: str = ""
    page_number: int | None = None
    page_number_source: str = ""
    image_width: int | None = None
    image_height: int | None = None
    regions: list[OcrRegion] | None = None


@dataclass(slots=True)
class TranslationResult:
    source_path: str
    file_name: str
    detected_language: str
    original_text: str
    chinese_translation: str
    english_translation: str
    confidence_notes: str = ""
    page_number: int | None = None
    page_number_source: str = ""
    source_fingerprint: str = ""
    image_width: int | None = None
    image_height: int | None = None
    translation_regions: list[TranslationRegion] | None = None
    layout_notes: str = ""

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["translation_regions"] = [
            region.to_dict() for region in self.translation_regions or []
        ]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "TranslationResult":
        raw_regions = data.get("translation_regions", [])
        regions = [
            TranslationRegion.from_dict(item)
            for item in raw_regions
            if isinstance(item, dict)
        ] if isinstance(raw_regions, list) else []
        return cls(
            source_path=str(data.get("source_path", "")),
            file_name=str(data.get("file_name", "")),
            detected_language=str(data.get("detected_language", "")),
            original_text=str(data.get("original_text", "")),
            chinese_translation=str(data.get("chinese_translation", "")),
            english_translation=str(data.get("english_translation", "")),
            confidence_notes=str(data.get("confidence_notes", "")),
            page_number=_parse_optional_int(data.get("page_number")),
            page_number_source=str(data.get("page_number_source", "")),
            source_fingerprint=str(data.get("source_fingerprint", "")),
            image_width=_parse_optional_int(data.get("image_width")),
            image_height=_parse_optional_int(data.get("image_height")),
            translation_regions=regions,
            layout_notes=str(data.get("layout_notes", "")),
        )


def _parse_optional_int(value: object) -> int | None:
    if value in {None, ""}:
        return None
    try:
        parsed = int(str(value))
    except (TypeError, ValueError):
        return None
    if parsed <= 0:
        return None
    return parsed


def _parse_optional_float(value: object) -> float | None:
    if value in {None, ""}:
        return None
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _parse_bbox(value: object) -> tuple[int, int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return (0, 0, 0, 0)
    parsed: list[int] = []
    for item in value:
        try:
            parsed.append(max(0, round(float(str(item)))))
        except (TypeError, ValueError):
            parsed.append(0)
    return (parsed[0], parsed[1], parsed[2], parsed[3])
