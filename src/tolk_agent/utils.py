from __future__ import annotations

from pathlib import Path

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

_MOJIBAKE_MARKERS = (
    "Ã",
    "Â",
    "â€",
    "â€™",
    "â€œ",
    "â€?",
    "�",
    "鈥",
    "鈧",
    "盲",
    "氓",
    "枚",
    "搂",
    "漏",
    "锛",
    "銆",
    "浣",
    "犲",
    "涓",
    "€?",
)


def validate_image_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"image file not found: {resolved}")
    if resolved.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(
            f"unsupported file type '{resolved.suffix}'. Supported: {', '.join(sorted(SUPPORTED_IMAGE_SUFFIXES))}"
        )
    return resolved


def repair_utf8_mojibake(text: str) -> str:
    """Repair common UTF-8 text that was decoded through a Windows code page."""
    repaired = text
    for encoding in ("gb18030", "cp1252"):
        candidate = _try_repair_mojibake(repaired, encoding)
        if candidate and _mojibake_score(candidate) + 2 < _mojibake_score(repaired):
            repaired = candidate
    return repaired


def _try_repair_mojibake(text: str, encoding: str) -> str | None:
    try:
        return text.encode(encoding).decode("utf-8")
    except UnicodeError:
        return None


def _mojibake_score(text: str) -> int:
    score = sum(text.count(marker) * len(marker) for marker in _MOJIBAKE_MARKERS)
    score += text.count("\ufffd") * 10
    return score
