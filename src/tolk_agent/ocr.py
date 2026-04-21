from __future__ import annotations

import locale
import shutil
import subprocess
from pathlib import Path
from typing import Protocol

from .types import OcrResult


class OcrEngine(Protocol):
    def extract_text(self, image_path: Path, *, languages: str) -> OcrResult:
        ...


class TesseractOcrEngine:
    def __init__(self, command: str = "tesseract") -> None:
        self._command = command

    def extract_text(self, image_path: Path, *, languages: str) -> OcrResult:
        if shutil.which(self._command) is None:
            raise RuntimeError(f"tesseract command not found: {self._command}")

        completed = subprocess.run(
            [self._command, str(image_path), "stdout", "-l", languages],
            capture_output=True,
            text=True,
            encoding=locale.getpreferredencoding(False),
            errors="replace",
            timeout=60,
            check=False,
        )
        if completed.returncode != 0:
            stderr = completed.stderr.strip() or completed.stdout.strip() or "ocr failed"
            raise RuntimeError(stderr)

        text = completed.stdout.strip()
        if not text:
            raise RuntimeError(f"no text extracted from {image_path.name}")

        detected_language = "sv" if "swe" in languages else (languages.split("+", maxsplit=1)[0] or "")
        return OcrResult(
            source_path=str(image_path),
            extracted_text=text,
            detected_language=detected_language,
            confidence_notes="OCR completed with local tesseract.",
        )
