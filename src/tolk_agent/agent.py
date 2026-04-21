from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .exporter import Exporter
from .ocr import OcrEngine
from .translator import Translator
from .types import TranslationResult
from .utils import validate_image_path


class ImageTranslationAgent:
    def __init__(
        self,
        *,
        settings: Settings,
        ocr_engine: OcrEngine,
        translator: Translator,
        exporter: Exporter,
    ) -> None:
        self._settings = settings
        self._ocr_engine = ocr_engine
        self._translator = translator
        self._exporter = exporter

    def process(self, image_paths: list[str], *, bundle_name: str | None = None) -> dict[str, object]:
        if not image_paths:
            raise ValueError("at least one image path is required")

        results: list[TranslationResult] = []
        validated_paths = [validate_image_path(Path(item)) for item in image_paths]
        for path in validated_paths:
            ocr_result = self._ocr_engine.extract_text(path, languages=self._settings.ocr_languages)
            translated = self._translator.translate(
                ocr_result,
                source_language_hint=self._settings.source_language_hint,
            )
            results.append(translated)

        effective_bundle_name = bundle_name or self._default_bundle_name(validated_paths)
        output_files = self._exporter.export(
            results,
            output_dir=self._settings.output_dir,
            bundle_name=effective_bundle_name,
        )
        return {
            "bundle_name": effective_bundle_name,
            "processed_files": len(results),
            "source_files": [str(path) for path in validated_paths],
            "output_files": output_files,
        }

    def _default_bundle_name(self, paths: list[Path]) -> str:
        if len(paths) == 1:
            return paths[0].stem
        return f"translation_batch_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
