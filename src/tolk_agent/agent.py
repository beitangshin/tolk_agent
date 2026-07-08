from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .exporter import Exporter
from .ocr import OcrEngine
from .page_order import infer_missing_page_numbers, ocr_document_key, result_document_key, sort_paths_by_page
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

    def process(
        self,
        image_paths: list[str],
        *,
        bundle_name: str | None = None,
        append: bool = False,
    ) -> dict[str, object]:
        if not image_paths:
            raise ValueError("at least one image path is required")

        results: list[TranslationResult] = []
        errors: list[dict[str, str]] = []
        validated_paths: list[Path] = []
        for item in image_paths:
            try:
                validated_paths.append(validate_image_path(Path(item)))
            except (FileNotFoundError, ValueError) as exc:
                errors.append({"source_path": str(Path(item).expanduser()), "error": str(exc)})
        validated_paths = sort_paths_by_page(validated_paths)

        effective_bundle_name = bundle_name or self._default_bundle_name(validated_paths)
        existing_results = self._load_existing_results(effective_bundle_name) if append else []
        existing_keys = {result_document_key(result) for result in existing_results}
        skipped: list[dict[str, str]] = []
        seen_keys = set(existing_keys)

        for path in validated_paths:
            try:
                ocr_result = self._ocr_engine.extract_text(path, languages=self._settings.ocr_languages)
                key = ocr_document_key(ocr_result)
                if key in seen_keys:
                    skipped.append(
                        {
                            "source_path": str(path),
                            "reason": "already translated in project or duplicate page",
                            "document_key": key,
                        }
                    )
                    continue
                translated = self._translator.translate(
                    ocr_result,
                    source_language_hint=self._settings.source_language_hint,
                )
                translated_key = result_document_key(translated)
                if translated_key in seen_keys:
                    skipped.append(
                        {
                            "source_path": str(path),
                            "reason": "already translated in project or duplicate page",
                            "document_key": translated_key,
                        }
                    )
                    continue
                seen_keys.add(translated_key)
                results.append(translated)
            except (RuntimeError, OSError, ValueError) as exc:
                errors.append({"source_path": str(path), "error": str(exc)})

        pagination_notes = infer_missing_page_numbers(results, existing_results=existing_results)
        results, inferred_skips = self._dedupe_after_page_inference(results, seen_keys=existing_keys)
        skipped.extend(inferred_skips)

        if not results:
            if append and skipped:
                output_files = self._exporter.export(
                    [],
                    output_dir=self._settings.output_dir,
                    bundle_name=effective_bundle_name,
                    append=True,
                    existing_results=existing_results,
                )
                return {
                    "bundle_name": effective_bundle_name,
                    "processed_files": 0,
                    "failed_files": len(errors),
                    "skipped_files": len(skipped),
                    "source_files": [str(path) for path in validated_paths],
                    "errors": errors,
                    "skipped": skipped,
                    "pagination_notes": pagination_notes,
                    "output_files": output_files,
                }
            detail = "; ".join(f"{item['source_path']}: {item['error']}" for item in errors) or "no files were processed"
            raise RuntimeError(f"image translation failed: {detail}")

        output_files = self._exporter.export(
            results,
            output_dir=self._settings.output_dir,
            bundle_name=effective_bundle_name,
            append=append,
            existing_results=existing_results if append else None,
        )
        return {
            "bundle_name": effective_bundle_name,
            "processed_files": len(results),
            "failed_files": len(errors),
            "skipped_files": len(skipped),
            "source_files": [str(path) for path in validated_paths],
            "errors": errors,
            "skipped": skipped,
            "pagination_notes": pagination_notes,
            "output_files": output_files,
        }

    def _default_bundle_name(self, paths: list[Path]) -> str:
        if len(paths) == 1:
            return paths[0].stem
        return f"translation_batch_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    def _load_existing_results(self, bundle_name: str) -> list[TranslationResult]:
        return self._exporter.load_project_results(
            output_dir=self._settings.output_dir,
            bundle_name=bundle_name,
        )

    def _dedupe_after_page_inference(
        self,
        results: list[TranslationResult],
        *,
        seen_keys: set[str],
    ) -> tuple[list[TranslationResult], list[dict[str, str]]]:
        deduped: list[TranslationResult] = []
        skipped: list[dict[str, str]] = []
        seen = set(seen_keys)
        for result in results:
            key = result_document_key(result)
            if key in seen:
                skipped.append(
                    {
                        "source_path": result.source_path,
                        "reason": "duplicate page after page-number inference",
                        "document_key": key,
                    }
                )
                continue
            seen.add(key)
            deduped.append(result)
        return deduped, skipped
