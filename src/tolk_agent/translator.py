from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from .page_order import content_fingerprint
from .prompts import TRANSLATION_SYSTEM_PROMPT
from .types import OcrRegion, OcrResult, TranslationRegion, TranslationResult
from .utils import repair_utf8_mojibake


class Translator(Protocol):
    def translate(self, ocr_result: OcrResult, *, source_language_hint: str) -> TranslationResult:
        ...


class DeepSeekTranslator:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        timeout_sec: int = 60,
        max_retries: int = 2,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout_sec = timeout_sec
        self._max_retries = max_retries

    def translate(self, ocr_result: OcrResult, *, source_language_hint: str) -> TranslationResult:
        payload = {
            "model": self._model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": TRANSLATION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Expected source language: {source_language_hint}\n"
                        f"Source file: {Path(ocr_result.source_path).name}\n"
                        f"OCR detected page number: {ocr_result.page_number if ocr_result.page_number is not None else 'unknown'}\n"
                        f"OCR notes: {ocr_result.confidence_notes or 'n/a'}\n"
                        "OCR layout regions JSON:\n"
                        f"{json.dumps(self._serialize_regions(ocr_result.regions or []), ensure_ascii=False)}\n"
                        "OCR text:\n"
                        f"{ocr_result.extracted_text}"
                    ),
                },
            ],
        }
        response = self._post_json("/chat/completions", payload)
        content = self._extract_content(response)
        data = self._parse_json(content)

        chinese = repair_utf8_mojibake(str(data.get("chinese_translation", ""))).strip()
        english = repair_utf8_mojibake(str(data.get("english_translation", ""))).strip()
        confidence_notes = self._merge_confidence_notes(
            repair_utf8_mojibake(str(data.get("confidence_notes", ""))).strip(),
            ocr_result.confidence_notes,
        )
        page_number = self._select_page_number(data.get("page_number"), ocr_result)
        translation_regions = self._parse_translation_regions(data.get("translation_blocks"), ocr_result)
        if not chinese or not english:
            raise RuntimeError("translation response is incomplete")

        return TranslationResult(
            source_path=ocr_result.source_path,
            file_name=Path(ocr_result.source_path).name,
            detected_language=repair_utf8_mojibake(str(data.get("detected_language", ""))).strip()
            or ocr_result.detected_language,
            original_text=repair_utf8_mojibake(str(data.get("original_text", ""))).strip()
            or ocr_result.extracted_text,
            chinese_translation=chinese,
            english_translation=english,
            confidence_notes=confidence_notes,
            page_number=page_number,
            page_number_source=ocr_result.page_number_source if page_number is not None else "",
            source_fingerprint=content_fingerprint(ocr_result.extracted_text),
            image_width=ocr_result.image_width,
            image_height=ocr_result.image_height,
            translation_regions=translation_regions,
            layout_notes=self._layout_notes(ocr_result, translation_regions),
        )

    def _merge_confidence_notes(self, translation_notes: str, ocr_notes: str) -> str:
        if translation_notes and ocr_notes:
            return f"{translation_notes} OCR: {ocr_notes}"
        return translation_notes or ocr_notes

    def _select_page_number(self, model_value: object, ocr_result: OcrResult) -> int | None:
        # model_value is intentionally unused: OCR's page number is authoritative (see tests/test_translator.py).
        return ocr_result.page_number

    def _post_json(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        last_error: RuntimeError | None = None
        for attempt in range(self._max_retries + 1):
            request = urllib.request.Request(
                url=f"{self._base_url}{path}",
                method="POST",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self._timeout_sec) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace").strip()
                retryable = exc.code >= 500
                last_error = RuntimeError(f"DeepSeek API HTTP {exc.code}: {error_body or exc.reason}")
                if retryable and attempt < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise last_error from exc
            except urllib.error.URLError as exc:
                last_error = RuntimeError(f"DeepSeek API request failed: {exc.reason}")
                if attempt < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise last_error from exc
        raise last_error or RuntimeError("DeepSeek API request failed")

    def _extract_content(self, response: dict[str, object]) -> str:
        try:
            return str(response["choices"][0]["message"]["content"]).strip()  # type: ignore[index]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("DeepSeek response did not contain message content") from exc

    def _parse_json(self, content: str) -> dict[str, object]:
        stripped = content.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end != -1 and end >= start:
            stripped = stripped[start : end + 1]
        return json.loads(stripped)

    def _serialize_regions(self, regions: list[OcrRegion]) -> list[dict[str, object]]:
        return [
            {
                "id": region.id,
                "text": region.text,
                "bbox": list(region.bbox),
                "confidence": region.confidence,
            }
            for region in regions
            if region.text.strip()
        ]

    def _parse_translation_regions(
        self,
        raw_blocks: object,
        ocr_result: OcrResult,
    ) -> list[TranslationRegion]:
        ocr_regions = ocr_result.regions or []
        if not isinstance(raw_blocks, list) or not ocr_regions:
            return []

        by_id = {region.id: region for region in ocr_regions}
        parsed: list[TranslationRegion] = []
        for index, raw_block in enumerate(raw_blocks):
            if not isinstance(raw_block, dict):
                continue
            block_id = repair_utf8_mojibake(str(raw_block.get("id", ""))).strip()
            source_region = by_id.get(block_id)
            if source_region is None and index < len(ocr_regions):
                source_region = ocr_regions[index]
                block_id = source_region.id
            if source_region is None:
                continue

            chinese = self._block_text(raw_block, ("chinese_translation", "chinese", "zh"))
            english = self._block_text(raw_block, ("english_translation", "english", "en"))
            if not chinese and not english:
                continue
            parsed.append(
                TranslationRegion(
                    id=block_id,
                    original_text=self._block_text(raw_block, ("original_text", "source_text", "text"))
                    or source_region.text,
                    chinese_translation=chinese,
                    english_translation=english,
                    bbox=source_region.bbox,
                    confidence=source_region.confidence,
                )
            )
        return parsed

    def _block_text(self, block: dict[str, object], keys: tuple[str, ...]) -> str:
        for key in keys:
            value = repair_utf8_mojibake(str(block.get(key, ""))).strip()
            if value:
                return value
        return ""

    def _layout_notes(self, ocr_result: OcrResult, translation_regions: list[TranslationRegion]) -> str:
        if translation_regions:
            return f"Reader PDF can typeset {len(translation_regions)} translated OCR text blocks."
        if ocr_result.regions:
            return "OCR returned layout regions, but the translation response did not include matching block translations."
        return "No OCR layout regions were available; reader PDF uses the full-page translation text."
