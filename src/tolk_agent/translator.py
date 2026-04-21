from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from .prompts import TRANSLATION_SYSTEM_PROMPT
from .types import OcrResult, TranslationResult


class Translator(Protocol):
    def translate(self, ocr_result: OcrResult, *, source_language_hint: str) -> TranslationResult:
        ...


class DeepSeekTranslator:
    def __init__(self, *, api_key: str, model: str, base_url: str, timeout_sec: int = 60) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout_sec = timeout_sec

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
                        "OCR text:\n"
                        f"{ocr_result.extracted_text}"
                    ),
                },
            ],
        }
        response = self._post_json("/chat/completions", payload)
        content = self._extract_content(response)
        data = self._parse_json(content)

        chinese = str(data.get("chinese_translation", "")).strip()
        english = str(data.get("english_translation", "")).strip()
        if not chinese or not english:
            raise RuntimeError("translation response is incomplete")

        return TranslationResult(
            source_path=ocr_result.source_path,
            file_name=Path(ocr_result.source_path).name,
            detected_language=str(data.get("detected_language", "")).strip() or ocr_result.detected_language,
            original_text=str(data.get("original_text", "")).strip() or ocr_result.extracted_text,
            chinese_translation=chinese,
            english_translation=english,
            confidence_notes=str(data.get("confidence_notes", "")).strip() or ocr_result.confidence_notes,
        )

    def _post_json(self, path: str, payload: dict[str, object]) -> dict[str, object]:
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
            raise RuntimeError(f"DeepSeek API HTTP {exc.code}: {error_body or exc.reason}") from exc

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
