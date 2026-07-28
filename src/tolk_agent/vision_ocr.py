from __future__ import annotations

import base64
import json
import mimetypes
import time
import urllib.error
import urllib.request
from pathlib import Path

from .page_order import extract_page_number_from_text
from .types import OcrResult
from .utils import repair_utf8_mojibake

VISION_OCR_SYSTEM_PROMPT = """You are a careful OCR transcription assistant.

Your task:
1. Read the image directly and transcribe all visible source text.
2. The source language is usually Swedish.
3. Preserve paragraph order, headings, and meaningful line breaks.
4. Correct obvious perspective/photo artifacts, but do not invent missing text.
5. Ignore desks, page edges, shadows, and non-text visual noise.
6. If a word is unreadable, write [unclear].
7. Return strict JSON only with keys:
   detected_language
   extracted_text
   page_number
   confidence_notes

The page_number value must be the visible printed page number if one is present.
Return null if it is not visible. Do not use filenames, chapter numbers, table of
contents entries, or section counts as page numbers.
"""


class OpenAICompatibleVisionOcrEngine:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        timeout_sec: int = 120,
        max_retries: int = 2,
        detail: str = "high",
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout_sec = timeout_sec
        self._max_retries = max_retries
        self._detail = detail

    def extract_text(self, image_path: Path, *, languages: str) -> OcrResult:
        payload = self._build_payload(image_path, languages=languages)
        response = self._post_json("/chat/completions", payload)
        content = self._extract_content(response)
        data = self._parse_json(content)

        text = repair_utf8_mojibake(str(data.get("extracted_text", ""))).strip()
        if not text:
            raise RuntimeError(f"vision OCR returned no text for {image_path.name}")

        detected_language = repair_utf8_mojibake(str(data.get("detected_language", ""))).strip()
        confidence_notes = repair_utf8_mojibake(str(data.get("confidence_notes", ""))).strip()
        page_number = self._parse_page_number(data.get("page_number")) or extract_page_number_from_text(text)
        image_width, image_height = self._image_size(image_path)
        return OcrResult(
            source_path=str(image_path),
            extracted_text=text,
            detected_language=detected_language or self._language_hint(languages),
            confidence_notes=confidence_notes or f"Vision OCR completed with model {self._model}.",
            page_number=page_number,
            page_number_source="visible" if page_number is not None else "",
            image_width=image_width,
            image_height=image_height,
            regions=[],
        )

    def _build_payload(self, image_path: Path, *, languages: str) -> dict[str, object]:
        return {
            "model": self._model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": VISION_OCR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Expected OCR languages: {languages}\n"
                                f"Source file: {image_path.name}\n"
                                "Transcribe the page text faithfully. Return JSON only."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": self._data_url(image_path),
                                "detail": self._detail,
                            },
                        },
                    ],
                },
            ],
        }

    def _data_url(self, image_path: Path) -> str:
        mime_type = mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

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
                last_error = RuntimeError(f"Vision OCR API HTTP {exc.code}: {error_body or exc.reason}")
                if retryable and attempt < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise last_error from exc
            except urllib.error.URLError as exc:
                last_error = RuntimeError(f"Vision OCR API request failed: {exc.reason}")
                if attempt < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise last_error from exc
        raise last_error or RuntimeError("Vision OCR API request failed")

    def _extract_content(self, response: dict[str, object]) -> str:
        try:
            return str(response["choices"][0]["message"]["content"]).strip()  # type: ignore[index]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Vision OCR response did not contain message content") from exc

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

    def _language_hint(self, languages: str) -> str:
        if "swe" in languages or "sv" in languages:
            return "sv"
        return languages.split("+", maxsplit=1)[0] or ""

    def _parse_page_number(self, value: object) -> int | None:
        try:
            parsed = int(str(value))
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    def _image_size(self, image_path: Path) -> tuple[int | None, int | None]:
        try:
            from PIL import Image, ImageOps
        except ImportError:
            return (None, None)
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            return image.size
