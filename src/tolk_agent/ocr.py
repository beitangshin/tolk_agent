from __future__ import annotations

import csv
import io
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

from .page_order import extract_page_number_from_text
from .types import OcrRegion, OcrResult
from .utils import repair_utf8_mojibake


class OcrEngine(Protocol):
    def extract_text(self, image_path: Path, *, languages: str) -> OcrResult:
        ...


@dataclass(frozen=True, slots=True)
class _OcrImage:
    path: Path
    label: str
    original_size: tuple[int, int]


@dataclass(frozen=True, slots=True)
class _OcrCandidate:
    text: str
    mean_confidence: float | None
    psm: int
    image_label: str
    regions: list[OcrRegion] | None = None
    image_width: int | None = None
    image_height: int | None = None


class TesseractOcrEngine:
    def __init__(
        self,
        command: str = "tesseract",
        *,
        psm_modes: str | Iterable[int] | None = None,
        preprocess: bool = True,
    ) -> None:
        self._command = command
        self._psm_modes = self._parse_psm_modes(psm_modes)
        self._preprocess = preprocess

    def extract_text(self, image_path: Path, *, languages: str) -> OcrResult:
        if not self._command_exists():
            raise RuntimeError(f"tesseract command not found: {self._command}")

        errors: list[str] = []
        candidates: list[_OcrCandidate] = []
        with tempfile.TemporaryDirectory(prefix="tolk_agent_ocr_") as temp_dir:
            original_size = self._image_size(image_path)
            ocr_images = [_OcrImage(image_path, "original", original_size)]
            preprocessed = self._preprocess_image(image_path, Path(temp_dir))
            if preprocessed is not None:
                ocr_images.insert(0, _OcrImage(preprocessed, "preprocessed", original_size))

            for ocr_image in ocr_images:
                stop_early = False
                for psm in self._psm_modes:
                    try:
                        candidate = self._extract_candidate(ocr_image, languages=languages, psm=psm)
                    except RuntimeError as exc:
                        errors.append(f"{ocr_image.label}/psm {psm}: {exc}")
                        continue
                    candidates.append(candidate)
                    if self._is_high_confidence(candidate):
                        stop_early = True
                        break
                if stop_early:
                    break

        if not candidates:
            detail = "; ".join(errors) or f"no text extracted from {image_path.name}"
            raise RuntimeError(detail)

        best = self._select_best_candidate(candidates)
        text = best.text.strip()
        page_number = extract_page_number_from_text(text)

        detected_language = "sv" if "swe" in languages else (languages.split("+", maxsplit=1)[0] or "")
        return OcrResult(
            source_path=str(image_path),
            extracted_text=text,
            detected_language=detected_language,
            confidence_notes=self._format_confidence_notes(best, candidate_count=len(candidates)),
            page_number=page_number,
            page_number_source="visible" if page_number is not None else "",
            image_width=best.image_width,
            image_height=best.image_height,
            regions=best.regions or [],
        )

    def _decode_output(self, raw: bytes) -> str:
        for encoding in ("utf-8", "utf-8-sig", "cp1252", "gb18030"):
            try:
                return repair_utf8_mojibake(raw.decode(encoding))
            except UnicodeDecodeError:
                continue
        return repair_utf8_mojibake(raw.decode("utf-8", errors="replace"))

    def _command_exists(self) -> bool:
        command_path = Path(self._command)
        return command_path.exists() or shutil.which(self._command) is not None

    def _extract_candidate(self, ocr_image: _OcrImage, *, languages: str, psm: int) -> _OcrCandidate:
        completed = subprocess.run(
            [
                self._command,
                str(ocr_image.path),
                "stdout",
                "-l",
                languages,
                "--oem",
                "1",
                "--psm",
                str(psm),
                "tsv",
            ],
            capture_output=True,
            timeout=60,
            check=False,
        )
        stdout = self._decode_output(completed.stdout)
        if completed.returncode != 0:
            stderr = self._decode_output(completed.stderr).strip() or stdout.strip() or "ocr failed"
            raise RuntimeError(stderr)

        text, mean_confidence, regions = self._parse_tsv(stdout)
        if not text:
            raise RuntimeError(f"no text extracted from {ocr_image.path.name}")
        ocr_size = self._image_size(ocr_image.path)
        regions = self._scale_regions(regions, from_size=ocr_size, to_size=ocr_image.original_size)
        return _OcrCandidate(
            text=text,
            mean_confidence=mean_confidence,
            psm=psm,
            image_label=ocr_image.label,
            regions=regions,
            image_width=ocr_image.original_size[0],
            image_height=ocr_image.original_size[1],
        )

    def _is_high_confidence(self, candidate: _OcrCandidate) -> bool:
        return candidate.mean_confidence is not None and candidate.mean_confidence >= 80.0 and len(candidate.text) >= 20

    def _select_best_candidate(self, candidates: list[_OcrCandidate]) -> _OcrCandidate:
        max_length = max(len(candidate.text) for candidate in candidates)
        minimum_length = min(max_length, max(80, round(max_length * 0.45)))
        viable = [candidate for candidate in candidates if len(candidate.text) >= minimum_length]
        return max(
            viable or candidates,
            key=lambda item: (
                item.mean_confidence if item.mean_confidence is not None else -1.0,
                len(item.text),
            ),
        )

    def _parse_tsv(self, tsv_text: str) -> tuple[str, float | None, list[OcrRegion]]:
        rows = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
        lines: list[str] = []
        regions: list[OcrRegion] = []
        current_key: tuple[str, str, str] | None = None
        current_block: tuple[str, str] | None = None
        current_words: list[str] = []
        current_boxes: list[tuple[int, int, int, int]] = []
        current_confidences: list[float] = []
        confidences: list[float] = []

        def flush_current_line() -> None:
            if not current_words:
                return
            line_text = " ".join(current_words)
            lines.append(line_text)
            region_confidence = (
                sum(current_confidences) / len(current_confidences)
                if current_confidences
                else None
            )
            regions.append(
                OcrRegion(
                    id=f"r{len(regions) + 1:03d}",
                    text=line_text,
                    bbox=self._union_boxes(current_boxes),
                    confidence=region_confidence,
                )
            )

        for row in rows:
            if row.get("level") != "5":
                continue

            word = repair_utf8_mojibake((row.get("text") or "").strip())
            if not word:
                continue

            key = (row.get("block_num", ""), row.get("par_num", ""), row.get("line_num", ""))
            block = (key[0], key[1])
            if current_key is not None and key != current_key:
                flush_current_line()
                current_words = []
                current_boxes = []
                current_confidences = []
                if current_block is not None and block != current_block and lines and lines[-1] != "":
                    lines.append("")

            current_key = key
            current_block = block
            current_words.append(word)
            current_boxes.append(self._parse_box(row))

            confidence = self._parse_confidence(row.get("conf", ""))
            if confidence is not None:
                confidences.append(confidence)
                current_confidences.append(confidence)

        flush_current_line()

        mean_confidence = sum(confidences) / len(confidences) if confidences else None
        return "\n".join(lines).strip(), mean_confidence, regions

    def _parse_confidence(self, value: str | None) -> float | None:
        if not value:
            return None
        try:
            confidence = float(value)
        except ValueError:
            return None
        if confidence < 0:
            return None
        return confidence

    def _parse_box(self, row: dict[str, str]) -> tuple[int, int, int, int]:
        return (
            self._parse_positive_int(row.get("left")),
            self._parse_positive_int(row.get("top")),
            self._parse_positive_int(row.get("width")),
            self._parse_positive_int(row.get("height")),
        )

    def _parse_positive_int(self, value: str | None) -> int:
        try:
            return max(0, round(float(value or "0")))
        except ValueError:
            return 0

    def _union_boxes(self, boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
        valid_boxes = [box for box in boxes if box[2] > 0 and box[3] > 0]
        if not valid_boxes:
            return (0, 0, 0, 0)
        left = min(box[0] for box in valid_boxes)
        top = min(box[1] for box in valid_boxes)
        right = max(box[0] + box[2] for box in valid_boxes)
        bottom = max(box[1] + box[3] for box in valid_boxes)
        return (left, top, right - left, bottom - top)

    def _scale_regions(
        self,
        regions: list[OcrRegion],
        *,
        from_size: tuple[int, int],
        to_size: tuple[int, int],
    ) -> list[OcrRegion]:
        from_width, from_height = from_size
        to_width, to_height = to_size
        if from_width <= 0 or from_height <= 0:
            return regions
        scale_x = to_width / from_width
        scale_y = to_height / from_height
        scaled: list[OcrRegion] = []
        for region in regions:
            x, y, width, height = region.bbox
            scaled.append(
                OcrRegion(
                    id=region.id,
                    text=region.text,
                    bbox=(
                        max(0, round(x * scale_x)),
                        max(0, round(y * scale_y)),
                        max(0, round(width * scale_x)),
                        max(0, round(height * scale_y)),
                    ),
                    confidence=region.confidence,
                )
            )
        return scaled

    def _image_size(self, image_path: Path) -> tuple[int, int]:
        try:
            from PIL import Image, ImageOps
        except ImportError:
            return (0, 0)
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            return image.size

    def _preprocess_image(self, image_path: Path, temp_dir: Path) -> Path | None:
        if not self._preprocess:
            return None

        try:
            from PIL import Image, ImageFilter, ImageOps
        except ImportError:
            return None

        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            image = image.convert("L")
            image = ImageOps.autocontrast(image)
            width, height = image.size
            scale = max(1.0, min(3.0, 2200 / max(width, 1)))
            if scale > 1.0:
                resampling = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
                image = image.resize((round(width * scale), round(height * scale)), resampling)
            image = image.filter(ImageFilter.SHARPEN)
            output_path = temp_dir / f"{image_path.stem}_ocr.png"
            image.save(output_path, dpi=(300, 300))
        return output_path

    def _format_confidence_notes(self, candidate: _OcrCandidate, *, candidate_count: int) -> str:
        if candidate.mean_confidence is None:
            confidence = "unknown"
        else:
            confidence = f"{candidate.mean_confidence:.1f}"
        return (
            "OCR completed with local tesseract "
            f"(image={candidate.image_label}, psm={candidate.psm}, mean_confidence={confidence}, "
            f"candidates={candidate_count})."
        )

    def _parse_psm_modes(self, psm_modes: str | Iterable[int] | None) -> tuple[int, ...]:
        if psm_modes is None:
            return (3, 4, 6)

        if isinstance(psm_modes, str):
            raw_modes: Iterable[str | int] = [
                item.strip() for item in psm_modes.replace("+", ",").split(",") if item.strip()
            ]
        else:
            raw_modes = psm_modes

        parsed: list[int] = []
        for raw_mode in raw_modes:
            try:
                mode = int(raw_mode)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid tesseract PSM mode: {raw_mode}") from exc
            if mode < 1 or mode > 13:
                raise ValueError(f"tesseract PSM mode must be between 1 and 13: {mode}")
            if mode not in parsed:
                parsed.append(mode)

        if not parsed:
            raise ValueError("at least one tesseract PSM mode is required")
        return tuple(parsed)
