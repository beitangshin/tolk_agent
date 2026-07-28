from __future__ import annotations

import os
import sys
import tempfile
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .page_order import extract_page_number_from_text
from .types import OcrRegion, OcrResult
from .utils import repair_utf8_mojibake


@dataclass(frozen=True, slots=True)
class _PreparedImage:
    path: Path
    note: str
    original_size: tuple[int, int]
    crop_box: tuple[int, int, int, int] | None = None


class PaddleOcrEngine:
    def __init__(
        self,
        *,
        auto_crop: bool = True,
        doc_orientation: bool = True,
        doc_unwarping: bool = True,
        textline_orientation: bool = True,
        crop_padding: float = 0.02,
    ) -> None:
        self._auto_crop = auto_crop
        self._doc_orientation = doc_orientation
        self._doc_unwarping = doc_unwarping
        self._textline_orientation = textline_orientation
        self._crop_padding = max(0.0, min(crop_padding, 0.2))
        self._engines: dict[str, Any] = {}

    def extract_text(self, image_path: Path, *, languages: str) -> OcrResult:
        lang = self._paddle_lang(languages)
        with tempfile.TemporaryDirectory(prefix="tolk_agent_paddle_") as temp_dir:
            prepared = self._prepare_image(image_path, Path(temp_dir))
            engine = self._get_engine(lang)
            try:
                raw_results = engine.predict(str(prepared.path))
            except Exception as exc:
                raise RuntimeError(f"PaddleOCR failed for {image_path.name}: {exc}") from exc

        lines, scores, regions = self._extract_lines(raw_results)
        regions = self._map_regions_to_original(regions, prepared)
        if not lines:
            raise RuntimeError(f"PaddleOCR returned no text for {image_path.name}")

        mean_score = sum(scores) / len(scores) if scores else None
        confidence = "unknown" if mean_score is None else f"{mean_score:.3f}"
        text = "\n".join(lines).strip()
        page_number = extract_page_number_from_text(text)
        page_note = "unknown" if page_number is None else str(page_number)
        return OcrResult(
            source_path=str(image_path),
            extracted_text=text,
            detected_language=self._detected_language(lang, languages),
            confidence_notes=(
                "OCR completed with PaddleOCR "
                f"(lang={lang}, mean_score={confidence}, lines={len(lines)}, {prepared.note}, "
                f"doc_unwarping={str(self._doc_unwarping).lower()}, page_number={page_note})."
            ),
            page_number=page_number,
            page_number_source="visible" if page_number is not None else "",
            image_width=prepared.original_size[0],
            image_height=prepared.original_size[1],
            regions=regions,
        )

    def _get_engine(self, lang: str) -> Any:
        if lang not in self._engines:
            configure_bundled_paddle_models()
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise RuntimeError(
                    "PaddleOCR backend requires paddleocr and paddlepaddle. "
                    "Use Python 3.12 and install with: pip install paddlepaddle paddleocr"
                ) from exc
            self._engines[lang] = PaddleOCR(
                lang=lang,
                use_doc_orientation_classify=self._doc_orientation,
                use_doc_unwarping=self._doc_unwarping,
                use_textline_orientation=self._textline_orientation,
            )
        return self._engines[lang]

    def _prepare_image(self, image_path: Path, temp_dir: Path) -> _PreparedImage:
        with Image.open(image_path) as image:
            original_size = ImageOps.exif_transpose(image).size

        if not self._auto_crop:
            return _PreparedImage(image_path, "crop=disabled", original_size)

        crop_box = self._find_page_crop(image_path)
        if crop_box is None:
            return _PreparedImage(image_path, "crop=none", original_size)

        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            cropped = image.crop(crop_box)
            output_path = temp_dir / f"{image_path.stem}_page_crop.jpg"
            if cropped.mode not in {"RGB", "L"}:
                cropped = cropped.convert("RGB")
            cropped.save(output_path, quality=95)

        return _PreparedImage(output_path, f"crop={crop_box}", original_size, crop_box)

    def _find_page_crop(self, image_path: Path) -> tuple[int, int, int, int] | None:
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            original_width, original_height = image.size
            max_side = max(original_width, original_height)
            scale = min(1.0, 700 / max_side)
            if scale < 1.0:
                resampling = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
                small = image.resize((round(original_width * scale), round(original_height * scale)), resampling)
            else:
                small = image

            small_width, small_height = small.size
            pixels = list(small.getdata())

        xs: list[int] = []
        ys: list[int] = []
        for index, (red, green, blue) in enumerate(pixels):
            bright = (red * 299 + green * 587 + blue * 114) / 1000
            chroma = max(red, green, blue) - min(red, green, blue)
            if bright >= 118 and (chroma <= 85 or bright >= 170):
                y, x = divmod(index, small_width)
                xs.append(x)
                ys.append(y)

        if not xs or len(xs) < small_width * small_height * 0.08:
            return None

        left = min(xs)
        top = min(ys)
        right = max(xs) + 1
        bottom = max(ys) + 1

        crop_width = right - left
        crop_height = bottom - top
        if crop_width < small_width * 0.35 or crop_height < small_height * 0.35:
            return None

        pad_x = round(crop_width * self._crop_padding)
        pad_y = round(crop_height * self._crop_padding)
        left = max(0, left - pad_x)
        top = max(0, top - pad_y)
        right = min(small_width, right + pad_x)
        bottom = min(small_height, bottom + pad_y)

        inv_scale = 1 / scale
        return (
            max(0, round(left * inv_scale)),
            max(0, round(top * inv_scale)),
            min(original_width, round(right * inv_scale)),
            min(original_height, round(bottom * inv_scale)),
        )

    def _extract_lines(self, raw_results: object) -> tuple[list[str], list[float], list[OcrRegion]]:
        lines: list[str] = []
        scores: list[float] = []
        regions: list[OcrRegion] = []
        for result in raw_results or []:  # type: ignore[operator]
            if not isinstance(result, dict):
                continue
            rec_texts = result.get("rec_texts", [])
            rec_scores = result.get("rec_scores", [])
            rec_boxes = self._first_present(result, ("rec_boxes", "rec_polys", "dt_polys"))
            if not isinstance(rec_texts, list):
                continue
            for index, raw_text in enumerate(rec_texts):
                text = repair_utf8_mojibake(str(raw_text)).strip()
                if not text:
                    continue
                lines.append(text)
                confidence = None
                try:
                    confidence = float(rec_scores[index])
                    scores.append(confidence)
                except (IndexError, TypeError, ValueError):
                    pass
                bbox = self._coerce_bbox(self._indexed_value(rec_boxes, index))
                if bbox is not None:
                    regions.append(
                        OcrRegion(
                            id=f"r{len(regions) + 1:03d}",
                            text=text,
                            bbox=bbox,
                            confidence=confidence,
                        )
                    )
        return lines, scores, regions

    def _first_present(self, result: dict[str, object], keys: tuple[str, ...]) -> object:
        for key in keys:
            if key in result and result[key] is not None:
                return result[key]
        return None

    def _indexed_value(self, value: object, index: int) -> object:
        if value is None:
            return None
        try:
            return value[index]  # type: ignore[index]
        except (IndexError, KeyError, TypeError):
            return None

    def _coerce_bbox(self, value: object) -> tuple[int, int, int, int] | None:
        if value is None:
            return None
        if hasattr(value, "tolist"):
            value = value.tolist()
        if not isinstance(value, (list, tuple)):
            return None
        if len(value) == 4 and all(not isinstance(item, (list, tuple)) for item in value):
            numbers = [self._float_or_none(item) for item in value]
            if any(item is None for item in numbers):
                return None
            left, top, right, bottom = [float(item) for item in numbers if item is not None]
            return (
                max(0, round(left)),
                max(0, round(top)),
                max(0, round(right - left)),
                max(0, round(bottom - top)),
            )

        points = self._flatten_points(value)
        if not points:
            return None
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        left = min(xs)
        top = min(ys)
        right = max(xs)
        bottom = max(ys)
        return (
            max(0, round(left)),
            max(0, round(top)),
            max(0, round(right - left)),
            max(0, round(bottom - top)),
        )

    def _flatten_points(self, value: object) -> list[tuple[float, float]]:
        if hasattr(value, "tolist"):
            value = value.tolist()
        if not isinstance(value, (list, tuple)):
            return []
        points: list[tuple[float, float]] = []
        for item in value:
            if hasattr(item, "tolist"):
                item = item.tolist()
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                x = self._float_or_none(item[0])
                y = self._float_or_none(item[1])
                if x is not None and y is not None:
                    points.append((x, y))
        return points

    def _float_or_none(self, value: object) -> float | None:
        try:
            return float(str(value))
        except (TypeError, ValueError):
            return None

    def _map_regions_to_original(self, regions: list[OcrRegion], prepared: _PreparedImage) -> list[OcrRegion]:
        if prepared.crop_box is None:
            return regions
        offset_x, offset_y, _, _ = prepared.crop_box
        mapped: list[OcrRegion] = []
        for region in regions:
            x, y, width, height = region.bbox
            mapped.append(
                OcrRegion(
                    id=region.id,
                    text=region.text,
                    bbox=(x + offset_x, y + offset_y, width, height),
                    confidence=region.confidence,
                )
            )
        return mapped

    def _paddle_lang(self, languages: str) -> str:
        normalized = languages.lower().replace("_", "-")
        if "swe" in normalized or "sv" in normalized:
            return "sv"
        if "eng" in normalized or "en" in normalized:
            return "en"
        first = normalized.replace("+", ",").split(",", maxsplit=1)[0].strip()
        return first or "en"

    def _detected_language(self, paddle_lang: str, languages: str) -> str:
        if paddle_lang == "sv":
            return "sv"
        if paddle_lang == "en":
            return "en"
        return languages.split("+", maxsplit=1)[0] or paddle_lang


def configure_bundled_paddle_models() -> None:
    bundle_root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    _configure_bundled_paddle_dlls(bundle_root)
    bundled_cache = bundle_root / ".paddlex"
    if not (bundled_cache / "official_models").exists():
        return
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(bundled_cache)
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    _patch_imported_paddlex_cache_paths(bundled_cache)
    _patch_frozen_paddlex_dependency_checks()


def _configure_bundled_paddle_dlls(bundle_root: Path) -> None:
    paddle_libs = bundle_root / "paddle" / "libs"
    if not paddle_libs.exists():
        return
    os.environ["PATH"] = f"{paddle_libs}{os.pathsep}{os.environ.get('PATH', '')}"
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(paddle_libs))
        except OSError:
            pass


def _patch_imported_paddlex_cache_paths(bundled_cache: Path) -> None:
    cache_module = sys.modules.get("paddlex.utils.cache")
    if cache_module is not None:
        cache_module.CACHE_DIR = str(bundled_cache)
        cache_module.FUNC_CACHE_DIR = str(bundled_cache / "func_ret")
        cache_module.FILE_LOCK_DIR = str(bundled_cache / "locks")
        cache_module.TEMP_DIR = str(bundled_cache / "temp")

    official_models_module = sys.modules.get("paddlex.inference.utils.official_models")
    if official_models_module is not None and hasattr(official_models_module, "official_models"):
        official_models_module.official_models._save_dir = bundled_cache / "official_models"


def _patch_frozen_paddlex_dependency_checks() -> None:
    if not getattr(sys, "frozen", False):
        return
    try:
        from paddlex.utils import deps
    except Exception:
        return

    original_is_dep_available = deps.is_dep_available
    module_names = {
        "imagesize": "imagesize",
        "opencv-contrib-python": "cv2",
        "pyclipper": "pyclipper",
        "pypdfium2": "pypdfium2",
        "python-bidi": "bidi",
        "shapely": "shapely",
    }

    def is_dep_available(dep: str, /, check_version: bool = False) -> bool:
        module_name = module_names.get(dep)
        if module_name is not None:
            return importlib.util.find_spec(module_name) is not None
        return original_is_dep_available(dep, check_version=check_version)

    deps.is_dep_available = is_dep_available
    try:
        deps.is_extra_available.cache_clear()
    except AttributeError:
        pass
