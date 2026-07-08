from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .agent import ImageTranslationAgent
from .config import Settings, load_settings
from .exporter import Exporter
from .ocr import OcrEngine
from .ocr import TesseractOcrEngine
from .paddle_ocr import PaddleOcrEngine
from .translator import DeepSeekTranslator
from .vision_ocr import OpenAICompatibleVisionOcrEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OCR and translate local image files.")
    parser.add_argument("images", nargs="+", help="One or more local image paths.")
    parser.add_argument("--bundle-name", default=None, help="Optional output bundle name.")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Merge into an existing project, skip already translated pages, and keep page order.",
    )
    parser.add_argument("--output-dir", default=None, help="Override output directory for exported files.")
    parser.add_argument(
        "--ocr-backend",
        choices=("tesseract", "paddle", "vision"),
        default=None,
        help="OCR backend to use.",
    )
    parser.add_argument("--ocr-languages", default=None, help="Override OCR language pack list, for example swe+eng.")
    parser.add_argument("--ocr-psm-modes", default=None, help="Comma-separated Tesseract PSM modes, for example 3,4,6.")
    parser.add_argument("--no-ocr-preprocess", action="store_true", help="Disable OCR image preprocessing.")
    parser.add_argument("--source-language-hint", default=None, help="Expected source language hint, default is sv.")
    parser.add_argument("--tesseract-command", default=None, help="Override tesseract executable path.")
    parser.add_argument("--paddle-no-auto-crop", action="store_true", help="Disable PaddleOCR page auto-crop.")
    parser.add_argument(
        "--paddle-no-doc-orientation",
        action="store_true",
        help="Disable PaddleOCR document orientation correction.",
    )
    parser.add_argument(
        "--paddle-no-doc-unwarping",
        action="store_true",
        help="Disable PaddleOCR document unwarping.",
    )
    parser.add_argument(
        "--paddle-no-textline-orientation",
        action="store_true",
        help="Disable PaddleOCR text line orientation correction.",
    )
    parser.add_argument(
        "--paddle-crop-padding",
        type=float,
        default=None,
        help="PaddleOCR page crop padding ratio, default is 0.02.",
    )
    parser.add_argument("--vision-model", default=None, help="Vision OCR model name.")
    parser.add_argument("--vision-base-url", default=None, help="Vision OCR OpenAI-compatible API base URL.")
    parser.add_argument("--vision-api-key", default=None, help="Vision OCR API key. Prefer env vars for normal use.")
    parser.add_argument("--deepseek-model", default=None, help="Override DeepSeek model name.")
    parser.add_argument("--deepseek-base-url", default=None, help="Override DeepSeek API base URL.")
    return parser


def resolve_settings(args: argparse.Namespace, base_settings: Settings) -> Settings:
    updates: dict[str, object] = {}
    if args.output_dir:
        updates["output_dir"] = Path(args.output_dir).expanduser().resolve()
    if args.ocr_backend:
        updates["ocr_backend"] = args.ocr_backend
    if args.ocr_languages:
        updates["ocr_languages"] = args.ocr_languages
    if args.ocr_psm_modes:
        updates["ocr_psm_modes"] = args.ocr_psm_modes
    if args.no_ocr_preprocess:
        updates["ocr_preprocess"] = False
    if args.source_language_hint:
        updates["source_language_hint"] = args.source_language_hint
    if args.tesseract_command:
        updates["tesseract_command"] = args.tesseract_command
    if args.paddle_no_auto_crop:
        updates["paddle_auto_crop"] = False
    if args.paddle_no_doc_orientation:
        updates["paddle_doc_orientation"] = False
    if args.paddle_no_doc_unwarping:
        updates["paddle_doc_unwarping"] = False
    if args.paddle_no_textline_orientation:
        updates["paddle_textline_orientation"] = False
    if args.paddle_crop_padding is not None:
        updates["paddle_crop_padding"] = args.paddle_crop_padding
    if args.vision_model:
        updates["vision_model"] = args.vision_model
    if args.vision_base_url:
        updates["vision_base_url"] = args.vision_base_url
    if args.vision_api_key:
        updates["vision_api_key"] = args.vision_api_key
    if args.deepseek_model:
        updates["deepseek_model"] = args.deepseek_model
    if args.deepseek_base_url:
        updates["deepseek_base_url"] = args.deepseek_base_url
    if not updates:
        return base_settings
    return replace(base_settings, **updates)


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = build_parser().parse_args(argv)
    try:
        settings = resolve_settings(args, load_settings())
    except ValueError as exc:
        print(f"invalid configuration: {exc}", file=sys.stderr)
        return 2
    if not settings.deepseek_api_key:
        print("TOLK_AGENT_DEEPSEEK_API_KEY is required", file=sys.stderr)
        return 2
    try:
        ocr_engine = build_ocr_engine(settings)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    agent = ImageTranslationAgent(
        settings=settings,
        ocr_engine=ocr_engine,
        translator=DeepSeekTranslator(
            api_key=settings.deepseek_api_key,
            model=settings.deepseek_model,
            base_url=settings.deepseek_base_url,
            timeout_sec=settings.deepseek_timeout_sec,
            max_retries=settings.deepseek_max_retries,
        ),
        exporter=Exporter(),
    )
    try:
        result = agent.process(args.images, bundle_name=args.bundle_name, append=args.append)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get("failed_files") else 0


def build_ocr_engine(settings: Settings) -> OcrEngine:
    ocr_backend = settings.ocr_backend.lower()
    if ocr_backend == "tesseract":
        return TesseractOcrEngine(
            settings.tesseract_command,
            psm_modes=settings.ocr_psm_modes,
            preprocess=settings.ocr_preprocess,
        )
    if ocr_backend == "paddle":
        return PaddleOcrEngine(
            auto_crop=settings.paddle_auto_crop,
            doc_orientation=settings.paddle_doc_orientation,
            doc_unwarping=settings.paddle_doc_unwarping,
            textline_orientation=settings.paddle_textline_orientation,
            crop_padding=settings.paddle_crop_padding,
        )
    if ocr_backend == "vision":
        if not settings.vision_api_key:
            raise ValueError("TOLK_AGENT_VISION_API_KEY is required when --ocr-backend vision")
        if not settings.vision_base_url:
            raise ValueError("TOLK_AGENT_VISION_BASE_URL is required when --ocr-backend vision")
        if not settings.vision_model:
            raise ValueError("TOLK_AGENT_VISION_MODEL is required when --ocr-backend vision")
        return OpenAICompatibleVisionOcrEngine(
            api_key=settings.vision_api_key,
            model=settings.vision_model,
            base_url=settings.vision_base_url,
            timeout_sec=settings.vision_timeout_sec,
            max_retries=settings.vision_max_retries,
        )
    raise ValueError(f"unsupported OCR backend: {settings.ocr_backend}")


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            continue


if __name__ == "__main__":
    raise SystemExit(main())
