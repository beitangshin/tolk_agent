from __future__ import annotations

import argparse
import json
import sys

from .agent import ImageTranslationAgent
from .config import load_settings
from .exporter import Exporter
from .ocr import TesseractOcrEngine
from .translator import DeepSeekTranslator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OCR and translate local image files.")
    parser.add_argument("images", nargs="+", help="One or more local image paths.")
    parser.add_argument("--bundle-name", default=None, help="Optional output bundle name.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings()
    if not settings.deepseek_api_key:
        print("TOLK_AGENT_DEEPSEEK_API_KEY is required", file=sys.stderr)
        return 2

    agent = ImageTranslationAgent(
        settings=settings,
        ocr_engine=TesseractOcrEngine(settings.tesseract_command),
        translator=DeepSeekTranslator(
            api_key=settings.deepseek_api_key,
            model=settings.deepseek_model,
            base_url=settings.deepseek_base_url,
        ),
        exporter=Exporter(),
    )
    result = agent.process(args.images, bundle_name=args.bundle_name)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
