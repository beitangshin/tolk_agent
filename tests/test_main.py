from pathlib import Path

from tolk_agent.config import Settings
import pytest

from tolk_agent.main import build_ocr_engine, build_parser, main, resolve_settings
from tolk_agent.paddle_ocr import PaddleOcrEngine
from tolk_agent.vision_ocr import OpenAICompatibleVisionOcrEngine


def test_main_parser_accepts_multiple_images() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "a.png",
            "b.jpg",
            "--bundle-name",
            "batch",
            "--append",
            "--output-dir",
            "exports",
            "--ocr-backend",
            "vision",
            "--ocr-languages",
            "eng",
            "--ocr-psm-modes",
            "6",
            "--no-ocr-preprocess",
            "--vision-model",
            "vision-model",
            "--vision-base-url",
            "https://vision.example/v1",
            "--paddle-no-doc-unwarping",
            "--paddle-crop-padding",
            "0.05",
        ]
    )

    assert args.images == ["a.png", "b.jpg"]
    assert args.bundle_name == "batch"
    assert args.append is True
    assert args.output_dir == "exports"
    assert args.ocr_backend == "vision"
    assert args.ocr_languages == "eng"
    assert args.ocr_psm_modes == "6"
    assert args.no_ocr_preprocess is True
    assert args.vision_model == "vision-model"
    assert args.vision_base_url == "https://vision.example/v1"
    assert args.paddle_no_doc_unwarping is True
    assert args.paddle_crop_padding == 0.05


def test_resolve_settings_applies_cli_overrides(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "a.png",
            "--output-dir",
            str(tmp_path / "exports"),
            "--source-language-hint",
            "en",
        ]
    )
    settings = Settings(
        deepseek_api_key="test",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_model="deepseek-chat",
        deepseek_timeout_sec=60,
        deepseek_max_retries=2,
        output_dir=tmp_path / "output",
        tesseract_command="tesseract",
        ocr_languages="swe+eng",
        ocr_psm_modes="3,4,6",
        ocr_preprocess=True,
        source_language_hint="sv",
    )

    resolved = resolve_settings(args, settings)

    assert resolved.output_dir == (tmp_path / "exports").resolve()
    assert resolved.source_language_hint == "en"


def test_resolve_settings_applies_ocr_overrides(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "a.png",
            "--ocr-psm-modes",
            "6,11",
            "--no-ocr-preprocess",
            "--paddle-no-auto-crop",
            "--paddle-no-textline-orientation",
        ]
    )
    settings = Settings(
        deepseek_api_key="test",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_model="deepseek-chat",
        deepseek_timeout_sec=60,
        deepseek_max_retries=2,
        output_dir=tmp_path / "output",
        tesseract_command="tesseract",
        ocr_languages="swe+eng",
        ocr_psm_modes="3,4,6",
        ocr_preprocess=True,
        source_language_hint="sv",
    )

    resolved = resolve_settings(args, settings)

    assert resolved.ocr_psm_modes == "6,11"
    assert resolved.ocr_preprocess is False
    assert resolved.paddle_auto_crop is False
    assert resolved.paddle_textline_orientation is False


def test_build_ocr_engine_accepts_paddle_settings(tmp_path: Path) -> None:
    settings = Settings(
        deepseek_api_key="test",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_model="deepseek-chat",
        deepseek_timeout_sec=60,
        deepseek_max_retries=2,
        output_dir=tmp_path / "output",
        tesseract_command="tesseract",
        ocr_languages="swe+eng",
        ocr_psm_modes="3,4,6",
        ocr_preprocess=True,
        source_language_hint="sv",
        ocr_backend="paddle",
    )

    assert isinstance(build_ocr_engine(settings), PaddleOcrEngine)


def test_build_ocr_engine_rejects_incomplete_vision_settings(tmp_path: Path) -> None:
    settings = Settings(
        deepseek_api_key="test",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_model="deepseek-chat",
        deepseek_timeout_sec=60,
        deepseek_max_retries=2,
        output_dir=tmp_path / "output",
        tesseract_command="tesseract",
        ocr_languages="swe+eng",
        ocr_psm_modes="3,4,6",
        ocr_preprocess=True,
        source_language_hint="sv",
        ocr_backend="vision",
        vision_api_key="vision-key",
    )

    with pytest.raises(ValueError, match="TOLK_AGENT_VISION_BASE_URL"):
        build_ocr_engine(settings)


def test_build_ocr_engine_accepts_vision_settings(tmp_path: Path) -> None:
    settings = Settings(
        deepseek_api_key="test",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_model="deepseek-chat",
        deepseek_timeout_sec=60,
        deepseek_max_retries=2,
        output_dir=tmp_path / "output",
        tesseract_command="tesseract",
        ocr_languages="swe+eng",
        ocr_psm_modes="3,4,6",
        ocr_preprocess=True,
        source_language_hint="sv",
        ocr_backend="vision",
        vision_api_key="vision-key",
        vision_base_url="https://vision.example/v1",
        vision_model="vision-model",
    )

    assert isinstance(build_ocr_engine(settings), OpenAICompatibleVisionOcrEngine)


def test_main_returns_nonzero_exit_code_when_files_failed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TOLK_AGENT_DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("TOLK_AGENT_OUTPUT_DIR", str(tmp_path))

    class _StubAgent:
        def __init__(self, **_kwargs) -> None:
            pass

        def process(self, images, *, bundle_name=None, append=False) -> dict:
            return {
                "bundle_name": "batch",
                "processed_files": 1,
                "failed_files": 1,
                "skipped_files": 0,
                "source_files": images,
                "errors": [{"source_path": "bad.png", "error": "boom"}],
                "skipped": [],
                "pagination_notes": [],
                "output_files": {},
            }

    monkeypatch.setattr("tolk_agent.main.ImageTranslationAgent", _StubAgent)

    assert main(["a.png"]) == 1


def test_main_returns_zero_exit_code_when_nothing_failed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TOLK_AGENT_DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("TOLK_AGENT_OUTPUT_DIR", str(tmp_path))

    class _StubAgent:
        def __init__(self, **_kwargs) -> None:
            pass

        def process(self, images, *, bundle_name=None, append=False) -> dict:
            return {
                "bundle_name": "batch",
                "processed_files": 1,
                "failed_files": 0,
                "skipped_files": 0,
                "source_files": images,
                "errors": [],
                "skipped": [],
                "pagination_notes": [],
                "output_files": {},
            }

    monkeypatch.setattr("tolk_agent.main.ImageTranslationAgent", _StubAgent)

    assert main(["a.png"]) == 0
