from pathlib import Path

from tolk_agent.agent import ImageTranslationAgent
from tolk_agent.config import Settings
from tolk_agent.exporter import Exporter
from tolk_agent.types import OcrResult, TranslationResult


class FakeOcrEngine:
    def extract_text(self, image_path: Path, *, languages: str) -> OcrResult:
        if image_path.name == "broken.png":
            raise RuntimeError("no text extracted from broken.png")
        if image_path.name == "corrupt.png":
            raise OSError("cannot identify image file")
        return OcrResult(
            source_path=str(image_path),
            extracted_text="Hej varlden",
            detected_language="sv",
            confidence_notes="clear",
        )


class FakeTranslator:
    def translate(self, ocr_result: OcrResult, *, source_language_hint: str) -> TranslationResult:
        return TranslationResult(
            source_path=ocr_result.source_path,
            file_name=Path(ocr_result.source_path).name,
            detected_language=source_language_hint,
            original_text=ocr_result.extracted_text,
            chinese_translation="你好，世界",
            english_translation="Hello, world",
            confidence_notes=ocr_result.confidence_notes,
        )


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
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


def test_agent_processes_single_image_and_exports_files(tmp_path: Path) -> None:
    image_path = tmp_path / "notice.png"
    image_path.write_bytes(b"fake image")
    agent = ImageTranslationAgent(
        settings=make_settings(tmp_path),
        ocr_engine=FakeOcrEngine(),
        translator=FakeTranslator(),
        exporter=Exporter(),
    )

    result = agent.process([str(image_path)], bundle_name="notice_bundle")

    assert result["processed_files"] == 1
    assert result["failed_files"] == 0
    assert (tmp_path / "output" / "notice_bundle" / "notice_bundle.md").exists()
    assert (tmp_path / "output" / "notice_bundle" / "notice_bundle.json").exists()


def test_agent_continues_batch_when_one_image_fails(tmp_path: Path) -> None:
    image_ok = tmp_path / "notice.png"
    image_bad = tmp_path / "broken.png"
    image_ok.write_bytes(b"fake image")
    image_bad.write_bytes(b"fake image")
    agent = ImageTranslationAgent(
        settings=make_settings(tmp_path),
        ocr_engine=FakeOcrEngine(),
        translator=FakeTranslator(),
        exporter=Exporter(),
    )

    result = agent.process([str(image_ok), str(image_bad)], bundle_name="batch_bundle")

    assert result["processed_files"] == 1
    assert result["failed_files"] == 1
    assert result["errors"] == [{"source_path": str(image_bad.resolve()), "error": "no text extracted from broken.png"}]


def test_agent_continues_batch_when_image_raises_os_error(tmp_path: Path) -> None:
    image_ok = tmp_path / "notice.png"
    image_corrupt = tmp_path / "corrupt.png"
    image_ok.write_bytes(b"fake image")
    image_corrupt.write_bytes(b"fake image")
    agent = ImageTranslationAgent(
        settings=make_settings(tmp_path),
        ocr_engine=FakeOcrEngine(),
        translator=FakeTranslator(),
        exporter=Exporter(),
    )

    result = agent.process([str(image_ok), str(image_corrupt)], bundle_name="batch_bundle")

    assert result["processed_files"] == 1
    assert result["failed_files"] == 1
    assert result["errors"][0]["source_path"] == str(image_corrupt.resolve())
