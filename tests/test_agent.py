from pathlib import Path

from tolk_agent.agent import ImageTranslationAgent
from tolk_agent.config import Settings
from tolk_agent.exporter import Exporter
from tolk_agent.types import OcrResult, TranslationResult


class FakeOcrEngine:
    def extract_text(self, image_path: Path, *, languages: str) -> OcrResult:
        return OcrResult(
            source_path=str(image_path),
            extracted_text="Hej världen",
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


def test_agent_processes_single_image_and_exports_files(tmp_path: Path) -> None:
    image_path = tmp_path / "notice.png"
    image_path.write_bytes(b"fake image")
    settings = Settings(
        deepseek_api_key="test",
        deepseek_base_url="https://api.deepseek.com",
        deepseek_model="deepseek-chat",
        output_dir=tmp_path / "output",
        tesseract_command="tesseract",
        ocr_languages="swe+eng",
        source_language_hint="sv",
    )
    agent = ImageTranslationAgent(
        settings=settings,
        ocr_engine=FakeOcrEngine(),
        translator=FakeTranslator(),
        exporter=Exporter(),
    )

    result = agent.process([str(image_path)], bundle_name="notice_bundle")

    assert result["processed_files"] == 1
    assert (tmp_path / "output" / "notice_bundle.md").exists()
    assert (tmp_path / "output" / "notice_bundle.json").exists()
