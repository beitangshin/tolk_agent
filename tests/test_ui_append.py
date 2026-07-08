import json
from pathlib import Path

from tolk_agent.agent import ImageTranslationAgent
from tolk_agent.config import Settings
from tolk_agent.exporter import Exporter
from tolk_agent.types import OcrResult, TranslationResult


class FakeOcrEngine:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def extract_text(self, image_path: Path, *, languages: str) -> OcrResult:
        self.calls.append(image_path.name)
        pages = {"scan_a.jpg": 20, "scan_b.jpg": 22}
        page_number = pages.get(image_path.name)
        return OcrResult(
            source_path=str(image_path),
            extracted_text=f"Text from {image_path.name}",
            detected_language="sv",
            confidence_notes="clear",
            page_number=page_number,
        )


class FakeTranslator:
    def translate(self, ocr_result: OcrResult, *, source_language_hint: str) -> TranslationResult:
        return TranslationResult(
            source_path=ocr_result.source_path,
            file_name=Path(ocr_result.source_path).name,
            detected_language=source_language_hint,
            original_text=ocr_result.extracted_text,
            chinese_translation=f"CN {Path(ocr_result.source_path).name}",
            english_translation=f"EN {Path(ocr_result.source_path).name}",
            confidence_notes=ocr_result.confidence_notes,
            page_number=ocr_result.page_number,
        )


def test_agent_appends_results_to_same_project_file(tmp_path: Path) -> None:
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
    ocr_engine = FakeOcrEngine()
    agent = ImageTranslationAgent(
        settings=settings,
        ocr_engine=ocr_engine,
        translator=FakeTranslator(),
        exporter=Exporter(),
    )
    first = tmp_path / "scan_b.jpg"
    second = tmp_path / "scan_a.jpg"
    first.write_bytes(b"img")
    second.write_bytes(b"img")

    first_result = agent.process([str(first)], bundle_name="project_alpha", append=True)
    second_result = agent.process([str(first), str(second)], bundle_name="project_alpha", append=True)

    assert first_result["output_files"]["total_documents"] == "1"
    assert second_result["processed_files"] == 1
    assert second_result["skipped_files"] == 1
    assert second_result["output_files"]["total_documents"] == "2"
    project_dir = tmp_path / "output" / "project_alpha"
    content = (project_dir / "project_alpha.md").read_text(encoding="utf-8-sig")
    payload = json.loads((project_dir / "project_alpha.json").read_text(encoding="utf-8-sig"))
    assert ocr_engine.calls == ["scan_b.jpg", "scan_a.jpg", "scan_b.jpg"]
    assert [item["page_number"] for item in payload["documents"]] == [20, 22]
    assert [item["file_name"] for item in payload["documents"]] == ["scan_a.jpg", "scan_b.jpg"]
    assert content.index("## File: scan_a.jpg") < content.index("## File: scan_b.jpg")
