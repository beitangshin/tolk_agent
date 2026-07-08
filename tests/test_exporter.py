import json

from PIL import Image

from tolk_agent.exporter import Exporter
from tolk_agent.types import TranslationRegion, TranslationResult


def test_exporter_writes_markdown_and_json(tmp_path) -> None:
    exporter = Exporter()
    result = TranslationResult(
        source_path="/tmp/a.png",
        file_name="a.png",
        detected_language="sv",
        original_text="Hej",
        chinese_translation="你好",
        english_translation="Hello",
        confidence_notes="clear",
    )

    output = exporter.export([result], output_dir=tmp_path, bundle_name="bundle")
    markdown = (tmp_path / "bundle" / "bundle.md").read_text(encoding="utf-8-sig")
    payload = json.loads((tmp_path / "bundle" / "bundle.json").read_text(encoding="utf-8-sig"))

    assert output["project_dir"].endswith("bundle")
    assert output["markdown_path"].endswith("bundle.md")
    assert output["json_path"].endswith("bundle.json")
    assert "Chinese Translation" in markdown
    assert "Translation Bundle: bundle" in markdown
    assert payload["bundle_name"] == "bundle"
    assert payload["document_count"] == 1


def test_exporter_sorts_documents_by_page_number(tmp_path) -> None:
    exporter = Exporter()
    results = [
        _result("scan_d.jpg", page_number=23),
        _result("scan_a.jpg", page_number=20),
        _result("scan_c.jpg", page_number=22),
        _result("scan_b.jpg", page_number=21),
    ]

    output = exporter.export(results, output_dir=tmp_path, bundle_name="book")
    payload = json.loads((tmp_path / "book" / "book.json").read_text(encoding="utf-8-sig"))

    assert output["new_documents"] == "4"
    assert [item["page_number"] for item in payload["documents"]] == [20, 21, 22, 23]
    assert [item["file_name"] for item in payload["documents"]] == ["scan_a.jpg", "scan_b.jpg", "scan_c.jpg", "scan_d.jpg"]


def test_exporter_skips_duplicate_pages_when_appending(tmp_path) -> None:
    exporter = Exporter()
    exporter.export([_result("scan_a.jpg", page_number=22)], output_dir=tmp_path, bundle_name="book", append=True)

    output = exporter.export(
        [_result("scan_b.jpg", page_number=20), _result("scan_c.jpg", page_number=22)],
        output_dir=tmp_path,
        bundle_name="book",
        append=True,
    )
    payload = json.loads((tmp_path / "book" / "book.json").read_text(encoding="utf-8-sig"))

    assert output["new_documents"] == "1"
    assert output["skipped_duplicate_documents"] == "1"
    assert [item["page_number"] for item in payload["documents"]] == [20, 22]


def test_exporter_skips_duplicate_source_fingerprints_when_page_unknown(tmp_path) -> None:
    exporter = Exporter()
    exporter.export(
        [_result("scan_a.jpg", source_fingerprint="abc123")],
        output_dir=tmp_path,
        bundle_name="book",
        append=True,
    )

    output = exporter.export(
        [_result("scan_b.jpg", source_fingerprint="abc123")],
        output_dir=tmp_path,
        bundle_name="book",
        append=True,
    )

    assert output["new_documents"] == "0"
    assert output["skipped_duplicate_documents"] == "1"


def test_exporter_writes_separate_reader_translation_pdfs(tmp_path) -> None:
    image_path = tmp_path / "source.png"
    Image.new("RGB", (240, 160), "white").save(image_path)
    exporter = Exporter()
    result = TranslationResult(
        source_path=str(image_path),
        file_name=image_path.name,
        detected_language="sv",
        original_text="Hej",
        chinese_translation="你好",
        english_translation="Hello",
        image_width=240,
        image_height=160,
        translation_regions=[
            TranslationRegion(
                id="r001",
                original_text="Hej",
                chinese_translation="你好",
                english_translation="Hello",
                bbox=(30, 40, 100, 30),
            )
        ],
    )

    output = exporter.export([result], output_dir=tmp_path, bundle_name="visual")

    assert output["chinese_pdf_path"].endswith("visual_zh.pdf")
    assert output["english_pdf_path"].endswith("visual_en.pdf")
    assert (tmp_path / "visual" / "visual_zh.pdf").exists()
    assert (tmp_path / "visual" / "visual_en.pdf").exists()


def test_exporter_json_output_has_no_bom(tmp_path) -> None:
    exporter = Exporter()
    exporter.export([_result("scan_a.jpg", page_number=1)], output_dir=tmp_path, bundle_name="bomcheck")

    raw_bytes = (tmp_path / "bomcheck" / "bomcheck.json").read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    json.loads(raw_bytes.decode("utf-8"))


def test_safe_project_name_avoids_windows_reserved_device_names() -> None:
    exporter = Exporter()

    for reserved in ("con", "CON", "nul", "com1", "lpt9"):
        safe_name = exporter.safe_project_name(reserved)
        assert safe_name.upper() not in {
            "CON", "PRN", "AUX", "NUL",
            "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
            "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
        }


def _result(
    file_name: str,
    *,
    page_number: int | None = None,
    source_fingerprint: str = "",
) -> TranslationResult:
    return TranslationResult(
        source_path=f"/tmp/{file_name}",
        file_name=file_name,
        detected_language="sv",
        original_text=f"Original {file_name}",
        chinese_translation=f"CN {file_name}",
        english_translation=f"EN {file_name}",
        confidence_notes="clear",
        page_number=page_number,
        source_fingerprint=source_fingerprint,
    )
