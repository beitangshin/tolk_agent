from tolk_agent.exporter import Exporter
from tolk_agent.types import TranslationResult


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

    assert output["markdown_path"].endswith("bundle.md")
    assert output["json_path"].endswith("bundle.json")
    assert "Chinese Translation" in (tmp_path / "bundle.md").read_text(encoding="utf-8")
