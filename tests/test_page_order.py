from pathlib import Path

from tolk_agent.page_order import extract_page_number_from_text, infer_missing_page_numbers, sort_paths_by_page
from tolk_agent.types import TranslationResult


def test_extract_page_number_from_text_uses_printed_page_markers() -> None:
    assert extract_page_number_from_text("22 HARJAKT MED DRIVANDE HUND") == 22
    assert extract_page_number_from_text("Sida 21") == 21
    assert extract_page_number_from_text("DE 20 JAKTAVSNITTEN") is None


def test_extract_page_number_from_text_prefers_bare_footer_number_over_list_item() -> None:
    text = "3 Ammunition types\nSome instructions here\n45"

    assert extract_page_number_from_text(text) == 45


def test_sort_paths_by_page_is_only_stable_input_order() -> None:
    paths = [Path("23.jpg"), Path("page20.jpg"), Path("22.jpg"), Path("page21.jpg")]

    assert [path.name for path in sort_paths_by_page(paths)] == [
        "22.jpg",
        "23.jpg",
        "page20.jpg",
        "page21.jpg",
    ]


def test_infer_missing_page_numbers_from_neighbors() -> None:
    results = [
        _result("page20.jpg", page_number=20),
        _result("unknown.jpg"),
        _result("page22.jpg", page_number=22),
    ]

    notes = infer_missing_page_numbers(results)

    assert [result.page_number for result in results] == [20, 21, 22]
    assert results[1].page_number_source == "inferred"
    assert "unknown.jpg" in notes[0]


def _result(file_name: str, page_number: int | None = None) -> TranslationResult:
    return TranslationResult(
        source_path=file_name,
        file_name=file_name,
        detected_language="sv",
        original_text="Hej",
        chinese_translation="你好",
        english_translation="Hello",
        page_number=page_number,
    )
