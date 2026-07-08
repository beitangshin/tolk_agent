from pathlib import Path

from PIL import Image

from tolk_agent.paddle_ocr import PaddleOcrEngine


def test_paddle_lang_maps_swedish_aliases() -> None:
    engine = PaddleOcrEngine()

    assert engine._paddle_lang("swe+eng") == "sv"
    assert engine._paddle_lang("sv") == "sv"


def test_extract_lines_reads_paddle_dict_results() -> None:
    engine = PaddleOcrEngine()

    lines, scores, regions = engine._extract_lines(
        [
            {
                "rec_texts": ["Hej", "", "värsta fall"],
                "rec_scores": [0.91, 0.1, 0.82],
                "rec_boxes": [[10, 20, 80, 40], [0, 0, 1, 1], [12, 50, 150, 70]],
            }
        ]
    )

    assert lines == ["Hej", "värsta fall"]
    assert scores == [0.91, 0.82]
    assert [region.bbox for region in regions] == [(10, 20, 70, 20), (12, 50, 138, 20)]


def test_find_page_crop_detects_bright_page_region(tmp_path: Path) -> None:
    image_path = tmp_path / "page.jpg"
    image = Image.new("RGB", (200, 160), (18, 18, 18))
    image.paste((235, 235, 228), (30, 20, 170, 140))
    image.save(image_path)

    engine = PaddleOcrEngine(crop_padding=0)

    assert engine._find_page_crop(image_path) == (30, 20, 170, 140)
