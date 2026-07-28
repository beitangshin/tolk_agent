from tolk_agent.ocr import TesseractOcrEngine, _OcrCandidate


def test_decode_output_prefers_utf8_for_swedish_text() -> None:
    engine = TesseractOcrEngine("tesseract")

    decoded = engine._decode_output("värsta fall hittar han".encode("utf-8"))

    assert decoded == "värsta fall hittar han"


def test_decode_output_repairs_common_windows_mojibake() -> None:
    engine = TesseractOcrEngine("tesseract")

    decoded = engine._decode_output("v盲rsta st氓r f枚r".encode("utf-8"))

    assert decoded == "värsta står för"


def test_parse_psm_modes_accepts_comma_list() -> None:
    engine = TesseractOcrEngine("tesseract", psm_modes="3,6,6")

    assert engine._psm_modes == (3, 6)


def test_select_best_candidate_ignores_tiny_high_confidence_snippet() -> None:
    engine = TesseractOcrEngine("tesseract")
    short = _OcrCandidate(text="Rubrik", mean_confidence=96.0, psm=6, image_label="original")
    full = _OcrCandidate(text="word " * 80, mean_confidence=82.0, psm=3, image_label="preprocessed")

    assert engine._select_best_candidate([short, full]) == full
