from tolk_agent.translator import DeepSeekTranslator
from tolk_agent.types import OcrResult


def test_translator_does_not_accept_model_page_number_without_ocr_marker() -> None:
    translator = DeepSeekTranslator(api_key="key", model="deepseek-chat", base_url="https://api.deepseek.com")
    ocr_result = OcrResult(
        source_path="scan.jpg",
        extracted_text="DE 20 JAKTAVSNITTEN",
        detected_language="sv",
        page_number=None,
    )

    assert translator._select_page_number(20, ocr_result) is None


def test_translator_keeps_ocr_page_number_when_model_agrees() -> None:
    translator = DeepSeekTranslator(api_key="key", model="deepseek-chat", base_url="https://api.deepseek.com")
    ocr_result = OcrResult(
        source_path="scan.jpg",
        extracted_text="22 HARJAKT MED DRIVANDE HUND",
        detected_language="sv",
        page_number=22,
    )

    assert translator._select_page_number(22, ocr_result) == 22
