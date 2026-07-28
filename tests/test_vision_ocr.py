import base64
import json

from tolk_agent.vision_ocr import OpenAICompatibleVisionOcrEngine


def test_vision_ocr_payload_embeds_image_data_url(tmp_path) -> None:
    image_path = tmp_path / "page.jpg"
    image_path.write_bytes(b"image bytes")
    engine = OpenAICompatibleVisionOcrEngine(
        api_key="key",
        model="vision-model",
        base_url="https://vision.example/v1",
    )

    payload = engine._build_payload(image_path, languages="swe")
    user_message = payload["messages"][1]  # type: ignore[index]
    image_part = user_message["content"][1]  # type: ignore[index]

    assert payload["model"] == "vision-model"
    assert image_part["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(b"image bytes").decode(
        "ascii"
    )


def test_vision_ocr_parse_json_strips_fences() -> None:
    engine = OpenAICompatibleVisionOcrEngine(
        api_key="key",
        model="vision-model",
        base_url="https://vision.example/v1",
    )
    content = "```json\n" + json.dumps({"extracted_text": "Hej"}) + "\n```"

    assert engine._parse_json(content)["extracted_text"] == "Hej"
