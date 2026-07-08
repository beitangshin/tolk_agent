from tolk_agent import app_settings


def test_load_app_settings_returns_empty_dict_for_missing_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    assert app_settings.load_app_settings() == {}


def test_save_and_load_app_settings_round_trip(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    app_settings.save_app_settings({"project_name": "demo", "deepseek_api_key": "key"})

    assert app_settings.load_app_settings()["project_name"] == "demo"
    assert app_settings.load_app_settings()["deepseek_api_key"] == "key"
