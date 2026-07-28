from __future__ import annotations

import json
import os
from pathlib import Path


def get_app_settings_path() -> Path:
    appdata = os.getenv("APPDATA")
    if appdata:
        base_dir = Path(appdata) / "TolkAgent"
    else:
        base_dir = Path.home() / ".tolk_agent"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / "settings.json"


def get_app_base_dir() -> Path:
    return get_app_settings_path().parent


def load_app_settings() -> dict[str, str]:
    path = get_app_settings_path()
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): str(value) for key, value in payload.items()}


def save_app_settings(data: dict[str, str]) -> Path:
    path = get_app_settings_path()
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    return path
