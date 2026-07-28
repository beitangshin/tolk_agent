from __future__ import annotations

import threading
import traceback
import os
import sys
from datetime import datetime
from pathlib import Path

from tolk_agent.app_settings import get_app_base_dir


def _log_exception(exc: BaseException) -> Path:
    log_dir = get_app_base_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"tolk-agent-ui-crash-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    log_path.write_text("".join(traceback.format_exception(exc)), encoding="utf-8")
    return log_path


def _log_exception_parts(exc_type: type[BaseException], exc_value: BaseException, exc_traceback: object) -> Path:
    log_dir = get_app_base_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"tolk-agent-ui-crash-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    log_path.write_text("".join(traceback.format_exception(exc_type, exc_value, exc_traceback)), encoding="utf-8")
    return log_path


def _run_smoke_test_if_requested() -> int | None:
    image_path = os.getenv("TOLK_AGENT_EXE_SMOKE_IMAGE")
    if not image_path:
        return None

    log_dir = get_app_base_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"tolk-agent-ui-smoke-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"

    from tolk_agent.paddle_ocr import PaddleOcrEngine

    engine = PaddleOcrEngine()
    result = engine.extract_text(Path(image_path), languages=os.getenv("TOLK_AGENT_EXE_SMOKE_LANGUAGES", "swe+eng"))
    log_path.write_text(
        "\n".join(
            [
                "OK",
                f"executable={sys.executable}",
                f"meipass={getattr(sys, '_MEIPASS', '')}",
                f"image={image_path}",
                f"paddle_cache={os.getenv('PADDLE_PDX_CACHE_HOME', '')}",
                f"text_length={len(result.extracted_text)}",
                f"confidence_notes={result.confidence_notes}",
            ]
        ),
        encoding="utf-8",
    )
    return 0


def main() -> int:
    try:
        threading.excepthook = lambda args: _log_exception_parts(
            args.exc_type, args.exc_value, args.exc_traceback
        )
        smoke_exit = _run_smoke_test_if_requested()
        if smoke_exit is not None:
            return smoke_exit

        from tolk_agent.ui import main as ui_main

        return ui_main()
    except BaseException as exc:
        log_path = _log_exception(exc)
        try:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Tolk Agent Startup Error", f"Application crashed.\n\nSee log:\n{log_path}")
            root.destroy()
        except BaseException:
            pass
        raise SystemExit(1) from exc


if __name__ == "__main__":
    raise SystemExit(main())
