from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
BUILD_DIR = ROOT / "build"
APP_NAME = "tolk-agent-ui"
PADDLEX_CACHE_DIR = Path.home() / ".paddlex"
PADDLEX_CONFIG_DIR = Path(sys.prefix) / "Lib" / "site-packages" / "paddlex" / "configs"
PADDLE_LIBS_DIR = Path(sys.prefix) / "Lib" / "site-packages" / "paddle" / "libs"
OCR_METADATA_PACKAGES = [
    "imagesize",
    "opencv-contrib-python",
    "pyclipper",
    "pypdfium2",
    "python-bidi",
    "shapely",
]


def stop_running_exe() -> None:
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-Process | Where-Object { $_.ProcessName -like 'tolk-agent-ui*' } | Stop-Process -Force",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def main() -> int:
    latest_exe = DIST_DIR / f"{APP_NAME}.exe"
    official_models_dir = PADDLEX_CACHE_DIR / "official_models"
    if not official_models_dir.exists():
        raise RuntimeError(f"missing PaddleOCR model cache: {official_models_dir}")
    if not PADDLEX_CONFIG_DIR.exists():
        raise RuntimeError(f"missing PaddleX config directory: {PADDLEX_CONFIG_DIR}")
    if not (PADDLE_LIBS_DIR / "mklml.dll").exists():
        raise RuntimeError(f"missing Paddle library: {PADDLE_LIBS_DIR / 'mklml.dll'}")

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    stop_running_exe()

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--hidden-import",
        "tolk_agent.ui",
        "--hidden-import",
        "tolk_agent.paddle_ocr",
        "--hidden-import",
        "tkinter",
        "--hidden-import",
        "tkinter.ttk",
        "--hidden-import",
        "tkinter.filedialog",
        "--hidden-import",
        "tkinter.messagebox",
        "--name",
        APP_NAME,
        "--add-data",
        f"{PADDLEX_CONFIG_DIR}{os.pathsep}paddlex/configs",
        "--add-data",
        f"{official_models_dir}{os.pathsep}.paddlex/official_models",
        "--add-binary",
        f"{PADDLE_LIBS_DIR}{os.pathsep}paddle/libs",
        "--paths",
        str(ROOT / "src"),
        str(ROOT / "src" / "tolk_agent" / "ui_entry.py"),
    ]
    for package in OCR_METADATA_PACKAGES:
        command.extend(["--copy-metadata", package])
    fonts_dir = PADDLEX_CACHE_DIR / "fonts"
    if fonts_dir.exists():
        command.extend(["--add-data", f"{fonts_dir}{os.pathsep}.paddlex/fonts"])
    subprocess.run(command, cwd=ROOT, check=True)

    built_exe = DIST_DIR / f"{APP_NAME}.exe"
    if not built_exe.exists():
        raise RuntimeError(f"expected built exe was not found: {built_exe}")

    print(f"latest={latest_exe}")
    print(f"build_dir={BUILD_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
