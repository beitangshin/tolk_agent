# Tolk Agent

A local-first image translation application for document photos. It extracts text with OCR, translates it into Simplified Chinese and English through DeepSeek, and writes structured Markdown, JSON, and reader-friendly PDFs to disk.

The project is designed for iterative batches: it can preserve page order, continue a named bundle, skip pages it has already processed, and recover from per-file OCR failures without losing the rest of the batch.

## Features

- single-image and batch processing
- Swedish-first OCR workflow
- DeepSeek-backed translation
- Markdown, JSON, and clean reader PDF export
- batch mode continues past unreadable files and reports per-file errors
- CLI overrides for output path, OCR language, model, and tesseract command
- retry handling for transient DeepSeek API failures
- modular OCR, translator, and exporter layers
- OCR preprocessing, multi-PSM candidate selection, and confidence notes
- OCR layout regions, translated text block ordering, and separate Chinese/English PDF outputs
- page-number inference for unclear or missing photographed page numbers
- optional PaddleOCR backend with photographed-page crop and document unwarping
- optional vision-model OCR for difficult photographed pages
- Windows-friendly UTF-8 output files

## Processing pipeline

```text
local image(s)
   -> OCR backend (PaddleOCR, Tesseract, or optional vision OCR)
   -> page ordering and duplicate protection
   -> DeepSeek translation
   -> Markdown, JSON, Chinese PDF, and English PDF
```

PaddleOCR and Tesseract run locally. The optional vision backend sends the selected image to a user-configured OpenAI-compatible provider; DeepSeek is used for translation. Choose the backend according to the privacy requirements of the document.

## Quick Start

```bash
cd /home/hil/tolk_agent
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .[dev]
```

Install OCR locally:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-swe tesseract-ocr-eng
```

Set environment variables:

```bash
export TOLK_AGENT_DEEPSEEK_API_KEY=your_key
export TOLK_AGENT_OUTPUT_DIR=/home/hil/tolk_agent/output
```

Keep API keys in your shell, OS credential store, or a local ignored configuration file. Do not commit keys or source documents.

Run:

```bash
python -m tolk_agent.main input/example.png
```

Or after installation:

```bash
tolk-agent input/example.png
```

Desktop UI:

```bash
tolk-agent-ui
```

The desktop UI and Windows executable use PaddleOCR as their OCR backend. Tesseract is only kept as a legacy CLI fallback for environments that do not install PaddleOCR.

Build Windows executable:

```powershell
py -m pip install -e .[dev]
py .\scripts\build_exe.py
```

Or use the PowerShell wrapper:

```powershell
.\scripts\build_exe.ps1
```

Each build keeps only:

- `dist\tolk-agent-ui.exe` as the latest build

The UI lets you:

- select one or more local images
- set a fixed project name
- keep appending all future translations into the same project outputs

Batch mode:

```bash
python -m tolk_agent.main input/a.png input/b.jpg --bundle-name batch_001
```

Continue the same project safely:

```bash
python -m tolk_agent.main input/page20.jpg input/22.jpg \
  --bundle-name jaktlektion \
  --append
```

When `--append` is used, existing pages in `output/<bundle-name>/<bundle-name>.json` are skipped by the printed page number detected from OCR/model output. New pages are inserted by that page number, and Markdown/JSON/PDF outputs are regenerated in page order. File names are not used as page numbers. If a printed page number is unclear or missing, the agent tries to infer it from neighboring known pages in the same batch or existing project; if that is still ambiguous, it falls back to a text fingerprint so exact duplicate content can still be skipped.

Override settings from the CLI:

```bash
python -m tolk_agent.main input/a.png \
  --output-dir ./output/demo \
  --ocr-languages swe+eng \
  --ocr-psm-modes 3,4,6 \
  --source-language-hint sv \
  --deepseek-model deepseek-chat
```

For Swedish-only photos, `--ocr-languages swe` can be more stable than `swe+eng`.
If preprocessing makes a specific image worse, add `--no-ocr-preprocess`.

PaddleOCR for difficult photographed pages:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python -m pip install -e .[paddle]

$settings = Get-Content "$env:APPDATA\TolkAgent\settings.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$env:TOLK_AGENT_DEEPSEEK_API_KEY = $settings.deepseek_api_key

.\.venv312\Scripts\python -m tolk_agent.main "C:\path\to\22.jpg" `
  --bundle-name jaktlektion_paddle `
  --ocr-backend paddle `
  --ocr-languages swe `
  --output-dir .\output
```

The Paddle backend runs locally and does not add an API fee. It needs a Python version supported by PaddlePaddle; on Windows, Python 3.12 with PaddlePaddle 3.2.2 is the safer choice here. By default it auto-crops the page, enables PaddleOCR document orientation detection, document unwarping, and text-line orientation correction. Disable those with `--paddle-no-auto-crop`, `--paddle-no-doc-orientation`, `--paddle-no-doc-unwarping`, or `--paddle-no-textline-orientation` when testing a specific page.

Vision OCR for difficult photos:

```powershell
$env:TOLK_AGENT_VISION_API_KEY="your_vision_key"
$env:TOLK_AGENT_VISION_BASE_URL="https://your-vision-provider.example/v1"
$env:TOLK_AGENT_VISION_MODEL="your-vision-model"
py -m tolk_agent.main "C:\path\to\22.jpg" `
  --bundle-name jaktlektion_vision `
  --ocr-backend vision `
  --output-dir .\output
```

The vision backend sends the image itself to an OpenAI-compatible vision model, then DeepSeek translates the extracted text. DeepSeek's official API is still used for translation.

Outputs are written to `output/<bundle_name>/` by default as:

- `output/<bundle_name>/<bundle_name>.md`
- `output/<bundle_name>/<bundle_name>.json`
- `output/<bundle_name>/<bundle_name>_zh.pdf`
- `output/<bundle_name>/<bundle_name>_en.pdf`

The PDF exports are independent language-specific reader documents. Pure text pages are typeset as clean PDF text pages rather than being pasted over the source photo. OCR coordinates are used only to keep text blocks in a sensible reading order. Future mixed-content pages can preserve figures or tables separately, but ordinary photographed text is exported as readable text-first PDF.

The CLI prints a JSON summary including:

- processed file count
- failed file count
- exported output paths
- per-file errors for skipped or failed images

## Test

```bash
pytest
```

The test suite covers the core OCR/translation/export pipeline and page-ordering behavior. Input images and generated outputs are local working data and should remain outside commits unless they are intentionally sanitized fixtures.
