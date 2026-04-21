# Tolk Agent

`tolk_agent` is a local-first image translation agent.

It accepts one or more local image files, extracts text with OCR, translates the content into Simplified Chinese and English through DeepSeek, and saves structured Markdown and JSON output to disk.

## Features

- single-image and batch processing
- Swedish-first OCR workflow
- DeepSeek-backed translation
- Markdown and JSON export
- simple CLI
- modular OCR, translator, and exporter layers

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

Run:

```bash
python -m tolk_agent.main input/example.png
```

Batch mode:

```bash
python -m tolk_agent.main input/a.png input/b.jpg --bundle-name batch_001
```

Outputs are written to `output/` by default as:

- `bundle_name.md`
- `bundle_name.json`
