# agent.md

## Project Name
Image Translation Agent

## Goal
Build an agent that takes images as input, extracts text from them (usually Swedish), translates the content into both Chinese and English, and saves the results into a structured document for later reading, editing, and archiving.

## Core Purpose
This project is designed to automate multilingual translation from image-based content.  
Typical use cases include:

- translating Swedish signs, forms, screenshots, notices, manuals, and printed documents
- generating bilingual or trilingual outputs
- preserving the original extracted text together with translations
- exporting translation results into readable documents

## Main Workflow
The agent should follow this pipeline:

1. Accept one or more image files as input
2. Extract text from the image using OCR or multimodal vision capability
3. Detect the source language automatically, with Swedish as the default expected language
4. Translate the extracted text into:
   - Chinese
   - English
5. Organize the output into a structured document
6. Save the final result to disk

## Expected Input
Supported inputs may include:

- JPG
- JPEG
- PNG
- WEBP
- PDF images or scanned pages (optional future support)

The input may contain:

- printed text
- screenshots
- signs
- forms
- mixed layout documents
- multiple paragraphs or short phrases

## Expected Output
For each processed image, the agent should generate:

- original extracted text
- Chinese translation
- English translation
- optional metadata:
  - file name
  - timestamp
  - detected language
  - confidence notes

## Output Document Format
The saved document should be easy to read and easy to audit.

Recommended structure:

### Example

#### File: image_001.png
**Detected language:** Swedish

**Original Text**
...
  
**Chinese Translation**
...
  
**English Translation**
...

---

If multiple images are processed, append all results into one document or generate one document per image depending on configuration.

## Recommended File Output Types
Preferred formats:

- Markdown (`.md`) for simplicity and version control
- DOCX (`.docx`) for shareable reports
- TXT (`.txt`) as minimal fallback
- JSON (`.json`) for machine-readable output

Default recommendation:
- human-readable output: `Markdown`
- structured program output: `JSON`

## Model Backend
This project uses **DeepSeek API** as the backend model.

The model is responsible for:
- text understanding
- translation
- output formatting
- optionally direct OCR interpretation if using a vision-capable endpoint

## Suggested Architecture

### Option A: OCR + LLM Translation
1. OCR engine extracts text from image
2. DeepSeek API translates the extracted text into Chinese and English
3. Local code formats and saves the document

Recommended when:
- OCR quality matters
- you want more control over extraction and translation separately

### Option B: Vision Model Direct Processing
1. Send image directly to a multimodal DeepSeek-compatible model
2. Ask it to extract Swedish text and translate into Chinese and English
3. Save the returned result into a document

Recommended when:
- layout is complex
- rapid prototyping is preferred
- one-step processing is enough

## Functional Requirements

### Must Have
- process a single image
- extract source text from image
- translate into Chinese and English
- save results into a document
- support Swedish text as primary source language
- use DeepSeek API as the model backend

### Should Have
- process multiple images in batch
- preserve source file names
- support configurable output path
- support Markdown export
- include error handling for unreadable images or empty text

### Nice to Have
- DOCX export
- PDF export
- side-by-side bilingual/trilingual layout
- confidence scoring
- retry mechanism for API calls
- CLI interface
- GUI or web interface

## Non-Functional Requirements
- output should be readable and consistent
- translation should prioritize accuracy over literal word-by-word mapping
- system should be modular so OCR, model backend, and exporter can be replaced independently
- logs should help diagnose OCR/API/export failures
- prompts should be easy to maintain

## Prompting Guidelines
When calling DeepSeek API, the prompt should clearly instruct the model to:

- read text from the image carefully
- preserve paragraph structure when possible
- identify unclear text explicitly instead of hallucinating
- translate into Chinese and English
- return results in a stable format

### Example Prompt Template
You are a multilingual document translation assistant.

Your task:
1. Read and extract all visible text from the image.
2. The source language is usually Swedish.
3. Translate the extracted text into Simplified Chinese and English.
4. Preserve the original meaning and formatting as much as possible.
5. If any words are unclear, mark them as [unclear].
6. Return the result in the following structure:

Original Text:
...

Chinese Translation:
...

English Translation:
...

## Suggested Project Structure
```text
project/
├── agent.md
├── README.md
├── config/
│   └── settings.yaml
├── input/
├── output/
├── src/
│   ├── main.py
│   ├── ocr.py
│   ├── translator.py
│   ├── exporter.py
│   ├── prompts.py
│   └── utils.py
├── tests/
└── requirements.txt
