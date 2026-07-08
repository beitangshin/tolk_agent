from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .layout import LayoutRenderer
from .page_order import result_document_key, sort_results_by_page
from .types import TranslationResult

MARKDOWN_ENCODING = "utf-8-sig"
JSON_ENCODING = "utf-8"
READ_ENCODING = "utf-8-sig"
_INVALID_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_RESERVED_WINDOWS_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


class Exporter:
    def __init__(self, layout_renderer: LayoutRenderer | None = None) -> None:
        self._layout_renderer = layout_renderer or LayoutRenderer()

    def export(
        self,
        results: list[TranslationResult],
        *,
        output_dir: Path,
        bundle_name: str,
        append: bool = False,
        existing_results: list[TranslationResult] | None = None,
    ) -> dict[str, str]:
        project_dir = self.project_output_dir(output_dir=output_dir, bundle_name=bundle_name)
        project_dir.mkdir(parents=True, exist_ok=True)
        file_stem = self.safe_project_name(bundle_name)
        markdown_path = project_dir / f"{file_stem}.md"
        json_path = project_dir / f"{file_stem}.json"
        source_json_path = self._existing_json_path(output_dir=output_dir, bundle_name=bundle_name)
        generated_at = datetime.now(timezone.utc).isoformat()
        all_results, inserted_count, duplicate_count = self._merge_results(
            results,
            json_path=source_json_path or json_path,
            append=append,
            existing_results=existing_results,
        )

        markdown_path.write_text(
            self._render_markdown(all_results, bundle_name=bundle_name, generated_at=generated_at),
            encoding=MARKDOWN_ENCODING,
        )
        json_path.write_text(
            json.dumps(
                {
                    "bundle_name": bundle_name,
                    "generated_at": generated_at,
                    "document_count": len(all_results),
                    "documents": [result.to_dict() for result in all_results],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding=JSON_ENCODING,
        )
        pdf_outputs = self._layout_renderer.render_language_pdfs(
            all_results,
            output_dir=project_dir,
            bundle_name=file_stem,
        )

        return {
            "project_dir": str(project_dir),
            "markdown_path": str(markdown_path),
            "json_path": str(json_path),
            "appended": str(append).lower(),
            "new_documents": str(inserted_count),
            "skipped_duplicate_documents": str(duplicate_count),
            "total_documents": str(len(all_results)),
        } | pdf_outputs

    def load_project_results(self, *, output_dir: Path, bundle_name: str) -> list[TranslationResult]:
        json_path = self._existing_json_path(output_dir=output_dir, bundle_name=bundle_name)
        if not json_path.exists():
            return []
        return self.load_existing_results(json_path=json_path)

    def load_existing_results(self, *, json_path: Path) -> list[TranslationResult]:
        existing_payload = json.loads(json_path.read_text(encoding=READ_ENCODING))
        existing_documents = existing_payload.get("documents", [])
        if not isinstance(existing_documents, list):
            raise RuntimeError(f"invalid export file format: {json_path}")
        return [TranslationResult.from_dict(item) for item in existing_documents if isinstance(item, dict)]

    def project_output_dir(self, *, output_dir: Path, bundle_name: str) -> Path:
        return output_dir / self.safe_project_name(bundle_name)

    def safe_project_name(self, bundle_name: str) -> str:
        safe_name = _INVALID_PATH_CHARS.sub("_", bundle_name).strip(" ._")
        if not safe_name or safe_name.upper() in _RESERVED_WINDOWS_NAMES:
            return f"{safe_name}_project" if safe_name else "translation_project"
        return safe_name

    def _existing_json_path(self, *, output_dir: Path, bundle_name: str) -> Path:
        file_stem = self.safe_project_name(bundle_name)
        project_json_path = self.project_output_dir(output_dir=output_dir, bundle_name=bundle_name) / f"{file_stem}.json"
        if project_json_path.exists():
            return project_json_path
        legacy_json_path = output_dir / f"{file_stem}.json"
        if legacy_json_path.exists():
            return legacy_json_path
        return project_json_path

    def _merge_results(
        self,
        results: list[TranslationResult],
        *,
        json_path: Path,
        append: bool,
        existing_results: list[TranslationResult] | None = None,
    ) -> tuple[list[TranslationResult], int, int]:
        if existing_results is not None:
            existing = existing_results
        else:
            existing = self.load_existing_results(json_path=json_path) if append and json_path.exists() else []
        merged: list[TranslationResult] = []
        seen: set[str] = set()
        duplicate_count = 0

        for result in existing:
            key = result_document_key(result)
            if key in seen:
                duplicate_count += 1
                continue
            merged.append(result)
            seen.add(key)

        inserted_count = 0
        for result in results:
            key = result_document_key(result)
            if key in seen:
                duplicate_count += 1
                continue
            merged.append(result)
            seen.add(key)
            inserted_count += 1

        return sort_results_by_page(merged), inserted_count, duplicate_count

    def _render_markdown(self, results: list[TranslationResult], *, bundle_name: str, generated_at: str) -> str:
        lines: list[str] = [
            f"# Translation Bundle: {bundle_name}",
            "",
            f"- Generated at: {generated_at}",
            f"- Document count: {len(results)}",
            "",
        ]
        for result in results:
            page_number = str(result.page_number) if result.page_number is not None else "unknown"
            lines.extend(
                [
                    f"## File: {result.file_name}",
                    f"**Page number:** {page_number}",
                    f"**Page number source:** {result.page_number_source or 'unknown'}",
                    f"**Detected language:** {result.detected_language or 'unknown'}",
                    "",
                    "**Original Text**",
                    result.original_text or "[empty]",
                    "",
                    "**Chinese Translation**",
                    result.chinese_translation or "[empty]",
                    "",
                    "**English Translation**",
                    result.english_translation or "[empty]",
                    "",
                    f"**Layout Notes:** {result.layout_notes or 'n/a'}",
                    "",
                    f"**Confidence Notes:** {result.confidence_notes or 'n/a'}",
                    "",
                    "---",
                    "",
                ]
            )
        return "\n".join(lines).rstrip() + "\n"
