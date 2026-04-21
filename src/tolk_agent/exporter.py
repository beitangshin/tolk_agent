from __future__ import annotations

import json
from pathlib import Path

from .types import TranslationResult


class Exporter:
    def export(
        self,
        results: list[TranslationResult],
        *,
        output_dir: Path,
        bundle_name: str,
    ) -> dict[str, str]:
        output_dir.mkdir(parents=True, exist_ok=True)
        markdown_path = output_dir / f"{bundle_name}.md"
        json_path = output_dir / f"{bundle_name}.json"

        markdown_path.write_text(self._render_markdown(results), encoding="utf-8")
        json_path.write_text(
            json.dumps({"documents": [result.to_dict() for result in results]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return {
            "markdown_path": str(markdown_path),
            "json_path": str(json_path),
        }

    def _render_markdown(self, results: list[TranslationResult]) -> str:
        lines: list[str] = []
        for result in results:
            lines.extend(
                [
                    f"## File: {result.file_name}",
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
                    f"**Confidence Notes:** {result.confidence_notes or 'n/a'}",
                    "",
                    "---",
                    "",
                ]
            )
        return "\n".join(lines).rstrip() + "\n"
