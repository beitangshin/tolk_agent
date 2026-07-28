from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .types import OcrResult, TranslationResult

_PAGE_PATTERNS = (
    re.compile(r"(?i)^\s*(?:page|pg|p|sida|sid)\s*[-_ ]*(\d{1,5})\s*$"),
    re.compile(r"(?i)^(\d{1,5})$"),
    re.compile(r"(?i)^\s*(\d{1,5})\s+[\wÅÄÖåäö].{0,60}$"),
    re.compile(r"(?i)^.{1,60}[\wÅÄÖåäö]\s+(\d{1,5})\s*$"),
)
_NATURAL_PARTS = re.compile(r"(\d+)")
_TEXT_SPACES = re.compile(r"\s+")
_PAGE_HINT_WORDS = {
    "avsnitten",
    "del",
    "kapitel",
    "jaktavsnitten",
}


def extract_page_number_from_text(text: str) -> int | None:
    candidates_by_pattern: list[list[int]] = [[] for _ in _PAGE_PATTERNS]
    for raw_line in text.splitlines():
        line = _TEXT_SPACES.sub(" ", raw_line.strip())
        if not line or _looks_like_content_number(line):
            continue
        for pattern_index, pattern in enumerate(_PAGE_PATTERNS):
            match = pattern.search(line)
            if match:
                candidates_by_pattern[pattern_index].append(int(match.group(1)))
                break
    for candidates in candidates_by_pattern:
        if not candidates:
            continue
        unique = sorted(set(candidates))
        if len(unique) > 3:
            return None
        return unique[0]
    return None


def content_fingerprint(text: str) -> str:
    normalized = _TEXT_SPACES.sub(" ", text.casefold()).strip()
    if not normalized:
        return ""
    return hashlib.sha1(normalized[:4000].encode("utf-8")).hexdigest()


def extract_page_number(value: str | Path) -> int | None:
    # Backward-compatible helper for older tests/callers. New project ordering
    # should use page_number captured from OCR/model output, not file names.
    stem = Path(value).stem
    for pattern in _PAGE_PATTERNS:
        match = pattern.search(stem)
        if match:
            return int(match.group(1))
    return None


def sort_paths_by_page(paths: list[Path]) -> list[Path]:
    return sorted(paths, key=lambda path: _natural_key(path.name))


def sort_results_by_page(results: list[TranslationResult]) -> list[TranslationResult]:
    return sorted(results, key=_result_sort_key)


def infer_missing_page_numbers(
    results: list[TranslationResult],
    *,
    existing_results: list[TranslationResult] | None = None,
) -> list[str]:
    notes: list[str] = []
    if not results:
        return notes

    existing_pages = {
        result.page_number
        for result in existing_results or []
        if result.page_number is not None
    }
    occupied_pages = {
        result.page_number
        for result in [*(existing_results or []), *results]
        if result.page_number is not None
    }

    for result in results:
        if result.page_number is not None and not result.page_number_source:
            result.page_number_source = "visible"

    index = 0
    while index < len(results):
        if results[index].page_number is not None:
            index += 1
            continue

        start = index
        while index < len(results) and results[index].page_number is None:
            index += 1
        end = index
        missing_count = end - start
        previous_page = _previous_page(results, start, existing_pages)
        next_page = _next_page(results, end, existing_pages)
        inferred_pages = _candidate_pages(
            missing_count=missing_count,
            previous_page=previous_page,
            next_page=next_page,
            occupied_pages=occupied_pages,
        )
        if not inferred_pages:
            continue

        for result, page_number in zip(results[start:end], inferred_pages):
            result.page_number = page_number
            result.page_number_source = "inferred"
            occupied_pages.add(page_number)
            note = f"Inferred page number {page_number} for {result.file_name} from neighboring page context."
            result.confidence_notes = _append_note(result.confidence_notes, note)
            notes.append(note)

    return notes


def ocr_document_key(ocr_result: OcrResult) -> str:
    if ocr_result.page_number is not None:
        return f"page:{ocr_result.page_number}"

    fingerprint = content_fingerprint(ocr_result.extracted_text)
    if fingerprint:
        return f"text:{fingerprint}"

    return f"path:{str(Path(ocr_result.source_path).expanduser()).casefold()}"


def result_document_key(result: TranslationResult) -> str:
    if result.page_number is not None:
        return f"page:{result.page_number}"

    if result.source_fingerprint:
        return f"text:{result.source_fingerprint}"

    fingerprint = content_fingerprint(result.original_text)
    if fingerprint:
        return f"text:{fingerprint}"

    source_path = result.source_path.strip()
    if source_path:
        return f"path:{str(Path(source_path).expanduser()).casefold()}"
    return f"file:{result.file_name.casefold()}"


def _result_sort_key(result: TranslationResult) -> tuple[int, int, tuple[tuple[int, object], ...]]:
    if result.page_number is not None:
        return (0, result.page_number, _natural_key(result.file_name))
    return (1, 0, _natural_key(result.file_name))


def _natural_key(value: str) -> tuple[tuple[int, object], ...]:
    parts: list[tuple[int, object]] = []
    for part in _NATURAL_PARTS.split(value.casefold()):
        if not part:
            continue
        if part.isdigit():
            parts.append((0, int(part)))
        else:
            parts.append((1, part))
    return tuple(parts)


def _looks_like_content_number(line: str) -> bool:
    lowered = line.casefold()
    return any(word in lowered for word in _PAGE_HINT_WORDS)


def _previous_page(
    results: list[TranslationResult],
    start: int,
    existing_pages: set[int | None],
) -> int | None:
    for result in reversed(results[:start]):
        if result.page_number is not None:
            return result.page_number
    known_existing = [page for page in existing_pages if page is not None]
    return max(known_existing) if known_existing else None


def _next_page(
    results: list[TranslationResult],
    end: int,
    existing_pages: set[int | None],
) -> int | None:
    for result in results[end:]:
        if result.page_number is not None:
            return result.page_number
    known_existing = [page for page in existing_pages if page is not None]
    return min(known_existing) if known_existing else None


def _candidate_pages(
    *,
    missing_count: int,
    previous_page: int | None,
    next_page: int | None,
    occupied_pages: set[int | None],
) -> list[int]:
    occupied = {page for page in occupied_pages if page is not None}
    if previous_page is not None and next_page is not None:
        if previous_page >= next_page:
            return []
        candidates = [page for page in range(previous_page + 1, next_page) if page not in occupied]
        return candidates[:missing_count] if len(candidates) >= missing_count else []

    if previous_page is not None:
        candidates: list[int] = []
        page = previous_page + 1
        while len(candidates) < missing_count:
            if page not in occupied:
                candidates.append(page)
            page += 1
        return candidates

    if next_page is not None and next_page > missing_count:
        candidates = [
            page
            for page in range(next_page - missing_count, next_page)
            if page > 0 and page not in occupied
        ]
        return candidates if len(candidates) == missing_count else []

    return []


def _append_note(existing: str, note: str) -> str:
    if not existing:
        return note
    return f"{existing} {note}"
