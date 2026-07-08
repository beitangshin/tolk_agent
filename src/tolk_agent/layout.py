from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin  # noqa: F401

from .types import TranslationRegion, TranslationResult


class LayoutRenderer:
    """Render clean reader PDFs, not translated overlays on source photos."""

    def __init__(self) -> None:
        self._font_cache: dict[tuple[str, int], ImageFont.ImageFont] = {}

    def render_language_pdfs(
        self,
        results: list[TranslationResult],
        *,
        output_dir: Path,
        bundle_name: str,
    ) -> dict[str, str]:
        outputs: dict[str, str] = {}
        language_specs = {
            "zh": ("chinese_pdf_path", "chinese_translation", "Chinese Translation"),
            "en": ("english_pdf_path", "english_translation", "English Translation"),
        }
        for language, (output_key, attr_name, title) in language_specs.items():
            pages = self._render_document_pages(results, language=language, attr_name=attr_name, title=title)
            if not pages:
                continue
            output_path = output_dir / f"{bundle_name}_{language}.pdf"
            pages[0].save(output_path, save_all=True, append_images=pages[1:], resolution=150)
            outputs[output_key] = str(output_path)
        return outputs

    def _render_document_pages(
        self,
        results: list[TranslationResult],
        *,
        language: str,
        attr_name: str,
        title: str,
    ) -> list[Image.Image]:
        pages: list[Image.Image] = []
        current_page = self._new_page()
        draw = ImageDraw.Draw(current_page)
        cursor_y = self._draw_document_title(draw, title, language=language)

        for result_index, result in enumerate(results):
            blocks = self._translation_blocks(result, attr_name=attr_name)
            header = self._page_header(result)
            needed = self._block_height(draw, header, language="en", font_size=18, max_width=self._content_width())
            if cursor_y + needed > self._bottom_margin():
                pages.append(current_page)
                current_page = self._new_page()
                draw = ImageDraw.Draw(current_page)
                cursor_y = self._top_margin()

            cursor_y = self._draw_text_block(
                draw,
                header,
                x=self._left_margin(),
                y=cursor_y,
                width=self._content_width(),
                language="en",
                font_size=18,
                fill=(42, 64, 84),
                spacing_after=18,
            )

            for block in blocks:
                font_size = 20 if language == "zh" else 18
                block_height = self._block_height(
                    draw,
                    block,
                    language=language,
                    font_size=font_size,
                    max_width=self._content_width(),
                )
                if cursor_y + block_height > self._bottom_margin():
                    pages.append(current_page)
                    current_page = self._new_page()
                    draw = ImageDraw.Draw(current_page)
                    cursor_y = self._top_margin()

                cursor_y = self._draw_text_block(
                    draw,
                    block,
                    x=self._left_margin(),
                    y=cursor_y,
                    width=self._content_width(),
                    language=language,
                    font_size=font_size,
                    fill=(24, 34, 44),
                    spacing_after=14,
                )

            if result_index < len(results) - 1:
                cursor_y += 18

        pages.append(current_page)
        return pages

    def _translation_blocks(self, result: TranslationResult, *, attr_name: str) -> list[str]:
        regions = self._sorted_regions(result.translation_regions or [])
        blocks = [getattr(region, attr_name).strip() for region in regions if getattr(region, attr_name).strip()]
        if blocks:
            return self._merge_short_line_blocks(blocks)
        whole_text = getattr(result, attr_name).strip()
        return [block.strip() for block in whole_text.split("\n\n") if block.strip()] or [whole_text]

    def _sorted_regions(self, regions: list[TranslationRegion]) -> list[TranslationRegion]:
        return sorted(regions, key=lambda region: (region.bbox[1], region.bbox[0], region.id))

    def _merge_short_line_blocks(self, blocks: list[str]) -> list[str]:
        merged: list[str] = []
        current = ""
        for block in blocks:
            if not current:
                current = block
                continue
            if self._looks_like_continuation(current, block):
                current = f"{current} {block}"
                continue
            merged.append(current)
            current = block
        if current:
            merged.append(current)
        return merged

    def _looks_like_continuation(self, current: str, next_block: str) -> bool:
        if current.endswith((".", "!", "?", "。", "！", "？", ":", "：")):
            return False
        if next_block[:1].isupper() and len(current) > 70:
            return False
        return len(current) < 260

    def _page_header(self, result: TranslationResult) -> str:
        page = f"page {result.page_number}" if result.page_number is not None else "page unknown"
        source = result.page_number_source or "unknown"
        return f"{result.file_name} | {page} | page source: {source}"

    def _new_page(self) -> Image.Image:
        return Image.new("RGB", self._page_size(), "white")

    def _draw_document_title(self, draw: ImageDraw.ImageDraw, title: str, *, language: str) -> int:
        cursor_y = self._top_margin()
        return self._draw_text_block(
            draw,
            title,
            x=self._left_margin(),
            y=cursor_y,
            width=self._content_width(),
            language=language,
            font_size=30,
            fill=(24, 44, 62),
            spacing_after=30,
        )

    def _draw_text_block(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        *,
        x: int,
        y: int,
        width: int,
        language: str,
        font_size: int,
        fill: tuple[int, int, int],
        spacing_after: int,
    ) -> int:
        font = self._font(language, font_size)
        line_height = self._line_height(font)
        cursor_y = y
        for line in self._wrap_text(draw, text, font=font, width=width, language=language):
            draw.text((x, cursor_y), line, font=font, fill=fill)
            cursor_y += line_height
        return cursor_y + spacing_after

    def _block_height(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        *,
        language: str,
        font_size: int,
        max_width: int,
    ) -> int:
        font = self._font(language, font_size)
        lines = self._wrap_text(draw, text, font=font, width=max_width, language=language)
        return len(lines) * self._line_height(font) + 14

    def _wrap_text(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        *,
        font: ImageFont.ImageFont,
        width: int,
        language: str,
    ) -> list[str]:
        wrapped: list[str] = []
        for paragraph in text.splitlines() or [text]:
            paragraph = paragraph.strip()
            if not paragraph:
                wrapped.append("")
                continue
            units = list(paragraph) if language == "zh" else paragraph.split()
            current = ""
            for unit in units:
                candidate = f"{current} {unit}".strip() if language != "zh" else f"{current}{unit}"
                if self._text_width(draw, candidate, font) <= width or not current:
                    current = candidate
                    continue
                wrapped.append(current)
                current = unit
            if current:
                wrapped.append(current)
        return wrapped

    def _text_width(self, draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0]

    def _line_height(self, font: ImageFont.ImageFont) -> int:
        bbox = font.getbbox("Ag")
        return max(1, bbox[3] - bbox[1] + 8)

    def _font(self, language: str, size: int) -> ImageFont.ImageFont:
        cache_key = (language, size)
        cached = self._font_cache.get(cache_key)
        if cached is not None:
            return cached

        font = self._load_font(language, size)
        self._font_cache[cache_key] = font
        return font

    def _load_font(self, language: str, size: int) -> ImageFont.ImageFont:
        for path in self._font_candidates(language):
            if path.exists():
                try:
                    return ImageFont.truetype(str(path), size)
                except OSError:
                    continue
        try:
            return ImageFont.truetype("arial.ttf", size)
        except OSError:
            return ImageFont.load_default()

    def _font_candidates(self, language: str) -> list[Path]:
        windows_fonts = Path("C:/Windows/Fonts")
        if language == "zh":
            return [
                windows_fonts / "msyh.ttc",
                windows_fonts / "simhei.ttf",
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
            ]
        return [
            windows_fonts / "arial.ttf",
            windows_fonts / "calibri.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]

    def _page_size(self) -> tuple[int, int]:
        return (1240, 1754)

    def _left_margin(self) -> int:
        return 110

    def _top_margin(self) -> int:
        return 105

    def _bottom_margin(self) -> int:
        return self._page_size()[1] - 105

    def _content_width(self) -> int:
        return self._page_size()[0] - self._left_margin() * 2
