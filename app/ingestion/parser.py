from dataclasses import dataclass, field
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Protocol

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.document import TableItem


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".html",
    ".htm",
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".bmp",
    ".md",
    ".txt",
    ".csv",
    ".json",
}

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}
DOCLING_EXTENSIONS = SUPPORTED_EXTENSIONS - TEXT_EXTENSIONS

_SPACE_RUN_RE = re.compile(r"[ \t]{2,}")
_SEP_CELL_RE = re.compile(r"-{3,}")


def compact_markdown_table(md: str) -> str:
    """Strip tabulate whitespace/dash padding so tables stay compact inside reranker token limits."""
    lines: list[str] = []
    for raw in md.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("|") and set(stripped) <= {"|", "-", " ", ":"}:
            compact_sep = _SEP_CELL_RE.sub("---", _SPACE_RUN_RE.sub("", stripped))
            lines.append(compact_sep)
        else:
            lines.append(_SPACE_RUN_RE.sub(" ", stripped))
    return "\n".join(lines)


def _pdf_has_embedded_text(path: Path, sample_pages: int = 6) -> bool:
    """Sample pages across the PDF (~20ms) to distinguish digital PDFs from scanned image PDFs."""
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            total = len(pdf)
            if total == 0:
                return True
            if total <= sample_pages:
                indices = list(range(total))
            else:
                indices = sorted({int(i * (total - 1) / (sample_pages - 1)) for i in range(sample_pages)})

            counts: list[int] = []
            for idx in indices:
                page = pdf[idx]
                tp = page.get_textpage()
                counts.append(len(tp.get_text_range().strip()))
                tp.close()
                page.close()

            pages_with_text = sum(1 for c in counts if c >= 40)
            return pages_with_text >= max(1, len(counts) // 2) or max(counts, default=0) >= 200
        finally:
            pdf.close()
    except Exception:
        return False


@dataclass(slots=True)
class ParsedSegment:
    text: str
    page_number: int = 1
    section_heading: str = ""
    is_table: bool = False


@dataclass(slots=True)
class ParsedDocument:
    title: str
    file_ext: str
    segments: list[ParsedSegment]
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentParser(Protocol):
    def parse_bytes(self, content: bytes, filename: str) -> ParsedDocument: ...
    def parse_file(self, path: Path) -> ParsedDocument: ...


class DoclingParser:
    """Layout-aware parser powered by Docling with fast digital-PDF path and OCR fallback for scans."""

    def __init__(self, allow_pypdfium_fallback: bool = True, pdf_timeout_seconds: float = 180.0):
        self._fast_converter: DocumentConverter | None = None
        self._ocr_converter: DocumentConverter | None = None
        self._convert_lock = threading.Lock()
        self.allow_pypdfium_fallback = allow_pypdfium_fallback
        self.pdf_timeout_seconds = pdf_timeout_seconds

    def _get_converter(self, use_ocr: bool) -> DocumentConverter:
        if not use_ocr:
            if self._fast_converter is None:
                pdf_opts = PdfPipelineOptions(
                    do_ocr=False,
                    do_table_structure=True,
                    document_timeout=self.pdf_timeout_seconds,
                    table_structure_options=TableStructureOptions(mode=TableFormerMode.FAST),
                )
                self._fast_converter = DocumentConverter(
                    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)}
                )
            return self._fast_converter

        if self._ocr_converter is None:
            pdf_opts = PdfPipelineOptions(
                do_ocr=True,
                do_table_structure=True,
                document_timeout=self.pdf_timeout_seconds,
                table_structure_options=TableStructureOptions(mode=TableFormerMode.FAST),
            )
            self._ocr_converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)}
            )
        return self._ocr_converter

    def parse_bytes(self, content: bytes, filename: str) -> ParsedDocument:
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file extension '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

        if ext in TEXT_EXTENSIONS:
            return self._parse_plain_text(content.decode("utf-8", errors="replace"), filename, ext)

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        try:
            return self._parse_with_docling(tmp_path, title=Path(filename).stem, file_ext=ext)
        finally:
            tmp_path.unlink(missing_ok=True)

    def parse_file(self, path: Path) -> ParsedDocument:
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file extension '{ext}'")
        if ext in TEXT_EXTENSIONS:
            return self._parse_plain_text(path.read_text(encoding="utf-8", errors="replace"), path.name, ext)
        return self._parse_with_docling(path, title=path.stem, file_ext=ext)

    def _parse_plain_text(self, text: str, filename: str, ext: str) -> ParsedDocument:
        title = Path(filename).stem
        segments: list[ParsedSegment] = []
        current_heading = ""
        buffer: list[str] = []

        for line in text.splitlines():
            stripped = line.strip()
            if ext == ".md" and stripped.startswith("#"):
                if buffer:
                    joined = "\n".join(buffer).strip()
                    if joined:
                        segments.append(ParsedSegment(text=joined, page_number=1, section_heading=current_heading))
                    buffer.clear()
                current_heading = stripped.lstrip("#").strip()
                if not segments and stripped.startswith("# "):
                    title = current_heading or title
                continue
            buffer.append(line)

        tail = "\n".join(buffer).strip()
        if tail:
            segments.append(ParsedSegment(text=tail, page_number=1, section_heading=current_heading))
        elif not segments and text.strip():
            segments.append(ParsedSegment(text=text.strip(), page_number=1, section_heading=current_heading))

        return ParsedDocument(title=title, file_ext=ext, segments=segments, metadata={"parser": "plain_text"})

    def _parse_with_docling(self, path: Path, title: str, file_ext: str) -> ParsedDocument:
        use_ocr = False
        if file_ext == ".pdf":
            use_ocr = not _pdf_has_embedded_text(path)

        try:
            with self._convert_lock:
                result = self._get_converter(use_ocr=use_ocr).convert(str(path))
        except Exception as exc:
            # ponytail: offline PDF fallback when Docling layout models are not yet cached locally
            if file_ext == ".pdf" and self.allow_pypdfium_fallback:
                return self._parse_pdf_pypdfium_fallback(path, title=title, reason=str(exc))
            raise

        doc = result.document
        segments: list[ParsedSegment] = []
        current_heading = ""
        page_buffers: dict[tuple[int, str], list[str]] = {}

        for item, _level in doc.iterate_items():
            page_no = 1
            prov = getattr(item, "prov", None)
            if prov:
                page_no = int(getattr(prov[0], "page_no", 1) or 1)

            label = str(getattr(item, "label", "")).lower()
            if isinstance(item, TableItem):
                self._flush_page_buffers(page_buffers, segments)
                table_md = compact_markdown_table(item.export_to_markdown(doc=doc))
                if table_md:
                    segments.append(
                        ParsedSegment(
                            text=table_md,
                            page_number=page_no,
                            section_heading=current_heading,
                            is_table=True,
                        )
                    )
                continue

            item_text = (getattr(item, "text", None) or "").strip()
            if not item_text:
                continue

            if "header" in label or "title" in label:
                if "title" in label and title == path.stem:
                    title = item_text[:180]
                current_heading = item_text[:180]
                continue

            key = (page_no, current_heading)
            page_buffers.setdefault(key, []).append(item_text)

        self._flush_page_buffers(page_buffers, segments)
        segments = self._merge_short_segments(segments)

        if not segments:
            md_fallback = doc.export_to_markdown().strip()
            if md_fallback:
                segments.append(ParsedSegment(text=md_fallback, page_number=1, section_heading=""))

        return ParsedDocument(
            title=title,
            file_ext=file_ext,
            segments=segments,
            metadata={
                "parser": "docling",
                "ocr": use_ocr,
                "tables": len(getattr(doc, "tables", [])),
            },
        )

    @staticmethod
    def _merge_short_segments(segments: list[ParsedSegment], min_words: int = 12) -> list[ParsedSegment]:
        """Merge tiny orphan prose segments into the adjacent segment on the same page."""
        if len(segments) <= 1:
            return segments
        merged: list[ParsedSegment] = []
        pending: ParsedSegment | None = None
        for seg in segments:
            if pending is not None:
                if not seg.is_table and seg.page_number == pending.page_number:
                    seg = ParsedSegment(
                        text=f"{pending.text}\n{seg.text}",
                        page_number=seg.page_number,
                        section_heading=seg.section_heading or pending.section_heading,
                        is_table=False,
                    )
                else:
                    merged.append(pending)
                pending = None

            if not seg.is_table and len(seg.text.split()) < min_words:
                pending = seg
            else:
                merged.append(seg)

        if pending is not None:
            if merged and not merged[-1].is_table and merged[-1].page_number == pending.page_number:
                merged[-1] = ParsedSegment(
                    text=f"{merged[-1].text}\n{pending.text}",
                    page_number=merged[-1].page_number,
                    section_heading=merged[-1].section_heading,
                    is_table=False,
                )
            else:
                merged.append(pending)
        return merged

    @staticmethod
    def _flush_page_buffers(
        buffers: dict[tuple[int, str], list[str]],
        segments: list[ParsedSegment],
    ) -> None:
        for (page_no, heading), lines in buffers.items():
            joined = "\n".join(lines).strip()
            if joined:
                segments.append(ParsedSegment(text=joined, page_number=page_no, section_heading=heading))
        buffers.clear()

    @staticmethod
    def _parse_pdf_pypdfium_fallback(path: Path, title: str, reason: str) -> ParsedDocument:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        segments: list[ParsedSegment] = []
        try:
            for idx in range(len(pdf)):
                page = pdf[idx]
                textpage = page.get_textpage()
                text = textpage.get_text_range().strip()
                textpage.close()
                page.close()
                if text:
                    segments.append(ParsedSegment(text=text, page_number=idx + 1))
        finally:
            pdf.close()

        return ParsedDocument(
            title=title,
            file_ext=".pdf",
            segments=segments,
            metadata={"parser": "pypdfium2_fallback", "docling_fallback_reason": reason},
        )
