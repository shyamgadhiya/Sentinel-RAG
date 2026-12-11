from dataclasses import dataclass, field
import hashlib
import re
from typing import Any

from llama_index.core import Document as LlamaDocument
from llama_index.core.node_parser import SentenceSplitter

from app.ingestion.parser import ParsedDocument


_WORD_RE = re.compile(r"\S+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _offline_word_tokenizer(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _offline_sentence_splitter(text: str) -> list[str]:
    parts = _SENTENCE_SPLIT_RE.split(text)
    return [p for p in parts if p]


@dataclass(slots=True)
class ChunkDraft:
    chunk_index: int
    page_number: int
    section_heading: str
    content: str
    content_hash: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


class LlamaIndexChunker:
    """Thin custom chunker built on LlamaIndex Document and SentenceSplitter."""

    def chunk_document(
        self,
        parsed: ParsedDocument,
        *,
        chunk_size: int = 700,
        chunk_overlap: int = 100,
    ) -> list[ChunkDraft]:
        overlap = min(chunk_overlap, max(0, chunk_size - 1))
        splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            tokenizer=_offline_word_tokenizer,
            chunking_tokenizer_fn=_offline_sentence_splitter,
        )

        drafts: list[ChunkDraft] = []
        idx = 0
        for seg in parsed.segments:
            text = seg.text.strip()
            if not text:
                continue

            if seg.is_table and len(_offline_word_tokenizer(text)) <= chunk_size * 2:
                pieces = [text]
            else:
                llama_doc = LlamaDocument(
                    text=text,
                    metadata={
                        "page_number": seg.page_number,
                        "section_heading": seg.section_heading,
                        "is_table": seg.is_table,
                    },
                )
                nodes = splitter.get_nodes_from_documents([llama_doc])
                pieces = [n.get_content().strip() for n in nodes if n.get_content().strip()]

            for piece in pieces:
                content = f"[{seg.section_heading}]\n{piece}" if seg.section_heading else piece
                c_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
                drafts.append(
                    ChunkDraft(
                        chunk_index=idx,
                        page_number=seg.page_number,
                        section_heading=seg.section_heading,
                        content=content,
                        content_hash=c_hash,
                        token_count=len(_offline_word_tokenizer(content)),
                        metadata={"is_table": seg.is_table},
                    )
                )
                idx += 1

        return drafts
