"""Local HTML & Documentation Reader with Citation Grounding for JUGNU.

Parses local .html files or explicit HTTP/HTTPS documentation URLs into clean
structured Markdown, strips boilerplate (navigation, scripts, styles, ads),
and splits content into numbered citation chunks ([Doc #1], [Doc #2], ...).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import List, Optional
from urllib.parse import unquote, urlparse

import requests


_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "aside", "iframe", "template", "form", "button"}
_BLOCK_BREAK_TAGS = {"p", "div", "section", "article", "main", "blockquote", "tr", "hr"}
_BOILERPLATE_ATTR_RE = re.compile(
    r"\b(?:nav|navbar|menu|footer|sidebar|advert|ad-slot|ads|banner|cookie|popup|promo|breadcrumb|social-share)\b",
    re.IGNORECASE,
)


class _MarkdownHTMLParser(HTMLParser):
    """Dependency-free HTML-to-Markdown parser stripping navigation/scripts/ads."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.title: str = ""
        self._in_title = False
        self._skip_depth = 0
        self._skip_tag_stack: List[str] = []
        self._in_pre = False
        self._in_code = False
        self._link_href: Optional[str] = None
        self._link_buf: List[str] = []

    def _is_boilerplate_attrs(self, attrs_dict: dict) -> bool:
        cls = attrs_dict.get("class", "") or ""
        eid = attrs_dict.get("id", "") or ""
        role = (attrs_dict.get("role", "") or "").lower()
        if role in ("navigation", "banner", "contentinfo", "complementary"):
            return True
        return bool(_BOILERPLATE_ATTR_RE.search(f"{cls} {eid}"))

    def handle_starttag(self, tag: str, attrs):
        tag = tag.lower()
        attrs_dict = {k.lower(): (v or "") for k, v in attrs}

        if self._skip_depth > 0:
            self._skip_depth += 1
            self._skip_tag_stack.append(tag)
            return

        if tag in _SKIP_TAGS or (tag not in ("html", "body", "main", "article") and self._is_boilerplate_attrs(attrs_dict)):
            self._skip_depth = 1
            self._skip_tag_stack.append(tag)
            return

        if tag == "title":
            self._in_title = True
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(tag[1])
            self.parts.append(f"\n\n{'#' * level} ")
        elif tag == "pre":
            self._in_pre = True
            self.parts.append("\n\n```\n")
        elif tag == "code":
            self._in_code = True
            if not self._in_pre:
                self.parts.append("`")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag == "br":
            self.parts.append("\n")
        elif tag in ("strong", "b"):
            self.parts.append("**")
        elif tag in ("em", "i"):
            self.parts.append("*")
        elif tag == "a":
            href = attrs_dict.get("href", "").strip()
            if href and not href.startswith(("#", "javascript:")):
                self._link_href = href
                self._link_buf = []
        elif tag in _BLOCK_BREAK_TAGS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str):
        tag = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth -= 1
            if self._skip_tag_stack:
                self._skip_tag_stack.pop()
            return

        if tag == "title":
            self._in_title = False
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.parts.append("\n\n")
        elif tag == "pre":
            self._in_pre = False
            self.parts.append("\n```\n\n")
        elif tag == "code":
            if not self._in_pre and self._in_code:
                self.parts.append("`")
            self._in_code = False
        elif tag in ("strong", "b"):
            self.parts.append("**")
        elif tag in ("em", "i"):
            self.parts.append("*")
        elif tag == "a" and self._link_href is not None:
            label = "".join(self._link_buf).strip()
            href = self._link_href
            self._link_href = None
            self._link_buf = []
            if label:
                self.parts.append(f"[{label}]({href})")
        elif tag in _BLOCK_BREAK_TAGS:
            self.parts.append("\n\n")

    def handle_data(self, data: str):
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title += data
            return
        if self._link_href is not None:
            self._link_buf.append(data)
            return
        if self._in_pre:
            self.parts.append(data)
        else:
            collapsed = re.sub(r"[ \t\r\n]+", " ", data)
            if collapsed:
                self.parts.append(collapsed)


def html_to_markdown(html: str) -> tuple[str, str]:
    """Convert raw HTML into (title, clean_markdown)."""
    parser = _MarkdownHTMLParser()
    parser.feed(html or "")
    parser.close()
    raw_md = "".join(parser.parts)
    # Clean spacing around newlines without altering preformatted spaces
    lines = [line.rstrip() for line in raw_md.splitlines()]
    cleaned_lines: List[str] = []
    blank_run = 0
    for line in lines:
        if not line.strip():
            blank_run += 1
            if blank_run <= 1 and cleaned_lines:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line.lstrip() if not line.startswith((" ", "\t")) else line)
    return parser.title.strip(), "\n".join(cleaned_lines).strip()


@dataclass(frozen=True)
class DocChunk:
    """A numbered documentation chunk ready for grounded citation."""
    index: int
    heading: str
    text: str

    @property
    def citation_id(self) -> str:
        return f"[Doc #{self.index}]"


def chunk_markdown(markdown: str, max_chars: int = 1200) -> List[DocChunk]:
    """Split structured Markdown into numbered citation chunks ([Doc #1], [Doc #2], ...)."""
    text = (markdown or "").strip()
    if not text:
        return []

    paragraphs = re.split(r"\n{2,}", text)
    chunks: List[DocChunk] = []
    current_parts: List[str] = []
    current_len = 0
    current_heading = "Overview"

    def flush():
        nonlocal current_parts, current_len
        body = "\n\n".join(current_parts).strip()
        if body:
            chunks.append(DocChunk(index=len(chunks) + 1, heading=current_heading, text=body))
        current_parts = []
        current_len = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        is_heading = bool(re.match(r"^#{1,6}\s+", para))
        if is_heading and current_parts:
            flush()
        if is_heading:
            current_heading = re.sub(r"^#{1,6}\s+", "", para).splitlines()[0].strip()

        if len(para) > max_chars:
            if current_parts:
                flush()
            for start in range(0, len(para), max_chars):
                chunks.append(DocChunk(
                    index=len(chunks) + 1,
                    heading=current_heading,
                    text=para[start:start + max_chars].strip(),
                ))
            continue

        if current_len + len(para) + 2 > max_chars and current_parts:
            flush()
        current_parts.append(para)
        current_len += len(para) + 2

    if current_parts:
        flush()
    return chunks


@dataclass
class WebDocument:
    """Parsed documentation source with structured Markdown and numbered chunks."""
    source: str
    title: str
    markdown: str
    chunks: List[DocChunk] = field(default_factory=list)

    def select_chunks(self, query: Optional[str] = None, max_chunks: int = 6) -> List[DocChunk]:
        if len(self.chunks) <= max_chunks or not (query and query.strip()):
            return self.chunks[:max_chunks]
        q_words = set(re.findall(r"[a-z0-9_]{3,}", query.lower()))
        if not q_words:
            return self.chunks[:max_chunks]
        scored = []
        for ch in self.chunks:
            hay = f"{ch.heading} {ch.text}".lower()
            score = sum(1 for w in q_words if w in hay)
            scored.append((score, -ch.index, ch))
        scored.sort(reverse=True)
        top = sorted([item[2] for item in scored[:max_chunks]], key=lambda c: c.index)
        return top

    def format_context(self, query: Optional[str] = None, max_chunks: int = 6) -> str:
        selected = self.select_chunks(query=query, max_chunks=max_chunks)
        if not selected:
            return ""
        header = (
            f"Documentation Context ({self.title or self.source}):\n"
            "Answer strictly grounded in the excerpts below and cite exact sections like [Doc #1], [Doc #2].\n\n"
        )
        body = "\n\n".join(f"{ch.citation_id} ({ch.heading})\n{ch.text}" for ch in selected)
        return header + body


def read_document(path_or_url: str, timeout: int = 10, max_chunk_chars: int = 1200) -> WebDocument:
    """Load and parse a local HTML file or explicit HTTP/HTTPS URL into a WebDocument."""
    raw_ref = (path_or_url or "").strip()
    if not raw_ref:
        raise ValueError("Please provide a local HTML file path or URL.")

    parsed = urlparse(raw_ref)
    if parsed.scheme in ("http", "https"):
        if not parsed.netloc:
            raise ValueError(f"Invalid URL: '{raw_ref}'.")
        try:
            res = requests.get(raw_ref, timeout=timeout, headers={"User-Agent": "JUGNU-DocReader/1.0"})
            res.raise_for_status()
            html = res.text
        except requests.Timeout as exc:
            raise TimeoutError(f"Timed out fetching URL: {raw_ref}") from exc
        except requests.ConnectionError as exc:
            raise ConnectionError(f"Offline or unreachable URL: {raw_ref}") from exc
        except requests.HTTPError as exc:
            raise RuntimeError(f"HTTP error fetching URL ({raw_ref}): {exc}") from exc
        except Exception as exc:
            raise RuntimeError(f"Failed to read URL ({raw_ref}): {exc}") from exc
    elif parsed.scheme == "file" or not parsed.scheme or len(parsed.scheme) == 1:
        if parsed.scheme == "file":
            local_path = unquote(parsed.path)
            if os.name == "nt" and re.match(r"^/[A-Za-z]:", local_path):
                local_path = local_path[1:]
        else:
            local_path = raw_ref
        if not os.path.isfile(local_path):
            raise FileNotFoundError(f"Local HTML file not found: {local_path}")
        with open(local_path, "r", encoding="utf-8", errors="replace") as f:
            html = f.read()
    else:
        raise ValueError(f"Unsupported scheme '{parsed.scheme}'. Use a local path or http/https URL.")

    title, md = html_to_markdown(html)
    chunks = chunk_markdown(md, max_chars=max_chunk_chars)
    return WebDocument(
        source=raw_ref,
        title=title or os.path.basename(raw_ref) or raw_ref,
        markdown=md,
        chunks=chunks,
    )
