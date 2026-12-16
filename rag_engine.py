"""Local Semantic Vector Knowledge Base & Multi-Document RAG Engine for JUGNU.

Recursively ingests .md, .txt, .py, .json, and .csv files into chunked records
persisted locally in rag_index.json with content-hash incremental re-indexing,
optional Ollama embeddings via core.embed_texts(), automatic BM25/TF-IDF
lexical fallback, and [KB #1], [KB #2] citation grounding.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from core import embed_texts


RAG_INDEX_FILE = "rag_index.json"
SUPPORTED_EXTENSIONS = {".md", ".txt", ".py", ".json", ".csv"}
IGNORE_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache"}
_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}", re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, dot / (na * nb))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def chunk_file_content(text: str, source_name: str, max_chars: int = 900) -> List[Dict[str, Any]]:
    """Split file content into overlapping-safe chunks tracking section & line numbers."""
    lines = (text or "").splitlines()
    if not lines:
        return []

    ext = os.path.splitext(source_name)[1].lower()
    chunks: List[Dict[str, Any]] = []
    current_lines: List[str] = []
    start_line = 1
    current_len = 0
    current_section = os.path.basename(source_name)

    def flush(end_line_no: int) -> None:
        nonlocal current_lines, current_len
        body = "\n".join(current_lines).strip()
        if body:
            chunks.append({
                "section": current_section,
                "start_line": start_line,
                "end_line": end_line_no,
                "text": body,
            })
        current_lines = []
        current_len = 0

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        is_boundary = False
        if ext == ".md" and re.match(r"^#{1,4}\s+\S+", stripped):
            is_boundary = True
            new_sec = re.sub(r"^#{1,4}\s+", "", stripped)
        elif ext == ".py" and re.match(r"^(?:def|async\s+def|class)\s+[A-Za-z_]\w*", stripped):
            is_boundary = True
            new_sec = stripped.split("(", 1)[0].split(":", 1)[0].strip()
        else:
            new_sec = current_section

        if is_boundary and current_lines:
            flush(lineno - 1)
            start_line = lineno
        if is_boundary:
            current_section = new_sec

        if not current_lines:
            start_line = lineno

        # Guard single oversized lines
        if len(line) > max_chars:
            if current_lines:
                flush(lineno - 1)
            for offset in range(0, len(line), max_chars):
                chunks.append({
                    "section": current_section,
                    "start_line": lineno,
                    "end_line": lineno,
                    "text": line[offset:offset + max_chars],
                })
            start_line = lineno + 1
            continue

        if current_len + len(line) + 1 > max_chars and current_lines:
            flush(lineno - 1)
            start_line = lineno

        current_lines.append(line)
        current_len += len(line) + 1

    if current_lines:
        flush(len(lines))
    return chunks


@dataclass
class RAGChunk:
    id: str
    collection: str
    file_path: str
    file_hash: str
    section: str
    start_line: int
    end_line: int
    text: str
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "collection": self.collection,
            "file_path": self.file_path,
            "file_hash": self.file_hash,
            "section": self.section,
            "start_line": int(self.start_line),
            "end_line": int(self.end_line),
            "text": self.text,
            "embedding": self.embedding,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RAGChunk":
        emb = data.get("embedding")
        return cls(
            id=str(data.get("id", "")),
            collection=str(data.get("collection", "default")),
            file_path=str(data.get("file_path", "")),
            file_hash=str(data.get("file_hash", "")),
            section=str(data.get("section", "")),
            start_line=int(data.get("start_line", 1)),
            end_line=int(data.get("end_line", 1)),
            text=str(data.get("text", "")),
            embedding=[float(x) for x in emb] if isinstance(emb, list) else None,
        )


@dataclass
class RAGSearchResult:
    rank: int
    chunk: RAGChunk
    score: float
    semantic_score: float = 0.0
    lexical_score: float = 0.0

    @property
    def citation_id(self) -> str:
        return f"[KB #{self.rank}]"

    @property
    def source_label(self) -> str:
        name = os.path.basename(self.chunk.file_path) or self.chunk.file_path
        return f"{name}:L{self.chunk.start_line}-{self.chunk.end_line} | {self.chunk.section}"


class RAGEngine:
    """Offline multi-document Knowledge Base with incremental hash indexing and hybrid RAG."""

    def __init__(self, index_path: str = RAG_INDEX_FILE, embed_model: Optional[str] = None):
        self.index_path = index_path
        self.embed_model = embed_model
        self.chunks: List[RAGChunk] = []
        self.file_hashes: Dict[str, Dict[str, str]] = {}  # collection -> {norm_path: sha256}
        self.load()

    def load(self) -> None:
        if not os.path.isfile(self.index_path):
            return
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                raw_hashes = data.get("file_hashes", {})
                if isinstance(raw_hashes, dict):
                    self.file_hashes = {
                        str(col): {str(k): str(v) for k, v in fdict.items()}
                        for col, fdict in raw_hashes.items()
                        if isinstance(fdict, dict)
                    }
                raw_chunks = data.get("chunks", [])
                if isinstance(raw_chunks, list):
                    self.chunks = [RAGChunk.from_dict(c) for c in raw_chunks if isinstance(c, dict)]
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            self.chunks = []
            self.file_hashes = {}

    def save(self) -> None:
        parent = os.path.dirname(self.index_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "file_hashes": self.file_hashes,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def list_collections(self) -> List[str]:
        cols = sorted({c.collection for c in self.chunks} | set(self.file_hashes.keys()))
        return cols

    def stats(self, collection: Optional[str] = None) -> Dict[str, Any]:
        target_chunks = [c for c in self.chunks if not collection or c.collection == collection]
        files = {c.file_path for c in target_chunks}
        embedded = sum(1 for c in target_chunks if c.embedding)
        return {
            "collections": self.list_collections(),
            "files": len(files),
            "chunks": len(target_chunks),
            "embedded_chunks": embedded,
        }

    def clear(self, collection: Optional[str] = None) -> int:
        if collection:
            before = len(self.chunks)
            self.chunks = [c for c in self.chunks if c.collection != collection]
            self.file_hashes.pop(collection, None)
            self.save()
            return before - len(self.chunks)
        removed = len(self.chunks)
        self.chunks = []
        self.file_hashes = {}
        self.save()
        return removed

    def _collect_files(self, path: str) -> List[str]:
        abs_path = os.path.abspath(path)
        if os.path.isfile(abs_path):
            ext = os.path.splitext(abs_path)[1].lower()
            return [abs_path] if ext in SUPPORTED_EXTENSIONS else []
        if not os.path.isdir(abs_path):
            raise FileNotFoundError(f"Path not found: {path}")

        found: List[str] = []
        for root, dirs, files in os.walk(abs_path):
            dirs[:] = sorted(d for d in dirs if d not in IGNORE_DIRS)
            for fname in sorted(files):
                if os.path.splitext(fname)[1].lower() in SUPPORTED_EXTENSIONS:
                    found.append(os.path.join(root, fname))
        return found

    def index_path_source(
        self,
        path: str,
        collection: str = "default",
        use_embeddings: bool = True,
        max_chunk_chars: int = 900,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Recursively ingest supported files with SHA-256 incremental re-indexing."""
        col = (collection or "default").strip() or "default"
        files = self._collect_files(path)
        if not files:
            raise ValueError("No supported files (.md, .txt, .py, .json, .csv) found at path.")

        col_hashes = self.file_hashes.setdefault(col, {})
        abs_target = os.path.abspath(path)

        # Prune deleted files under this indexed directory
        if os.path.isdir(abs_target):
            live_set = {os.path.normcase(os.path.abspath(f)) for f in files}
            prefix = os.path.normcase(abs_target) + os.sep
            stale_paths = [
                p for p in list(col_hashes.keys())
                if (os.path.normcase(p).startswith(prefix) or os.path.normcase(p) == os.path.normcase(abs_target))
                and os.path.normcase(p) not in live_set
            ]
            for stale in stale_paths:
                col_hashes.pop(stale, None)
                self.chunks = [c for c in self.chunks if not (c.collection == col and c.file_path == stale)]

        indexed_files = 0
        skipped_unchanged = 0
        added_chunks = 0
        used_embeddings = False
        embedding_fallback = False

        total = len(files)
        for idx, fpath in enumerate(files, start=1):
            norm_path = os.path.abspath(fpath)
            if progress_cb:
                progress_cb(idx, total, norm_path)
            with open(norm_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            fhash = _sha256_text(content)
            if col_hashes.get(norm_path) == fhash:
                skipped_unchanged += 1
                continue

            # Replace old chunks for this changed file
            self.chunks = [c for c in self.chunks if not (c.collection == col and c.file_path == norm_path)]
            raw_chunks = chunk_file_content(content, norm_path, max_chars=max_chunk_chars)

            vectors: Optional[List[List[float]]] = None
            if use_embeddings and raw_chunks and not embedding_fallback:
                emb_res = embed_texts([c["text"] for c in raw_chunks], model=self.embed_model)
                if emb_res.get("ok") and len(emb_res.get("embeddings", [])) == len(raw_chunks):
                    vectors = emb_res["embeddings"]
                    used_embeddings = True
                else:
                    embedding_fallback = True

            for c_idx, rc in enumerate(raw_chunks):
                cid = _sha256_text(f"{col}:{norm_path}:{fhash}:{c_idx}")[:16]
                vec = vectors[c_idx] if vectors else None
                self.chunks.append(RAGChunk(
                    id=cid,
                    collection=col,
                    file_path=norm_path,
                    file_hash=fhash,
                    section=rc["section"],
                    start_line=rc["start_line"],
                    end_line=rc["end_line"],
                    text=rc["text"],
                    embedding=vec,
                ))
            col_hashes[norm_path] = fhash
            indexed_files += 1
            added_chunks += len(raw_chunks)

        self.save()
        return {
            "collection": col,
            "total_files": total,
            "indexed_files": indexed_files,
            "skipped_unchanged": skipped_unchanged,
            "added_chunks": added_chunks,
            "total_chunks": self.stats(col)["chunks"],
            "mode": "hybrid" if used_embeddings else "lexical_fallback",
        }

    def _bm25_scores(self, query: str, docs: List[RAGChunk]) -> List[float]:
        q_tokens = _tokenize(query)
        if not q_tokens or not docs:
            return [0.0] * len(docs)

        doc_tokens = [_tokenize(f"{d.section} {os.path.basename(d.file_path)} {d.text}") for d in docs]
        n_docs = len(docs)
        avgdl = sum(len(toks) for toks in doc_tokens) / max(n_docs, 1)
        df = Counter()
        for toks in doc_tokens:
            for term in set(toks):
                df[term] += 1

        k1, b = 1.5, 0.75
        raw_scores: List[float] = []
        for toks in doc_tokens:
            tf = Counter(toks)
            dl = max(len(toks), 1)
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                freq = tf[qt]
                denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
                score += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-9))
            raw_scores.append(score)

        max_s = max(raw_scores) if raw_scores else 0.0
        return [s / max_s for s in raw_scores] if max_s > 0.0 else raw_scores

    def search(
        self,
        query: str,
        top_k: int = 4,
        collection: Optional[str] = None,
        use_embeddings: bool = True,
    ) -> Dict[str, Any]:
        """Search indexed chunks using hybrid semantic + BM25 or lexical fallback."""
        clean_q = (query or "").strip()
        candidates = [c for c in self.chunks if not collection or c.collection == collection]
        if not clean_q or not candidates:
            return {"mode": "lexical_fallback", "results": []}

        lex_scores = self._bm25_scores(clean_q, candidates)
        query_vec: Optional[List[float]] = None
        if use_embeddings and any(c.embedding for c in candidates):
            emb_res = embed_texts([clean_q], model=self.embed_model)
            if emb_res.get("ok") and emb_res.get("embeddings"):
                query_vec = emb_res["embeddings"][0]

        mode = "hybrid" if query_vec is not None else "lexical_fallback"
        scored: List[Tuple[float, float, float, RAGChunk]] = []
        for idx, chunk in enumerate(candidates):
            lex = lex_scores[idx]
            sem = _cosine_similarity(query_vec, chunk.embedding) if (query_vec and chunk.embedding) else 0.0
            final = (0.65 * sem + 0.35 * lex) if query_vec is not None else lex
            if final > 0.0:
                scored.append((final, sem, lex, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results = [
            RAGSearchResult(rank=r_idx, chunk=item[3], score=round(item[0], 4), semantic_score=round(item[1], 4), lexical_score=round(item[2], 4))
            for r_idx, item in enumerate(scored[:max(1, top_k)], start=1)
        ]
        return {"mode": mode, "results": results}

    def format_context(
        self,
        query: str,
        top_k: int = 4,
        collection: Optional[str] = None,
        use_embeddings: bool = True,
    ) -> str:
        res = self.search(query, top_k=top_k, collection=collection, use_embeddings=use_embeddings)
        items: List[RAGSearchResult] = res["results"]
        if not items:
            return ""
        header = (
            "Knowledge Base Context:\n"
            "Use relevant facts from these retrieved project excerpts and cite sources like [KB #1], [KB #2].\n\n"
        )
        blocks = [f"{item.citation_id} ({item.source_label})\n{item.chunk.text}" for item in items]
        return header + "\n\n".join(blocks)
