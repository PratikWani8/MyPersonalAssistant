"""Cross-Conversation Long-Term User Memory Graph & Auto-Recall Engine for JUGNU.

Stores structured memory facts in memories.json, sanitizes/blocks PII &
secrets via PIIGuard before disk persistence, deduplicates & updates
conflicting facts, and ranks relevant memories using keyword relevance,
pin priority, and recency decay.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pii_guard import PIIGuard


MEMORIES_FILE = "memories.json"
_HIGH_RISK_PII = {"PRIVATE_KEY", "JWT", "AWS_KEY", "API_KEY", "AUTH_TOKEN", "SECRET", "SSN"}
_TOKEN_RE = re.compile(r"[a-z0-9_+#.-]{2,}", re.IGNORECASE)
_STOPWORDS = {"the", "and", "for", "with", "that", "this", "are", "was", "have", "use", "using", "my", "our"}
_AUTO_FACT_PATTERNS = [
    (re.compile(r"(?i)^remember(?:\s+that)?\s+(.+)$"), "preference"),
    (re.compile(r"(?i)\b(?:i\s+prefer|please\s+always\s+use|always\s+use)\s+([^.;!\n]{4,120})"), "preference"),
    (re.compile(r"(?i)\b(?:my\s+(?:tech\s+)?stack\s+is|our\s+stack\s+is|we\s+use)\s+([^.;!\n]{3,120})"), "tech_stack"),
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tokens(text: str) -> set[str]:
    out = set()
    for raw in _TOKEN_RE.findall(text or ""):
        low = raw.lower()
        if low in _STOPWORDS:
            continue
        out.add(low)
        if len(low) > 4 and low.endswith("s") and not low.endswith("ss"):
            out.add(low[:-1])
    return out


def _subject_key(fact: str) -> Optional[str]:
    """Extract conflict-detection key like 'db:' or 'preferred editor' from a fact."""
    stripped = (fact or "").strip()
    if ":" in stripped and stripped.index(":") <= 32:
        return stripped[:stripped.index(":")].strip().lower()
    m = re.match(r"(?i)^(?:my|our|the)\s+([a-z0-9_ ]{3,28}?)\s+(?:is|are)\s+", stripped)
    if m:
        return m.group(1).strip().lower()
    return None


@dataclass
class MemoryEntry:
    """Single structured long-term memory entry."""
    id: str
    fact: str
    category: str = "general"
    confidence: float = 0.9
    source_chat_id: str = ""
    created_at: str = field(default_factory=_now_iso)
    last_used_at: str = field(default_factory=_now_iso)
    pinned: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "fact": self.fact,
            "confidence": round(float(self.confidence), 2),
            "source_chat_id": self.source_chat_id,
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
            "pinned": bool(self.pinned),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryEntry":
        now = _now_iso()
        return cls(
            id=str(data.get("id") or f"mem_{uuid.uuid4().hex[:8]}"),
            category=str(data.get("category") or "general").strip() or "general",
            fact=str(data.get("fact") or "").strip(),
            confidence=float(data.get("confidence", 0.9)),
            source_chat_id=str(data.get("source_chat_id") or ""),
            created_at=str(data.get("created_at") or now),
            last_used_at=str(data.get("last_used_at") or now),
            pinned=bool(data.get("pinned", False)),
        )


class MemoryStore:
    """Persistent long-term user memory manager with PII sanitization & relevance recall."""

    def __init__(self, filepath: str = MEMORIES_FILE, guard: Optional[PIIGuard] = None):
        self.filepath = filepath
        self.guard = guard or PIIGuard(mode="redact")
        self.enabled: bool = True
        self.memories: List[MemoryEntry] = []
        self.load()

    def load(self) -> None:
        if not os.path.isfile(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                self.enabled = bool(data.get("enabled", True))
                raw = data.get("memories", [])
                if isinstance(raw, list):
                    self.memories = [
                        MemoryEntry.from_dict(m)
                        for m in raw
                        if isinstance(m, dict) and str(m.get("fact") or "").strip()
                    ]
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            self.memories = []

    def save(self) -> None:
        parent = os.path.dirname(self.filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "enabled": bool(self.enabled),
            "memories": [m.to_dict() for m in self.memories],
        }
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def sanitize_fact(self, fact: str) -> str:
        """Block secrets/API keys and redact inline contact PII before disk storage."""
        clean = (fact or "").strip()
        if not clean:
            raise ValueError("Memory fact cannot be empty.")
        res = self.guard.redact(clean)
        if res.has_pii:
            detected_types = {m.entity_type for m in res.matches}
            if detected_types & _HIGH_RISK_PII:
                types_list = ", ".join(sorted(detected_types & _HIGH_RISK_PII))
                raise ValueError(f"Blocked storing sensitive secret ({types_list}) in long-term memory.")
            return res.redacted_text.strip()
        return clean

    def set_enabled(self, enabled: bool) -> bool:
        self.enabled = bool(enabled)
        self.save()
        return self.enabled

    def _find_conflict_or_duplicate(self, fact: str, category: str) -> Optional[MemoryEntry]:
        new_toks = _tokens(fact)
        subj = _subject_key(fact)
        low = fact.lower()
        for existing in self.memories:
            if existing.fact.lower() == low:
                return existing
            if subj and _subject_key(existing.fact) == subj:
                return existing
            if existing.category == category and new_toks:
                old_toks = _tokens(existing.fact)
                if old_toks:
                    jaccard = len(new_toks & old_toks) / len(new_toks | old_toks)
                    if jaccard >= 0.72:
                        return existing
        return None

    def remember(
        self,
        fact: str,
        category: str = "general",
        confidence: float = 0.9,
        source_chat_id: str = "",
        pinned: bool = False,
    ) -> MemoryEntry:
        """Sanitize, deduplicate/update conflicts, and persist a memory entry."""
        safe_fact = self.sanitize_fact(fact)
        cat = (category or "general").strip().lower() or "general"
        now = _now_iso()

        existing = self._find_conflict_or_duplicate(safe_fact, cat)
        if existing is not None:
            existing.fact = safe_fact
            existing.category = cat
            existing.confidence = max(existing.confidence, float(confidence))
            existing.last_used_at = now
            if source_chat_id:
                existing.source_chat_id = source_chat_id
            if pinned:
                existing.pinned = True
            self.save()
            return existing

        entry = MemoryEntry(
            id=f"mem_{uuid.uuid4().hex[:8]}",
            category=cat,
            fact=safe_fact,
            confidence=confidence,
            source_chat_id=source_chat_id,
            created_at=now,
            last_used_at=now,
            pinned=bool(pinned),
        )
        self.memories.append(entry)
        self.save()
        return entry

    def extract_from_text(self, user_text: str, source_chat_id: str = "") -> List[MemoryEntry]:
        """Auto-extract explicit user preference/stack statements safely if enabled."""
        if not self.enabled or not (user_text or "").strip():
            return []
        stored: List[MemoryEntry] = []
        raw = user_text.strip()
        for pat, cat in _AUTO_FACT_PATTERNS:
            m = pat.search(raw)
            if m:
                candidate = m.group(0).strip() if cat != "preference" or "prefer" in pat.pattern else m.group(1).strip()
                try:
                    stored.append(self.remember(candidate, category=cat, confidence=0.8, source_chat_id=source_chat_id))
                except ValueError:
                    # Skip candidates containing secrets silently during auto-extraction
                    continue
                break
        return stored

    def list_memories(self, query: Optional[str] = None) -> List[MemoryEntry]:
        items = list(self.memories)
        if query and query.strip():
            q = query.strip().lower()
            items = [m for m in items if q in m.fact.lower() or q in m.category.lower() or q in m.id.lower()]
        items.sort(key=lambda m: (not m.pinned, m.last_used_at), reverse=False)
        return sorted(items, key=lambda m: (1 if m.pinned else 0, m.last_used_at), reverse=True)

    def get_memory(self, key: str) -> Optional[MemoryEntry]:
        target = (key or "").strip().lower()
        for m in self.memories:
            if m.id.lower() == target or m.fact.lower() == target:
                return m
        return None

    def update_memory(
        self,
        mem_id: str,
        fact: Optional[str] = None,
        category: Optional[str] = None,
        pinned: Optional[bool] = None,
    ) -> MemoryEntry:
        entry = self.get_memory(mem_id)
        if entry is None:
            raise KeyError(f"Memory '{mem_id}' not found.")
        if fact is not None:
            entry.fact = self.sanitize_fact(fact)
        if category is not None:
            entry.category = category.strip().lower() or entry.category
        if pinned is not None:
            entry.pinned = bool(pinned)
        entry.last_used_at = _now_iso()
        self.save()
        return entry

    def toggle_pin(self, mem_id: str) -> MemoryEntry:
        entry = self.get_memory(mem_id)
        if entry is None:
            raise KeyError(f"Memory '{mem_id}' not found.")
        entry.pinned = not entry.pinned
        self.save()
        return entry

    def forget(self, mem_id: str) -> bool:
        entry = self.get_memory(mem_id)
        if entry is None:
            return False
        self.memories.remove(entry)
        self.save()
        return True

    def clear(self) -> int:
        count = len(self.memories)
        self.memories = []
        self.save()
        return count

    def recall(self, query: str, top_k: int = 4) -> List[MemoryEntry]:
        """Rank memories by keyword relevance + pin boost + recency decay."""
        if not self.enabled or not self.memories:
            return []
        q_toks = _tokens(query)
        now = datetime.now(timezone.utc)
        scored = []
        for idx, m in enumerate(self.memories):
            m_toks = _tokens(f"{m.category} {m.fact}")
            overlap = len(q_toks & m_toks) / max(len(q_toks), 1) if q_toks else 0.0
            try:
                ts = datetime.fromisoformat(m.last_used_at)
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                days_old = max(0.0, (now - ts).total_seconds() / 86400.0)
            except ValueError:
                days_old = 30.0
            recency = 0.2 / (1.0 + days_old)
            pin_boost = 0.35 if m.pinned else 0.0
            total = overlap * 0.65 + pin_boost + recency + 0.05 * float(m.confidence)
            if overlap > 0.0 or m.pinned or not q_toks:
                scored.append((total, idx, m))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen = [item[2] for item in scored[:max(1, top_k)]]
        if chosen:
            now_str = _now_iso()
            for item in chosen:
                item.last_used_at = now_str
            self.save()
        return chosen

    def format_context(self, query: str, top_k: int = 4) -> str:
        items = self.recall(query, top_k=top_k)
        if not items:
            return ""
        lines = [f"- [{m.category}] {m.fact}" for m in items]
        return "Long-Term User Memory:\n" + "\n".join(lines)
