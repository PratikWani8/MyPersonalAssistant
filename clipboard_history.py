"""Smart Clipboard History Manager & Context Quick-Paste for JUGNU.

Maintains a bounded, deduplicated local clipboard history persisted in
clipboard_history.json with pinning (protected from capacity eviction) and
keyword or regex filtering.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


CLIPBOARD_FILE = "clipboard_history.json"
DEFAULT_MAX_ITEMS = 50


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ClipboardItem:
    """Single clipboard snippet record."""
    id: str
    text: str
    pinned: bool = False
    source: str = "copy"
    timestamp: str = field(default_factory=_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "pinned": bool(self.pinned),
            "source": self.source,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClipboardItem":
        return cls(
            id=str(data.get("id") or f"clip_{uuid.uuid4().hex[:8]}"),
            text=str(data.get("text") or ""),
            pinned=bool(data.get("pinned", False)),
            source=str(data.get("source") or "copy"),
            timestamp=str(data.get("timestamp") or _now_iso()),
        )


class ClipboardHistoryManager:
    """Bounded, deduplicated local clipboard store with pinning and search."""

    def __init__(self, filepath: str = CLIPBOARD_FILE, max_items: int = DEFAULT_MAX_ITEMS):
        self.filepath = filepath
        self.max_items = max(1, int(max_items))
        self.items: List[ClipboardItem] = []
        self.load()

    def load(self) -> None:
        self.items = []
        if not os.path.isfile(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw = data.get("items", []) if isinstance(data, dict) else data
            if isinstance(raw, list):
                seen = set()
                for entry in raw:
                    if isinstance(entry, dict) and str(entry.get("text") or "").strip():
                        item = ClipboardItem.from_dict(entry)
                        if item.text not in seen:
                            seen.add(item.text)
                            self.items.append(item)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            self.items = []

    def save(self) -> None:
        parent = os.path.dirname(self.filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump({"items": [i.to_dict() for i in self.items]}, f, indent=2, ensure_ascii=False)

    def _evict_if_needed(self) -> None:
        """Evict oldest unpinned entries first to honor max_items capacity."""
        while len(self.items) > self.max_items:
            unpinned_idx = next(
                (idx for idx in range(len(self.items) - 1, -1, -1) if not self.items[idx].pinned),
                None,
            )
            if unpinned_idx is not None:
                self.items.pop(unpinned_idx)
            else:
                self.items.pop()

    def add(self, text: str, pinned: bool = False, source: str = "copy") -> Optional[ClipboardItem]:
        """Record non-empty text, deduplicating identical entries and moving latest to top."""
        if not isinstance(text, str) or not text.strip():
            return None

        now = _now_iso()
        existing = next((item for item in self.items if item.text == text), None)
        if existing is not None:
            self.items.remove(existing)
            existing.timestamp = now
            existing.source = source or existing.source
            if pinned:
                existing.pinned = True
            self.items.insert(0, existing)
            self.save()
            return existing

        item = ClipboardItem(
            id=f"clip_{uuid.uuid4().hex[:8]}",
            text=text,
            pinned=bool(pinned),
            source=source or "copy",
            timestamp=now,
        )
        self.items.insert(0, item)
        self._evict_if_needed()
        self.save()
        return item

    def get_item(self, key: str) -> Optional[ClipboardItem]:
        target = (key or "").strip().lower()
        for item in self.items:
            if item.id.lower() == target:
                return item
        return None

    def toggle_pin(self, item_id: str) -> ClipboardItem:
        item = self.get_item(item_id)
        if item is None:
            raise KeyError(f"Clipboard item '{item_id}' not found.")
        item.pinned = not item.pinned
        self.save()
        return item

    def delete(self, item_id: str) -> bool:
        item = self.get_item(item_id)
        if item is None:
            return False
        self.items.remove(item)
        self.save()
        return True

    def clear(self, keep_pinned: bool = True) -> int:
        before = len(self.items)
        self.items = [i for i in self.items if i.pinned] if keep_pinned else []
        self.save()
        return before - len(self.items)

    def list_items(self, query: Optional[str] = None, use_regex: bool = False) -> List[ClipboardItem]:
        """Return pinned-first items matching optional keyword or regex filter."""
        pinned = [i for i in self.items if i.pinned]
        regular = [i for i in self.items if not i.pinned]
        ordered = pinned + regular
        if not query or not query.strip():
            return ordered

        q = query.strip()
        if use_regex:
            try:
                pat = re.compile(q, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern: {exc}") from exc
            return [i for i in ordered if pat.search(i.text)]
        q_low = q.lower()
        return [i for i in ordered if q_low in i.text.lower()]
