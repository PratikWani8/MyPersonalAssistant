"""Quick JSON-backed scratchpad notes manager with tagging, pinning, and search."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ScratchpadManager:
    """Manage local scratchpad notes persisted to a JSON file."""

    def __init__(self, storage_path: str | Path = "scratchpad_notes.json") -> None:
        self.storage_path = Path(storage_path)
        self.notes: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if not self.storage_path.exists():
            return []
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_path.write_text(
            json.dumps(self.notes, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def add_note(
        self,
        title: str,
        content: str,
        tags: list[str] | None = None,
        pinned: bool = False,
    ) -> dict[str, Any]:
        """Create and persist a new scratchpad note."""
        clean_title = (title or "").strip() or "Untitled Note"
        clean_content = (content or "").strip()
        if not clean_content:
            raise ValueError("Note content cannot be empty")

        clean_tags = sorted({t.strip().lower() for t in (tags or []) if isinstance(t, str) and t.strip()})
        now = datetime.now(timezone.utc).isoformat()
        note = {
            "id": uuid.uuid4().hex[:8],
            "title": clean_title,
            "content": clean_content,
            "tags": clean_tags,
            "pinned": bool(pinned),
            "created_at": now,
            "updated_at": now,
        }
        self.notes.append(note)
        self._save()
        return note

    def list_notes(self, tag: str | None = None) -> list[dict[str, Any]]:
        """Return notes sorted with pinned notes first, optionally filtered by tag."""
        items = self.notes
        if tag and tag.strip():
            target = tag.strip().lower()
            items = [n for n in items if target in n.get("tags", [])]
        return sorted(items, key=lambda n: (not n.get("pinned", False), n.get("updated_at", "")), reverse=False)

    def search_notes(self, query: str) -> list[dict[str, Any]]:
        """Search notes case-insensitively across title, content, and tags."""
        q = (query or "").strip().lower()
        if not q:
            return self.list_notes()
        return [
            n
            for n in self.list_notes()
            if q in n.get("title", "").lower()
            or q in n.get("content", "").lower()
            or any(q in t for t in n.get("tags", []))
        ]

    def toggle_pin(self, note_id: str) -> bool:
        """Toggle the pinned state of a note by ID. Returns True if found."""
        for note in self.notes:
            if note.get("id") == note_id:
                note["pinned"] = not note.get("pinned", False)
                note["updated_at"] = datetime.now(timezone.utc).isoformat()
                self._save()
                return True
        return False

    def delete_note(self, note_id: str) -> bool:
        """Delete a note by ID. Returns True if deleted."""
        before = len(self.notes)
        self.notes = [n for n in self.notes if n.get("id") != note_id]
        if len(self.notes) < before:
            self._save()
            return True
        return False
