"""Workspace Profiles & Project-Scoped Context Switching for JUGNU.

Manages named workspace profiles persisted in workspaces.json, each storing:
- name, default_model, persona_id, temperature, num_ctx, pinned_notes
"""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


WORKSPACES_FILE = "workspaces.json"


@dataclass
class WorkspaceProfile:
    """Named workspace profile bundling model, persona, decoding, and context notes."""
    id: str
    name: str
    default_model: str = ""
    persona_id: str = "default"
    temperature: float = 0.6
    num_ctx: int = 4096
    pinned_notes: str = ""
    is_builtin: bool = False

    def validate(self) -> Tuple[bool, Optional[str]]:
        name = (self.name or "").strip()
        if not name:
            return False, "Workspace 'name' cannot be empty."
        if len(name) > 60:
            return False, "Workspace 'name' cannot exceed 60 characters."
        if not (self.persona_id or "").strip():
            return False, "Workspace 'persona_id' cannot be empty."
        try:
            temp = float(self.temperature)
            if not (0.0 <= temp <= 2.0):
                return False, "Workspace 'temperature' must be between 0.0 and 2.0."
        except (TypeError, ValueError):
            return False, "Workspace 'temperature' must be a valid number."
        try:
            ctx = int(self.num_ctx)
            if ctx < 512 or ctx > 131072:
                return False, "Workspace 'num_ctx' must be between 512 and 131072."
        except (TypeError, ValueError):
            return False, "Workspace 'num_ctx' must be an integer."
        return True, None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name.strip(),
            "default_model": (self.default_model or "").strip(),
            "persona_id": (self.persona_id or "default").strip(),
            "temperature": round(float(self.temperature), 2),
            "num_ctx": int(self.num_ctx),
            "pinned_notes": (self.pinned_notes or "").strip(),
            "is_builtin": bool(self.is_builtin),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkspaceProfile":
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:8]),
            name=str(data.get("name") or "Workspace").strip(),
            default_model=str(data.get("default_model") or "").strip(),
            persona_id=str(data.get("persona_id") or "default").strip(),
            temperature=float(data.get("temperature", 0.6)),
            num_ctx=int(data.get("num_ctx", 4096)),
            pinned_notes=str(data.get("pinned_notes") or "").strip(),
            is_builtin=bool(data.get("is_builtin", False)),
        )

    def format_context_notes(self) -> str:
        notes = (self.pinned_notes or "").strip()
        if not notes:
            return ""
        return f"Workspace Context ({self.name}):\nPinned Project Notes:\n{notes}"


BUILTIN_WORKSPACES: List[WorkspaceProfile] = [
    WorkspaceProfile(
        id="general",
        name="General",
        default_model="",
        persona_id="default",
        temperature=0.6,
        num_ctx=4096,
        pinned_notes="",
        is_builtin=True,
    ),
    WorkspaceProfile(
        id="python_coding",
        name="Python Coding",
        default_model="",
        persona_id="python_architect",
        temperature=0.25,
        num_ctx=8192,
        pinned_notes="Follow PEP 8, use type annotations, and include concise pytest verification.",
        is_builtin=True,
    ),
    WorkspaceProfile(
        id="academic_study",
        name="Academic Study",
        default_model="",
        persona_id="socratic_teacher",
        temperature=0.5,
        num_ctx=8192,
        pinned_notes="Explain concepts step by step with concrete examples and check understanding.",
        is_builtin=True,
    ),
    WorkspaceProfile(
        id="technical_writing",
        name="Technical Writing",
        default_model="",
        persona_id="writing_tutor",
        temperature=0.4,
        num_ctx=8192,
        pinned_notes="Keep documentation structured, active-voice, concise, and technically accurate.",
        is_builtin=True,
    ),
]


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or uuid.uuid4().hex[:8]


class WorkspaceManager:
    """CRUD, switching, validation, and local JSON persistence for workspace profiles."""

    def __init__(self, filepath: str = WORKSPACES_FILE):
        self.filepath = filepath
        self.profiles: List[WorkspaceProfile] = []
        self.active_profile_id: str = "general"
        self.load()

    def load(self) -> None:
        raw_profiles: List[WorkspaceProfile] = []
        loaded_active = "general"

        if os.path.isfile(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    loaded_active = str(data.get("active_profile_id") or "general")
                    for item in data.get("profiles", []):
                        if isinstance(item, dict):
                            try:
                                prof = WorkspaceProfile.from_dict(item)
                                ok, _ = prof.validate()
                                if ok:
                                    raw_profiles.append(prof)
                            except (TypeError, ValueError):
                                continue
            except (OSError, json.JSONDecodeError):
                pass

        by_id: Dict[str, WorkspaceProfile] = {p.id: p for p in raw_profiles}
        ordered: List[WorkspaceProfile] = []
        for builtin in BUILTIN_WORKSPACES:
            if builtin.id in by_id:
                ordered.append(by_id.pop(builtin.id))
            else:
                ordered.append(WorkspaceProfile.from_dict(builtin.to_dict()))
        ordered.extend(by_id.values())

        self.profiles = ordered
        if any(p.id == loaded_active for p in self.profiles):
            self.active_profile_id = loaded_active
        else:
            self.active_profile_id = self.profiles[0].id
        self.save()

    def save(self) -> None:
        payload = {
            "active_profile_id": self.active_profile_id,
            "profiles": [p.to_dict() for p in self.profiles],
        }
        parent = os.path.dirname(self.filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def list_profiles(self) -> List[WorkspaceProfile]:
        return list(self.profiles)

    def get_profile(self, name_or_id: str) -> Optional[WorkspaceProfile]:
        target = (name_or_id or "").strip().lower()
        if not target:
            return None
        for prof in self.profiles:
            if prof.id.lower() == target or prof.name.lower() == target:
                return prof
        return None

    def get_active_profile(self) -> WorkspaceProfile:
        prof = self.get_profile(self.active_profile_id)
        return prof or self.profiles[0]

    def switch_profile(self, name_or_id: str) -> WorkspaceProfile:
        prof = self.get_profile(name_or_id)
        if prof is None:
            raise ValueError(f"Workspace profile '{name_or_id}' not found.")
        self.active_profile_id = prof.id
        self.save()
        return prof

    def create_profile(
        self,
        name: str,
        default_model: str = "",
        persona_id: str = "default",
        temperature: float = 0.6,
        num_ctx: int = 4096,
        pinned_notes: str = "",
    ) -> WorkspaceProfile:
        clean_name = (name or "").strip()
        if any(p.name.lower() == clean_name.lower() for p in self.profiles):
            raise ValueError(f"Workspace profile '{clean_name}' already exists.")

        base_id = _slugify(clean_name)
        pid = base_id
        suffix = 2
        existing_ids = {p.id.lower() for p in self.profiles}
        while pid.lower() in existing_ids:
            pid = f"{base_id}_{suffix}"
            suffix += 1

        prof = WorkspaceProfile(
            id=pid,
            name=clean_name,
            default_model=(default_model or "").strip(),
            persona_id=(persona_id or "default").strip(),
            temperature=temperature,
            num_ctx=num_ctx,
            pinned_notes=(pinned_notes or "").strip(),
            is_builtin=False,
        )
        ok, err = prof.validate()
        if not ok:
            raise ValueError(err or "Invalid workspace profile.")
        self.profiles.append(prof)
        self.save()
        return prof

    def update_profile(
        self,
        name_or_id: str,
        name: Optional[str] = None,
        default_model: Optional[str] = None,
        persona_id: Optional[str] = None,
        temperature: Optional[float] = None,
        num_ctx: Optional[int] = None,
        pinned_notes: Optional[str] = None,
    ) -> WorkspaceProfile:
        existing = self.get_profile(name_or_id)
        if existing is None:
            raise ValueError(f"Workspace profile '{name_or_id}' not found.")

        new_name = existing.name if name is None else name.strip()
        if any(p.id != existing.id and p.name.lower() == new_name.lower() for p in self.profiles):
            raise ValueError(f"Workspace profile '{new_name}' already exists.")

        candidate = WorkspaceProfile(
            id=existing.id,
            name=new_name,
            default_model=existing.default_model if default_model is None else default_model.strip(),
            persona_id=existing.persona_id if persona_id is None else persona_id.strip(),
            temperature=existing.temperature if temperature is None else temperature,
            num_ctx=existing.num_ctx if num_ctx is None else num_ctx,
            pinned_notes=existing.pinned_notes if pinned_notes is None else pinned_notes.strip(),
            is_builtin=existing.is_builtin,
        )
        ok, err = candidate.validate()
        if not ok:
            raise ValueError(err or "Invalid workspace profile.")

        idx = self.profiles.index(existing)
        self.profiles[idx] = candidate
        self.save()
        return candidate

    def delete_profile(self, name_or_id: str) -> bool:
        prof = self.get_profile(name_or_id)
        if prof is None:
            return False
        if prof.is_builtin:
            raise ValueError(f"Built-in workspace profile '{prof.name}' cannot be deleted.")
        self.profiles.remove(prof)
        if self.active_profile_id == prof.id:
            self.active_profile_id = self.profiles[0].id
        self.save()
        return True
