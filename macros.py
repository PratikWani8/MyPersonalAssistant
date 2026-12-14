"""Custom Quick-Action Macro Builder for Desktop & CLI in JUGNU.

Stores reusable one-shot macros (id, name, shortcut, prompt_prefix, persona_id,
model) in macros.json, supports {{clipboard}} / {{selection}} single-pass
substitution, and provides validated JSON import/export.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


MACROS_FILE = "macros.json"
_VAR_PATTERN = re.compile(r"\{\{\s*(clipboard|selection)\s*\}\}", re.IGNORECASE)


def shortcut_to_tk_sequence(shortcut: str) -> Optional[str]:
    """Convert a human shortcut string like 'Ctrl+Alt+1' to a Tk event string."""
    raw = (shortcut or "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split("+") if p.strip()]
    if not parts:
        return None
    mod_map = {"ctrl": "Control", "control": "Control", "alt": "Alt", "shift": "Shift"}
    mods: List[str] = []
    for mod in parts[:-1]:
        mapped = mod_map.get(mod.lower())
        if not mapped:
            return None
        mods.append(mapped)
    key = parts[-1]
    if len(key) == 1 and key.isalpha():
        key = key.upper() if "Shift" in mods else key.lower()
    return f"<{'-'.join(mods + [key])}>"


@dataclass
class QuickMacro:
    """Reusable quick-action macro definition."""
    id: str
    name: str
    shortcut: str = ""
    prompt_prefix: str = ""
    persona_id: str = "default"
    model: str = ""
    is_builtin: bool = False

    def validate(self) -> Tuple[bool, Optional[str]]:
        if not (self.name or "").strip():
            return False, "Macro 'name' cannot be empty."
        if len(self.name.strip()) > 60:
            return False, "Macro 'name' cannot exceed 60 characters."
        if not (self.prompt_prefix or "").strip():
            return False, "Macro 'prompt_prefix' cannot be empty."
        if (self.shortcut or "").strip() and shortcut_to_tk_sequence(self.shortcut) is None:
            return False, f"Invalid macro shortcut '{self.shortcut}'."
        return True, None

    def render(self, clipboard: str = "", selection: str = "") -> str:
        """Render prompt_prefix with single-pass {{clipboard}} and {{selection}} substitution."""
        values = {
            "clipboard": "" if clipboard is None else str(clipboard),
            "selection": "" if selection is None else str(selection),
        }
        has_var = bool(_VAR_PATTERN.search(self.prompt_prefix))
        if has_var:
            return _VAR_PATTERN.sub(lambda m: values[m.group(1).lower()], self.prompt_prefix).strip()
        fallback = values["selection"] or values["clipboard"]
        prefix = self.prompt_prefix.strip()
        return f"{prefix}\n\n{fallback}".strip() if fallback else prefix

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name.strip(),
            "shortcut": (self.shortcut or "").strip(),
            "prompt_prefix": self.prompt_prefix.strip(),
            "persona_id": (self.persona_id or "default").strip(),
            "model": (self.model or "").strip(),
            "is_builtin": bool(self.is_builtin),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QuickMacro":
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:8]),
            name=str(data.get("name") or "").strip(),
            shortcut=str(data.get("shortcut") or "").strip(),
            prompt_prefix=str(data.get("prompt_prefix") or "").strip(),
            persona_id=str(data.get("persona_id") or "default").strip(),
            model=str(data.get("model") or "").strip(),
            is_builtin=bool(data.get("is_builtin", False)),
        )


BUILTIN_MACROS: List[QuickMacro] = [
    QuickMacro(
        id="explain_clipboard_error",
        name="Explain Clipboard Error",
        shortcut="Ctrl+Alt+1",
        prompt_prefix="Explain the root cause and exact fix for this error:\n\n{{clipboard}}",
        persona_id="debugger",
        model="",
        is_builtin=True,
    ),
    QuickMacro(
        id="summarize_selection",
        name="Summarize Selection",
        shortcut="Ctrl+Alt+2",
        prompt_prefix="Summarize the key points clearly and concisely:\n\n{{selection}}",
        persona_id="default",
        model="",
        is_builtin=True,
    ),
    QuickMacro(
        id="convert_to_sql",
        name="Convert to SQL",
        shortcut="Ctrl+Alt+3",
        prompt_prefix="Convert the following requirement into clean, optimized SQL:\n\n{{selection}}",
        persona_id="python_architect",
        model="",
        is_builtin=True,
    ),
]


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or uuid.uuid4().hex[:8]


class MacroManager:
    """CRUD, lookup, persistence, and JSON import/export for quick-action macros."""

    def __init__(self, filepath: str = MACROS_FILE):
        self.filepath = filepath
        self.macros: List[QuickMacro] = []
        self.load()

    def load(self) -> None:
        loaded: List[QuickMacro] = []
        if os.path.isfile(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                items = data.get("macros", []) if isinstance(data, dict) else data
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            m = QuickMacro.from_dict(item)
                            ok, _ = m.validate()
                            if ok:
                                loaded.append(m)
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass

        by_id = {m.id: m for m in loaded}
        ordered: List[QuickMacro] = []
        for b in BUILTIN_MACROS:
            ordered.append(by_id.pop(b.id) if b.id in by_id else QuickMacro.from_dict(b.to_dict()))
        ordered.extend(by_id.values())
        self.macros = ordered
        self.save()

    def save(self) -> None:
        parent = os.path.dirname(self.filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump({"macros": [m.to_dict() for m in self.macros]}, f, indent=2, ensure_ascii=False)

    def list_macros(self) -> List[QuickMacro]:
        return list(self.macros)

    def get_macro(self, key: str) -> Optional[QuickMacro]:
        target = (key or "").strip().lower()
        if not target:
            return None
        for m in self.macros:
            if m.id.lower() == target or m.name.lower() == target or (m.shortcut and m.shortcut.lower() == target):
                return m
        return None

    def create_macro(
        self,
        name: str,
        prompt_prefix: str,
        shortcut: str = "",
        persona_id: str = "default",
        model: str = "",
    ) -> QuickMacro:
        clean_name = (name or "").strip()
        if any(m.name.lower() == clean_name.lower() for m in self.macros):
            raise ValueError(f"Macro '{clean_name}' already exists.")

        base_id = _slugify(clean_name)
        mid = base_id
        suffix = 2
        ids = {m.id.lower() for m in self.macros}
        while mid.lower() in ids:
            mid = f"{base_id}_{suffix}"
            suffix += 1

        macro = QuickMacro(
            id=mid,
            name=clean_name,
            shortcut=(shortcut or "").strip(),
            prompt_prefix=(prompt_prefix or "").strip(),
            persona_id=(persona_id or "default").strip(),
            model=(model or "").strip(),
            is_builtin=False,
        )
        ok, err = macro.validate()
        if not ok:
            raise ValueError(err or "Invalid macro.")
        self.macros.append(macro)
        self.save()
        return macro

    def update_macro(
        self,
        key: str,
        name: Optional[str] = None,
        prompt_prefix: Optional[str] = None,
        shortcut: Optional[str] = None,
        persona_id: Optional[str] = None,
        model: Optional[str] = None,
    ) -> QuickMacro:
        existing = self.get_macro(key)
        if existing is None:
            raise ValueError(f"Macro '{key}' not found.")

        new_name = existing.name if name is None else name.strip()
        if any(m.id != existing.id and m.name.lower() == new_name.lower() for m in self.macros):
            raise ValueError(f"Macro '{new_name}' already exists.")

        candidate = QuickMacro(
            id=existing.id,
            name=new_name,
            shortcut=existing.shortcut if shortcut is None else shortcut.strip(),
            prompt_prefix=existing.prompt_prefix if prompt_prefix is None else prompt_prefix.strip(),
            persona_id=existing.persona_id if persona_id is None else persona_id.strip(),
            model=existing.model if model is None else model.strip(),
            is_builtin=existing.is_builtin,
        )
        ok, err = candidate.validate()
        if not ok:
            raise ValueError(err or "Invalid macro.")
        self.macros[self.macros.index(existing)] = candidate
        self.save()
        return candidate

    def delete_macro(self, key: str) -> bool:
        macro = self.get_macro(key)
        if macro is None:
            return False
        if macro.is_builtin:
            raise ValueError(f"Built-in macro '{macro.name}' cannot be deleted.")
        self.macros.remove(macro)
        self.save()
        return True

    def export_json(self, filepath: Optional[str] = None, include_builtin: bool = False) -> str:
        items = [m.to_dict() for m in self.macros if include_builtin or not m.is_builtin]
        payload = json.dumps({"macros": items}, indent=2, ensure_ascii=False)
        if filepath:
            parent = os.path.dirname(filepath)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(payload)
        return payload

    def import_json(self, json_or_path: str, overwrite: bool = False) -> List[QuickMacro]:
        raw = (json_or_path or "").strip()
        if not raw:
            raise ValueError("Empty macro import source.")
        if os.path.isfile(raw):
            with open(raw, "r", encoding="utf-8") as f:
                raw = f.read()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid macro JSON: {exc}") from exc

        items = data.get("macros") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise ValueError("Macro JSON must contain a list or {'macros': [...]} object.")

        imported: List[QuickMacro] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"Macro entry #{idx + 1} must be an object.")
            cand = QuickMacro.from_dict(item)
            cand.is_builtin = False
            ok, err = cand.validate()
            if not ok:
                raise ValueError(f"Macro entry #{idx + 1}: {err}")
            existing = self.get_macro(cand.name) or self.get_macro(cand.id)
            if existing is not None:
                if overwrite and not existing.is_builtin:
                    updated = self.update_macro(
                        existing.id,
                        name=cand.name,
                        prompt_prefix=cand.prompt_prefix,
                        shortcut=cand.shortcut,
                        persona_id=cand.persona_id,
                        model=cand.model,
                    )
                    imported.append(updated)
            else:
                created = self.create_macro(
                    name=cand.name,
                    prompt_prefix=cand.prompt_prefix,
                    shortcut=cand.shortcut,
                    persona_id=cand.persona_id,
                    model=cand.model,
                )
                imported.append(created)
        return imported
