"""Personal Digital Time Capsule backend with scheduled UTC unlock and local persistence.

Provides:
- TimeCapsule dataclass matching JUGNU's local JSON persistence conventions.
- TimeCapsuleStore with atomic disk writes, optional vault encryption reuse
  (via vault.encrypt_payload / decrypt_payload), strict locked-state enforcement,
  timezone-safe UTC unlock calculation, and persistent notification deduplication.
- Safe conversation linking that never modifies or deletes original conversation records.
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from vault import decrypt_payload, encrypt_payload

TIME_CAPSULES_FILE = "jugnu_time_capsules.json"
TIME_CAPSULES_ENC_FILE = "jugnu_time_capsules.enc"

STATUS_LOCKED = "locked"
STATUS_UNLOCKED = "unlocked"
STATUS_ARCHIVED = "archived"
VALID_STATUSES = {STATUS_LOCKED, STATUS_UNLOCKED, STATUS_ARCHIVED}

DEFAULT_CATEGORIES = [
    "Reflection",
    "Goals",
    "Achievements",
    "Conversation",
    "Milestone",
    "Personal",
]


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def to_utc_iso(dt: datetime) -> str:
    """Normalize a datetime (naive or aware) to a UTC ISO-8601 string."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat()


def parse_utc_datetime(value: str) -> datetime:
    """Parse an ISO-8601 string into a timezone-aware UTC datetime."""
    if not value or not isinstance(value, str):
        raise ValueError("Invalid datetime value.")
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt


def sanitize_text(value: Optional[str], max_length: int = 50_000) -> str:
    """Trim whitespace and enforce a sensible length limit without mutating normal text."""
    if value is None:
        return ""
    text = str(value).replace("\x00", "").strip()
    if len(text) > max_length:
        text = text[:max_length]
    return text


def format_duration(seconds: float) -> str:
    """Format a non-negative duration in seconds into a concise human-readable string."""
    total = max(0, int(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, _ = divmod(rem, 60)

    parts: List[str] = []
    if days > 0:
        parts.append(f"{days}d")
    if hours > 0 or days > 0:
        parts.append(f"{hours}h")
    parts.append(f"{minutes}m")
    return " ".join(parts)


def format_remaining_time(unlock_at: str, now: Optional[datetime] = None) -> str:
    """Return human-readable remaining time until unlock_at."""
    ref = now.astimezone(timezone.utc) if now and now.tzinfo else (now.replace(tzinfo=timezone.utc) if now else utc_now())
    target = parse_utc_datetime(unlock_at)
    diff = (target - ref).total_seconds()
    if diff <= 0:
        return "Ready to unlock"
    return f"{format_duration(diff)} remaining"


def format_elapsed_time(created_at: str, unlock_at: str) -> str:
    """Return human-readable time elapsed between creation and unlock."""
    try:
        start = parse_utc_datetime(created_at)
        end = parse_utc_datetime(unlock_at)
        diff = (end - start).total_seconds()
        if diff < 60:
            return "Less than a minute"
        return format_duration(diff)
    except ValueError:
        return "Unknown"


@dataclass
class TimeCapsule:
    """Represents a single Personal Digital Time Capsule."""

    id: str
    title: str
    description: str = ""
    content: str = ""
    goals: str = ""
    linked_conversation_ids: List[str] = field(default_factory=list)
    linked_messages: List[Dict[str, Any]] = field(default_factory=list)
    category: str = "Reflection"
    created_at: str = field(default_factory=lambda: to_utc_iso(utc_now()))
    unlock_at: str = ""
    status: str = STATUS_LOCKED
    notification_sent: bool = False
    opened_at: Optional[str] = None
    updated_at: str = field(default_factory=lambda: to_utc_iso(utc_now()))

    def is_due(self, now: Optional[datetime] = None) -> bool:
        """Check whether the capsule's unlock timestamp has been reached."""
        ref = now.astimezone(timezone.utc) if now and now.tzinfo else (now.replace(tzinfo=timezone.utc) if now else utc_now())
        try:
            target = parse_utc_datetime(self.unlock_at)
        except ValueError:
            return False
        return ref >= target

    def is_locked(self, now: Optional[datetime] = None) -> bool:
        """Return True if the capsule must remain locked at the given time."""
        if self.status == STATUS_ARCHIVED:
            return False
        return not self.is_due(now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "content": self.content,
            "goals": self.goals,
            "linked_conversation_ids": list(self.linked_conversation_ids),
            "linked_messages": list(self.linked_messages),
            "category": self.category,
            "created_at": self.created_at,
            "unlock_at": self.unlock_at,
            "status": self.status,
            "notification_sent": bool(self.notification_sent),
            "opened_at": self.opened_at,
            "updated_at": self.updated_at,
        }

    def to_preview_dict(self, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Return safe metadata without exposing locked capsule content."""
        locked = self.is_locked(now)
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "category": self.category,
            "created_at": self.created_at,
            "unlock_at": self.unlock_at,
            "status": STATUS_LOCKED if locked else (self.status if self.status == STATUS_ARCHIVED else STATUS_UNLOCKED),
            "notification_sent": bool(self.notification_sent),
            "opened_at": self.opened_at,
            "updated_at": self.updated_at,
            "remaining": format_remaining_time(self.unlock_at, now) if locked else "Unlocked",
            "linked_conversation_count": len(self.linked_conversation_ids),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TimeCapsule":
        if not isinstance(data, dict):
            raise ValueError("Capsule record must be a dict.")
        title = sanitize_text(data.get("title"), max_length=200)
        if not title:
            raise ValueError("Capsule record missing title.")
        unlock_raw = data.get("unlock_at")
        unlock_at = to_utc_iso(parse_utc_datetime(str(unlock_raw)))
        created_raw = data.get("created_at")
        try:
            created_at = to_utc_iso(parse_utc_datetime(str(created_raw))) if created_raw else to_utc_iso(utc_now())
        except ValueError:
            created_at = to_utc_iso(utc_now())
        updated_raw = data.get("updated_at")
        try:
            updated_at = to_utc_iso(parse_utc_datetime(str(updated_raw))) if updated_raw else created_at
        except ValueError:
            updated_at = created_at
        status = str(data.get("status") or STATUS_LOCKED).lower()
        if status not in VALID_STATUSES:
            status = STATUS_LOCKED
        conv_ids = data.get("linked_conversation_ids") or []
        if not isinstance(conv_ids, list):
            conv_ids = []
        linked_msgs = data.get("linked_messages") or []
        if not isinstance(linked_msgs, list):
            linked_msgs = []
        return cls(
            id=str(data.get("id") or f"cap_{uuid.uuid4().hex[:10]}"),
            title=title,
            description=sanitize_text(data.get("description"), max_length=2_000),
            content=sanitize_text(data.get("content"), max_length=50_000),
            goals=sanitize_text(data.get("goals"), max_length=20_000),
            linked_conversation_ids=[str(c) for c in conv_ids if c],
            linked_messages=[m for m in linked_msgs if isinstance(m, dict)],
            category=sanitize_text(data.get("category") or "Reflection", max_length=60) or "Reflection",
            created_at=created_at,
            unlock_at=unlock_at,
            status=status,
            notification_sent=bool(data.get("notification_sent", False)),
            opened_at=str(data.get("opened_at")) if data.get("opened_at") else None,
            updated_at=updated_at,
        )


def resolve_linked_conversations(
    capsule: TimeCapsule,
    chats: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Resolve linked conversation IDs against existing chats without modifying them.

    Returns (available_conversations, missing_conversation_ids).
    """
    by_id: Dict[str, Dict[str, Any]] = {}
    for chat in chats or []:
        if isinstance(chat, dict) and chat.get("id"):
            by_id[str(chat["id"])] = chat

    available: List[Dict[str, Any]] = []
    missing: List[str] = []
    for cid in capsule.linked_conversation_ids:
        if cid in by_id:
            available.append(by_id[cid])
        else:
            missing.append(cid)
    return available, missing


class TimeCapsuleStore:
    """Persistent local manager for Personal Digital Time Capsules.

    Uses atomic file writes and optionally reuses JUGNU's VaultManager encryption
    when a passphrase is available, keeping private capsule contents off plaintext disk.
    """

    def __init__(
        self,
        filepath: str = TIME_CAPSULES_FILE,
        encrypted_filepath: str = TIME_CAPSULES_ENC_FILE,
        vault_passphrase_provider: Optional[Callable[[], Optional[str]]] = None,
    ):
        self.filepath = filepath
        self.encrypted_filepath = encrypted_filepath
        self._vault_passphrase_provider = vault_passphrase_provider
        self.capsules: List[TimeCapsule] = []
        self.load()

    def _get_passphrase(self) -> Optional[str]:
        if self._vault_passphrase_provider is None:
            return None
        try:
            pw = self._vault_passphrase_provider()
            return pw if pw else None
        except Exception:
            return None

    def load(self) -> None:
        """Load capsules from encrypted or plaintext local storage, skipping corrupted records."""
        self.capsules = []
        raw_items: Optional[List[Any]] = None

        pw = self._get_passphrase()
        if pw and os.path.isfile(self.encrypted_filepath):
            try:
                with open(self.encrypted_filepath, "rb") as f:
                    decrypted = decrypt_payload(f.read(), pw)
                parsed = json.loads(decrypted.decode("utf-8"))
                if isinstance(parsed, list):
                    raw_items = parsed
            except (OSError, ValueError, json.JSONDecodeError):
                raw_items = []
        elif os.path.isfile(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    parsed = json.load(f)
                if isinstance(parsed, list):
                    raw_items = parsed
            except (OSError, ValueError, json.JSONDecodeError):
                raw_items = []

        if not raw_items:
            return

        seen_ids = set()
        for item in raw_items:
            try:
                cap = TimeCapsule.from_dict(item)
                if cap.id not in seen_ids:
                    seen_ids.add(cap.id)
                    self.capsules.append(cap)
            except (ValueError, TypeError):
                # Skip corrupted record without exposing private content or crashing
                continue

    def save(self) -> None:
        """Atomically persist capsules to disk."""
        payload = json.dumps([c.to_dict() for c in self.capsules], indent=2, ensure_ascii=False).encode("utf-8")
        pw = self._get_passphrase()
        if pw:
            target = self.encrypted_filepath
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = f"{target}.tmp"
            encrypted = encrypt_payload(payload, pw)
            with open(tmp, "wb") as f:
                f.write(encrypted)
            os.replace(tmp, target)
        else:
            target = self.filepath
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = f"{target}.tmp"
            with open(tmp, "wb") as f:
                f.write(payload)
            os.replace(tmp, target)

    def _find(self, capsule_id: str) -> Optional[TimeCapsule]:
        for cap in self.capsules:
            if cap.id == capsule_id:
                return cap
        return None

    def create_capsule(
        self,
        title: str,
        unlock_at: datetime | str,
        content: str = "",
        description: str = "",
        goals: str = "",
        category: str = "Reflection",
        linked_conversation_ids: Optional[List[str]] = None,
        linked_messages: Optional[List[Dict[str, Any]]] = None,
        now: Optional[datetime] = None,
        allow_past_unlock: bool = False,
    ) -> TimeCapsule:
        """Validate inputs, create a new Time Capsule, and persist it."""
        clean_title = sanitize_text(title, max_length=200)
        if not clean_title:
            raise ValueError("Capsule title is required.")

        clean_content = sanitize_text(content, max_length=50_000)
        clean_desc = sanitize_text(description, max_length=2_000)
        clean_goals = sanitize_text(goals, max_length=20_000)
        clean_cat = sanitize_text(category or "Reflection", max_length=60) or "Reflection"
        conv_ids = [str(cid) for cid in (linked_conversation_ids or []) if cid]
        msgs = [dict(m) for m in (linked_messages or []) if isinstance(m, dict)]

        if not (clean_content or clean_goals or conv_ids or msgs):
            raise ValueError("Add a personal message, goals/milestones, or link a conversation before creating a capsule.")

        if isinstance(unlock_at, str):
            unlock_dt = parse_utc_datetime(unlock_at)
        elif isinstance(unlock_at, datetime):
            unlock_dt = unlock_at if unlock_at.tzinfo else unlock_at.replace(tzinfo=timezone.utc)
            unlock_dt = unlock_dt.astimezone(timezone.utc)
        else:
            raise ValueError("Unlock date must be a valid datetime or ISO-8601 string.")

        ref = now.astimezone(timezone.utc) if now and now.tzinfo else (now.replace(tzinfo=timezone.utc) if now else utc_now())
        if not allow_past_unlock and unlock_dt <= ref:
            raise ValueError("Unlock date must be in the future.")

        now_iso = to_utc_iso(ref)
        cap = TimeCapsule(
            id=f"cap_{uuid.uuid4().hex[:10]}",
            title=clean_title,
            description=clean_desc,
            content=clean_content,
            goals=clean_goals,
            linked_conversation_ids=conv_ids,
            linked_messages=msgs,
            category=clean_cat,
            created_at=now_iso,
            unlock_at=to_utc_iso(unlock_dt),
            status=STATUS_LOCKED if unlock_dt > ref else STATUS_UNLOCKED,
            notification_sent=False,
            opened_at=None,
            updated_at=now_iso,
        )
        self.capsules.append(cap)
        self.save()
        return cap

    def update_capsule(
        self,
        capsule_id: str,
        title: Optional[str] = None,
        description: Optional[str] = None,
        content: Optional[str] = None,
        goals: Optional[str] = None,
        category: Optional[str] = None,
        unlock_at: Optional[datetime | str] = None,
        linked_conversation_ids: Optional[List[str]] = None,
        linked_messages: Optional[List[Dict[str, Any]]] = None,
        now: Optional[datetime] = None,
    ) -> TimeCapsule:
        """Update capsule metadata or content safely."""
        cap = self._find(capsule_id)
        if cap is None:
            raise KeyError(f"Capsule '{capsule_id}' not found.")

        ref = now.astimezone(timezone.utc) if now and now.tzinfo else (now.replace(tzinfo=timezone.utc) if now else utc_now())

        if title is not None:
            clean_title = sanitize_text(title, max_length=200)
            if not clean_title:
                raise ValueError("Capsule title cannot be empty.")
            cap.title = clean_title
        if description is not None:
            cap.description = sanitize_text(description, max_length=2_000)
        if content is not None:
            cap.content = sanitize_text(content, max_length=50_000)
        if goals is not None:
            cap.goals = sanitize_text(goals, max_length=20_000)
        if category is not None:
            cap.category = sanitize_text(category or "Reflection", max_length=60) or "Reflection"
        if linked_conversation_ids is not None:
            cap.linked_conversation_ids = [str(cid) for cid in linked_conversation_ids if cid]
        if linked_messages is not None:
            cap.linked_messages = [dict(m) for m in linked_messages if isinstance(m, dict)]
        if unlock_at is not None:
            if isinstance(unlock_at, str):
                unlock_dt = parse_utc_datetime(unlock_at)
            else:
                unlock_dt = unlock_at if unlock_at.tzinfo else unlock_at.replace(tzinfo=timezone.utc)
                unlock_dt = unlock_dt.astimezone(timezone.utc)
            cap.unlock_at = to_utc_iso(unlock_dt)
            if unlock_dt > ref and cap.status != STATUS_ARCHIVED:
                cap.status = STATUS_LOCKED
                cap.notification_sent = False
            elif unlock_dt <= ref and cap.status == STATUS_LOCKED:
                cap.status = STATUS_UNLOCKED

        cap.updated_at = to_utc_iso(ref)
        self.save()
        return cap

    def delete_capsule(self, capsule_id: str) -> bool:
        """Delete a capsule without modifying any linked original conversations."""
        cap = self._find(capsule_id)
        if cap is None:
            return False
        self.capsules.remove(cap)
        self.save()
        return True

    def check_unlocks(self, now: Optional[datetime] = None) -> List[TimeCapsule]:
        """Evaluate persistent unlock timestamps and transition due capsules to unlocked."""
        ref = now.astimezone(timezone.utc) if now and now.tzinfo else (now.replace(tzinfo=timezone.utc) if now else utc_now())
        newly_unlocked: List[TimeCapsule] = []
        changed = False

        for cap in self.capsules:
            if cap.status == STATUS_LOCKED and cap.is_due(ref):
                cap.status = STATUS_UNLOCKED
                cap.updated_at = to_utc_iso(ref)
                newly_unlocked.append(cap)
                changed = True

        if changed:
            self.save()
        return newly_unlocked

    def get_pending_notifications(self, now: Optional[datetime] = None) -> List[TimeCapsule]:
        """Return unlocked capsules that have not yet had a notification persisted."""
        self.check_unlocks(now)
        return [
            cap for cap in self.capsules
            if cap.status == STATUS_UNLOCKED and not cap.notification_sent
        ]

    def mark_notified(self, capsule_id: str) -> bool:
        """Persist notification_sent=True for a capsule to avoid duplicate alerts."""
        cap = self._find(capsule_id)
        if cap is None:
            return False
        if not cap.notification_sent:
            cap.notification_sent = True
            cap.updated_at = to_utc_iso(utc_now())
            self.save()
        return True

    def mark_notifications_sent(self, capsule_ids: List[str]) -> int:
        """Persist notification_sent=True for multiple capsules in a single save."""
        count = 0
        now_iso = to_utc_iso(utc_now())
        for cid in capsule_ids:
            cap = self._find(cid)
            if cap is not None and not cap.notification_sent:
                cap.notification_sent = True
                cap.updated_at = now_iso
                count += 1
        if count > 0:
            self.save()
        return count

    def get_capsule_preview(self, capsule_id: str, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
        """Return safe metadata preview for any capsule without leaking locked content."""
        cap = self._find(capsule_id)
        if cap is None:
            return None
        return cap.to_preview_dict(now)

    def open_capsule(self, capsule_id: str, now: Optional[datetime] = None) -> TimeCapsule:
        """Open an unlocked or archived capsule. Raises PermissionError if still locked."""
        cap = self._find(capsule_id)
        if cap is None:
            raise KeyError(f"Capsule '{capsule_id}' not found.")

        ref = now.astimezone(timezone.utc) if now and now.tzinfo else (now.replace(tzinfo=timezone.utc) if now else utc_now())
        if cap.is_locked(ref):
            raise PermissionError(
                f"Time Capsule '{cap.title}' is locked until {cap.unlock_at}."
            )

        changed = False
        if cap.status == STATUS_LOCKED:
            cap.status = STATUS_UNLOCKED
            changed = True
        if not cap.opened_at:
            cap.opened_at = to_utc_iso(ref)
            changed = True
        if changed:
            cap.updated_at = to_utc_iso(ref)
            self.save()
        return cap

    def archive_capsule(self, capsule_id: str, now: Optional[datetime] = None) -> TimeCapsule:
        """Move an unlocked capsule into the archive."""
        cap = self._find(capsule_id)
        if cap is None:
            raise KeyError(f"Capsule '{capsule_id}' not found.")
        if cap.is_locked(now):
            raise PermissionError("Cannot archive a locked capsule before its unlock date.")
        cap.status = STATUS_ARCHIVED
        cap.updated_at = to_utc_iso(utc_now())
        self.save()
        return cap

    def unarchive_capsule(self, capsule_id: str) -> TimeCapsule:
        """Restore an archived capsule back to the unlocked list."""
        cap = self._find(capsule_id)
        if cap is None:
            raise KeyError(f"Capsule '{capsule_id}' not found.")
        cap.status = STATUS_UNLOCKED
        cap.updated_at = to_utc_iso(utc_now())
        self.save()
        return cap

    def list_upcoming(self, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """List locked capsule previews sorted soonest-unlock first."""
        self.check_unlocks(now)
        locked = [c for c in self.capsules if c.status == STATUS_LOCKED]
        locked.sort(key=lambda c: c.unlock_at)
        return [c.to_preview_dict(now) for c in locked]

    def list_unlocked(self, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """List unlocked capsule previews sorted most-recently-unlocked first."""
        self.check_unlocks(now)
        unlocked = [c for c in self.capsules if c.status == STATUS_UNLOCKED]
        unlocked.sort(key=lambda c: c.unlock_at, reverse=True)
        return [c.to_preview_dict(now) for c in unlocked]

    def list_archived(self, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """List archived capsule previews sorted most-recently-updated first."""
        archived = [c for c in self.capsules if c.status == STATUS_ARCHIVED]
        archived.sort(key=lambda c: c.updated_at, reverse=True)
        return [c.to_preview_dict(now) for c in archived]
