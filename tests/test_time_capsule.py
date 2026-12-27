"""Tests for JUGNU Personal Digital Time Capsule."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from time_capsule import (
    STATUS_ARCHIVED,
    STATUS_LOCKED,
    STATUS_UNLOCKED,
    TimeCapsuleStore,
    format_elapsed_time,
    format_remaining_time,
    parse_utc_datetime,
    resolve_linked_conversations,
)


def _make_store(tmp_path, passphrase_provider=None) -> TimeCapsuleStore:
    return TimeCapsuleStore(
        filepath=str(tmp_path / "capsules.json"),
        encrypted_filepath=str(tmp_path / "capsules.enc"),
        vault_passphrase_provider=passphrase_provider,
    )


def test_create_and_validate_capsule(tmp_path):
    store = _make_store(tmp_path)
    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

    # Empty title rejected
    with pytest.raises(ValueError, match="title"):
        store.create_capsule("", now + timedelta(days=1), content="hi", now=now)

    # Empty body rejected
    with pytest.raises(ValueError, match="personal message"):
        store.create_capsule("Empty", now + timedelta(days=1), now=now)

    # Past unlock date rejected
    with pytest.raises(ValueError, match="future"):
        store.create_capsule("Past", now - timedelta(hours=1), content="oops", now=now)

    # Valid creation
    cap = store.create_capsule(
        title="Year Ahead",
        unlock_at=now + timedelta(days=30),
        content="Keep building!",
        description="Annual reflection",
        goals="Ship v2",
        category="Goals",
        now=now,
    )
    assert cap.status == STATUS_LOCKED
    assert cap.notification_sent is False
    assert cap.title == "Year Ahead"


def test_persistence_across_restart(tmp_path):
    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    store1 = _make_store(tmp_path)
    cap = store1.create_capsule(
        title="Persist Me",
        unlock_at=now + timedelta(days=5),
        content="Secret reflection",
        now=now,
    )

    # Simulate restart with a new store instance
    store2 = _make_store(tmp_path)
    assert len(store2.capsules) == 1
    assert store2.capsules[0].id == cap.id
    assert store2.capsules[0].title == "Persist Me"


def test_locked_state_enforcement(tmp_path):
    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    store = _make_store(tmp_path)
    cap = store.create_capsule(
        title="Locked Secret",
        unlock_at=now + timedelta(days=10),
        content="Do not peek!",
        goals="Stay patient",
        now=now,
    )

    # Preview must NOT expose private content or goals
    preview = store.get_capsule_preview(cap.id, now=now)
    assert preview is not None
    assert "content" not in preview
    assert "goals" not in preview
    assert preview["status"] == STATUS_LOCKED

    # Opening before unlock raises PermissionError
    with pytest.raises(PermissionError, match="locked"):
        store.open_capsule(cap.id, now=now + timedelta(days=9))

    # Archiving before unlock raises PermissionError
    with pytest.raises(PermissionError, match="locked"):
        store.archive_capsule(cap.id, now=now)


def test_scheduled_unlock_and_notification_dedup(tmp_path):
    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    store1 = _make_store(tmp_path)
    cap_a = store1.create_capsule("Cap A", now + timedelta(days=2), content="A", now=now)
    cap_b = store1.create_capsule("Cap B", now + timedelta(days=2), content="B", now=now)
    cap_c = store1.create_capsule("Cap C", now + timedelta(days=10), content="C", now=now)

    # Simulate restart after unlock date for A and B
    later = now + timedelta(days=3)
    store2 = _make_store(tmp_path)
    pending = store2.get_pending_notifications(now=later)
    assert {c.id for c in pending} == {cap_a.id, cap_b.id}

    # Mark A & B notified and verify deduplication across another restart
    store2.mark_notifications_sent([cap_a.id, cap_b.id])
    store3 = _make_store(tmp_path)
    assert store3.get_pending_notifications(now=later) == []

    # C is still locked
    assert [p["id"] for p in store3.list_upcoming(now=later)] == [cap_c.id]

    # Open A and archive it
    opened = store3.open_capsule(cap_a.id, now=later)
    assert opened.content == "A"
    assert opened.opened_at is not None

    archived = store3.archive_capsule(cap_a.id)
    assert archived.status == STATUS_ARCHIVED
    assert [p["id"] for p in store3.list_archived(now=later)] == [cap_a.id]


def test_edit_and_delete_preserves_original_conversations(tmp_path):
    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    chats = [
        {"id": "chat_1", "title": "Brainstorm", "messages": [{"role": "user", "content": "Hello"}]}
    ]
    store = _make_store(tmp_path)
    cap = store.create_capsule(
        title="Linked",
        unlock_at=now + timedelta(days=1),
        linked_conversation_ids=["chat_1", "chat_deleted"],
        linked_messages=[{"role": "user", "content": "Hello", "timestamp": now.isoformat()}],
        now=now,
    )

    # Resolve handles deleted conversations gracefully
    available, missing = resolve_linked_conversations(cap, chats)
    assert len(available) == 1
    assert missing == ["chat_deleted"]

    # Edit title
    updated = store.update_capsule(cap.id, title="Linked Updated", now=now)
    assert updated.title == "Linked Updated"

    # Delete capsule does not mutate chats list
    assert store.delete_capsule(cap.id) is True
    assert len(chats) == 1
    assert chats[0]["id"] == "chat_1"


def test_timezone_and_duration_helpers():
    ist = timezone(timedelta(hours=5, minutes=30))
    dt_ist = datetime(2026, 6, 1, 12, 0, tzinfo=ist)
    parsed = parse_utc_datetime(dt_ist.isoformat())
    assert parsed.tzinfo == timezone.utc
    assert parsed.hour == 6 and parsed.minute == 30

    assert "1d" in format_remaining_time(
        "2026-06-02T12:00:00+00:00",
        now=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
    )
    assert format_elapsed_time(
        "2026-06-01T12:00:00+00:00",
        "2026-06-03T14:30:00+00:00",
    ) == "2d 2h 30m"


def test_corrupted_record_is_skipped(tmp_path):
    fp = tmp_path / "capsules.json"
    fp.write_text(
        json.dumps([
            {"bad": "record"},
            {
                "id": "cap_good",
                "title": "Valid",
                "content": "Safe",
                "unlock_at": "2030-01-01T00:00:00+00:00",
            },
        ]),
        encoding="utf-8",
    )
    store = _make_store(tmp_path)
    assert len(store.capsules) == 1
    assert store.capsules[0].id == "cap_good"


def test_vault_encryption_reuse(tmp_path):
    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    pw = "super-secret-pass"
    store1 = _make_store(tmp_path, passphrase_provider=lambda: pw)
    cap = store1.create_capsule(
        title="Encrypted Memory",
        unlock_at=now + timedelta(days=7),
        content="Private text not in plaintext",
        now=now,
    )

    enc_path = tmp_path / "capsules.enc"
    assert enc_path.exists()
    assert not (tmp_path / "capsules.json").exists()
    assert b"Private text" not in enc_path.read_bytes()

    store2 = _make_store(tmp_path, passphrase_provider=lambda: pw)
    assert len(store2.capsules) == 1
    assert store2.capsules[0].id == cap.id
    assert store2.capsules[0].content == "Private text not in plaintext"
