"""Lightweight local usage & response streak summary helper for Jugnu."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta
from typing import Any


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def compute_streak(active_dates: set[date], today: date | None = None) -> int:
    """Compute consecutive active days ending today or yesterday."""
    if not active_dates:
        return 0
    ref = today or date.today()
    if ref not in active_dates:
        ref = ref - timedelta(days=1)
        if ref not in active_dates:
            return 0
    streak = 0
    cursor = ref
    while cursor in active_dates:
        streak += 1
        cursor = cursor - timedelta(days=1)
    return streak


def summarize_usage(chats: list[dict[str, Any]], today: date | None = None) -> dict[str, Any]:
    """Summarize total chats, messages, active days, streak, and top models."""
    if not isinstance(chats, list):
        raise TypeError("chats must be a list of dictionaries")

    total_chats = 0
    user_messages = 0
    assistant_messages = 0
    model_counts: Counter[str] = Counter()
    active_dates: set[date] = set()

    for chat in chats:
        if not isinstance(chat, dict):
            continue
        total_chats += 1
        model = str(chat.get("model") or "").strip()
        if model:
            model_counts[model] += 1

        chat_date = _parse_date(chat.get("updated_at") or chat.get("created_at"))
        if chat_date:
            active_dates.add(chat_date)

        for msg in chat.get("messages", []) or []:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role == "user":
                user_messages += 1
            elif role == "assistant":
                assistant_messages += 1
            msg_date = _parse_date(msg.get("timestamp") or msg.get("time"))
            if msg_date:
                active_dates.add(msg_date)

    return {
        "total_chats": total_chats,
        "total_messages": user_messages + assistant_messages,
        "user_messages": user_messages,
        "assistant_messages": assistant_messages,
        "active_days": len(active_dates),
        "current_streak": compute_streak(active_dates, today=today),
        "top_models": [{"model": m, "count": c} for m, c in model_counts.most_common(5)],
    }
