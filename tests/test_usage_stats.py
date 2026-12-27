from datetime import date

from usage_stats import compute_streak, summarize_usage


def test_compute_streak_consecutive_days():
    dates = {date(2026, 12, 24), date(2026, 12, 25), date(2026, 12, 26)}
    assert compute_streak(dates, today=date(2026, 12, 26)) == 3


def test_compute_streak_broken_returns_zero():
    dates = {date(2026, 12, 20), date(2026, 12, 21)}
    assert compute_streak(dates, today=date(2026, 12, 26)) == 0


def test_summarize_usage_counts_and_models():
    chats = [
        {
            "model": "llama3.2",
            "created_at": "2026-12-25T10:00:00",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        },
        {
            "model": "llama3.2",
            "created_at": "2026-12-26T11:00:00",
            "messages": [
                {"role": "user", "content": "help"},
            ],
        },
    ]
    summary = summarize_usage(chats, today=date(2026, 12, 26))
    assert summary["total_chats"] == 2
    assert summary["total_messages"] == 3
    assert summary["user_messages"] == 2
    assert summary["assistant_messages"] == 1
    assert summary["active_days"] == 2
    assert summary["current_streak"] == 2
    assert summary["top_models"][0]["model"] == "llama3.2"
    assert summary["top_models"][0]["count"] == 2
