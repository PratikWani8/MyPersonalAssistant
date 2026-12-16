"""Tests for Cross-Conversation Long-Term User Memory Graph & Auto-Recall (#133)."""
import json
import tkinter as tk
import types
from pathlib import Path
from unittest.mock import patch

import pytest

import assistant
import desktop_app
from memory_store import MemoryStore
from strings import STRINGS


def test_pii_sanitization_blocks_secrets_and_redacts_contact_pii(tmp_path: Path):
    mfile = tmp_path / "memories.json"
    store = MemoryStore(filepath=str(mfile))

    with pytest.raises(ValueError, match="Blocked storing sensitive secret"):
        store.remember("My OpenAI key is sk-live_abcdefghijklmnopqrstuvwxyz123456")

    with pytest.raises(ValueError, match="Blocked storing sensitive secret"):
        store.remember("password=SuperSecretPassword99")

    # Inline email gets redacted via PIIGuard before saving to disk
    entry = store.remember("Send weekly updates to alice@example.com about builds")
    assert "[EMAIL_1]" in entry.fact
    disk_raw = mfile.read_text(encoding="utf-8")
    assert "alice@example.com" not in disk_raw
    assert "SuperSecretPassword99" not in disk_raw


def test_dedup_conflict_update_ranking_and_opt_out(tmp_path: Path):
    mfile = tmp_path / "mem_rank.json"
    store = MemoryStore(filepath=str(mfile))

    m1 = store.remember("Preferred database: PostgreSQL", category="tech_stack")
    m2 = store.remember("Preferred database: SQLite WAL mode", category="tech_stack")
    assert m1.id == m2.id
    assert len(store.list_memories()) == 1
    assert "SQLite WAL mode" in store.list_memories()[0].fact

    pinned = store.remember("Always write concise pytest unit tests", category="preference", pinned=True)
    python_fact = store.remember("Project uses FastAPI and Pydantic v2", category="project")

    # Relevance ranking finds FastAPI memory first on FastAPI query
    hits = store.recall("How should I structure FastAPI endpoints?", top_k=2)
    assert any(h.id == python_fact.id for h in hits)
    assert any(h.id == pinned.id for h in hits)

    # Reload across restart
    reloaded = MemoryStore(filepath=str(mfile))
    assert len(reloaded.list_memories()) == 3

    # Opt-out pauses recall & auto-extraction without deleting memories
    reloaded.set_enabled(False)
    assert reloaded.recall("FastAPI") == []
    assert reloaded.extract_from_text("remember that I prefer Vim") == []
    assert len(reloaded.list_memories()) == 3

    reloaded.set_enabled(True)
    assert reloaded.format_context("FastAPI")
    assert reloaded.forget(python_fact.id) is True


def test_strings_have_symmetric_memory_keys():
    required = {
        "mem_btn",
        "mem_title",
        "mem_toggle_label",
        "mem_search_label",
        "mem_fact_label",
        "mem_cat_label",
        "mem_add_btn",
        "mem_pin_btn",
        "mem_delete_btn",
        "mem_clear_btn",
        "mem_error_title",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_cli_memory_commands_and_context_injection(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(filepath=str(tmp_path / "cli_mem.json"))
    fake_result = types.SimpleNamespace(ok=True, answer="Noted, using Poetry.", error=None, detail="")

    inputs = iter([
        "/remember Preferred package manager: Poetry",
        "/memories",
        "How should I install pytest packages?",
        "/memories off",
        "Another question",
        "exit",
    ])
    with patch("builtins.input", lambda _prompt="": next(inputs)), \
         patch("assistant.chat", return_value=fake_result) as mock_chat:
        assistant.run_assistant(memory_store=store)

    out = capsys.readouterr().out
    assert "Remembered" in out
    assert "Preferred package manager: Poetry" in out
    assert "Auto-recall set to: off" in out

    # First AI call included remembered fact; second AI call (after /memories off) omitted it
    first_sys = mock_chat.call_args_list[0][0][0][0]["content"]
    second_sys = mock_chat.call_args_list[1][0][0][0]["content"]
    assert "Preferred package manager: Poetry" in first_sys
    assert "Preferred package manager: Poetry" not in second_sys


def test_desktop_memory_inspector_and_ollama_injection(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(desktop_app.JugnuApp, "warm_up", lambda self: None)
    monkeypatch.setattr("desktop_app.TTSManager", lambda *a, **k: types.SimpleNamespace(
        available=False, speaking=False, voices=[],
        stop=lambda: None, speak=lambda _t: None,
        apply_settings=lambda *_a: None, shutdown=lambda: None,
    ))

    root = tk.Tk()
    root.withdraw()
    try:
        app = desktop_app.JugnuApp(root)
        app.memory_store = MemoryStore(filepath=str(tmp_path / "ui_mem.json"))
        assert hasattr(app, "memory_btn")

        win = app.open_memory_dialog()
        win.cat_entry.delete(0, "end")
        win.cat_entry.insert(0, "preference")
        win.fact_entry.insert(0, "I prefer concise Dockerfiles")
        saved = win.do_save()
        assert saved is not None
        assert win.listbox.size() == 1

        win.listbox.selection_set(0)
        win.do_pin()
        assert app.memory_store.get_memory(saved.id).pinned is True

        chat_id = "mem-chat-1"
        app.chats.append({
            "id": chat_id,
            "title": "Memory Chat",
            "messages": [{"role": "user", "content": "Help me write a Dockerfile"}],
        })
        captured = []

        def fake_chat(msgs, **_kwargs):
            captured.append(msgs)
            return types.SimpleNamespace(ok=True, answer="Here is a concise Dockerfile.", error=None, detail="")

        with patch("desktop_app.ollama_chat", side_effect=fake_chat), \
             patch.object(app.root, "after", side_effect=lambda _ms, fn=None: None):
            app.ask_ollama(chat_id)

        assert captured
        assert "Long-Term User Memory:" in captured[0][0]["content"]
        assert "concise Dockerfiles" in captured[0][0]["content"]

        win.listbox.selection_set(0)
        win.do_forget()
        assert win.listbox.size() == 0
        win.destroy()
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        root.destroy()
