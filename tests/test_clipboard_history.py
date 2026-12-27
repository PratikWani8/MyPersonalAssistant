"""Tests for Smart Clipboard History Manager & Context Quick-Paste (#147)."""
import tkinter as tk
import types
from pathlib import Path
from unittest.mock import patch

import pytest

import assistant
import desktop_app
from clipboard_history import ClipboardHistoryManager
from strings import STRINGS


def test_clipboard_deduplication_eviction_and_pinning(tmp_path: Path):
    cfile = tmp_path / "clipboard_history.json"
    mgr = ClipboardHistoryManager(filepath=str(cfile), max_items=3)

    assert mgr.add("   ") is None
    i1 = mgr.add("https://example.com/1", pinned=True)
    i2 = mgr.add("ValueError: line 10")
    i3 = mgr.add("def helper(): return 1")

    # Adding duplicate moves existing to top without creating a 4th item
    dup = mgr.add("ValueError: line 10")
    assert dup.id == i2.id
    assert len(mgr.items) == 3
    assert mgr.items[0].id == i2.id

    # Adding 4th unique item evicts oldest UNPINNED ("def helper(): return 1"), keeping pinned i1!
    i4 = mgr.add("SELECT * FROM users;")
    texts = [x.text for x in mgr.list_items()]
    assert "https://example.com/1" in texts  # pinned kept!
    assert "ValueError: line 10" in texts
    assert "SELECT * FROM users;" in texts
    assert "def helper(): return 1" not in texts
    assert len(texts) == 3

    # Persistence across reload
    reloaded = ClipboardHistoryManager(filepath=str(cfile), max_items=3)
    assert [x.text for x in reloaded.list_items()][0] == "https://example.com/1"  # pinned listed first

    assert reloaded.clear(keep_pinned=True) == 2
    assert len(reloaded.list_items()) == 1
    assert reloaded.delete(i1.id) is True


def test_clipboard_keyword_and_regex_search_and_corrupt_recovery(tmp_path: Path):
    cfile = tmp_path / "clip_search.json"
    mgr = ClipboardHistoryManager(filepath=str(cfile), max_items=10)
    mgr.add("Traceback: KeyError line 42")
    mgr.add("https://docs.python.org/3/library/re.html")
    mgr.add("SELECT id FROM orders WHERE status='paid'")

    kw_hits = mgr.list_items(query="keyerror")
    assert len(kw_hits) == 1

    rx_hits = mgr.list_items(query=r"https://[^\s]+/re\.html", use_regex=True)
    assert len(rx_hits) == 1

    with pytest.raises(ValueError, match="Invalid regex"):
        mgr.list_items(query="[unclosed", use_regex=True)

    cfile.write_text("{corrupt json", encoding="utf-8")
    recovered = ClipboardHistoryManager(filepath=str(cfile))
    assert recovered.list_items() == []


def test_strings_have_symmetric_clip_keys():
    required = {
        "clip_btn",
        "clip_title",
        "clip_search_label",
        "clip_regex_label",
        "clip_insert_btn",
        "clip_pin_btn",
        "clip_capture_btn",
        "clip_delete_btn",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_cli_clip_commands(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    mgr = ClipboardHistoryManager(filepath=str(tmp_path / "cli_clip.json"))
    added = mgr.add("pip install pytest")

    inputs = iter([
        "/clip add docker compose up",
        f"/clip pin {added.id}",
        "/clip search pytest",
        f"/clip {added.id}",
        "/clip clear",
        "exit",
    ])
    with patch("builtins.input", lambda _prompt="": next(inputs)):
        assistant.run_assistant(clipboard_manager=mgr)

    out = capsys.readouterr().out
    assert "[Clipboard] Saved" in out
    assert f"Pinned [{added.id}]" in out
    assert "pip install pytest" in out
    assert "Cleared 1 unpinned" in out


def test_desktop_clipboard_dialog_quick_insert_pin_and_delete(tmp_path: Path, monkeypatch):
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
        app.clipboard_history = ClipboardHistoryManager(filepath=str(tmp_path / "ui_clip.json"))
        assert hasattr(app, "clip_btn")

        first = app.clipboard_history.add("Trace: ZeroDivisionError")
        second = app.clipboard_history.add("pytest -v")

        win = app.open_clipboard_dialog()
        assert win.listbox.size() == 2

        win.search_entry.insert(0, "ZeroDivision")
        win.refresh_list()
        assert win.listbox.size() == 1

        win.listbox.selection_set(0)
        inserted = win.do_insert()
        assert inserted == "Trace: ZeroDivisionError"
        assert "Trace: ZeroDivisionError" in app.input_box.get("1.0", "end-1c")

        # Re-open to test pin & delete
        win2 = app.open_clipboard_dialog()
        win2.listbox.selection_set(0)
        win2.do_pin()
        assert any(i.pinned for i in app.clipboard_history.list_items())
        win2.listbox.selection_set(1)
        win2.do_delete()
        assert win2.listbox.size() == 1
        win2.destroy()
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        root.destroy()
