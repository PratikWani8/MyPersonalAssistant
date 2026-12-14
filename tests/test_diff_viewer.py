"""Tests for Side-by-Side & Unified Diff Reviewer (#122)."""
import tkinter as tk
import types
from pathlib import Path

import pytest

import desktop_app
from diff_viewer import build_diff_session, compute_unified_diff
from strings import STRINGS


ORIG_MULTI = "\n".join([
    "def greet():",
    "    return 'hi'",
    "",
    "# section middle 1",
    "# section middle 2",
    "# section middle 3",
    "# section middle 4",
    "# section middle 5",
    "# section middle 6",
    "# section middle 7",
    "# section middle 8",
    "",
    "def farewell():",
    "    return 'bye'",
])

SUGG_MULTI = "\n".join([
    "def greet(name='world'):",
    "    return f'hello {name}'",
    "",
    "# section middle 1",
    "# section middle 2",
    "# section middle 3",
    "# section middle 4",
    "# section middle 5",
    "# section middle 6",
    "# section middle 7",
    "# section middle 8",
    "",
    "def farewell(polite=True):",
    "    return 'goodbye!'",
])


def test_multi_hunk_diff_and_selective_patch_reconstruction():
    session = build_diff_session(ORIG_MULTI, SUGG_MULTI, context=2)
    assert len(session.hunks) == 2
    assert "@@" in session.unified_diff_text
    assert "-    return 'hi'" in session.unified_diff_text
    assert "+    return f'hello {name}'" in session.unified_diff_text

    # Side-by-side contains aligned rows and markers
    sbs = session.format_side_by_side()
    assert "[Hunk #1 - ACCEPTED]" in sbs
    assert "[Hunk #2 - ACCEPTED]" in sbs

    # Accept all -> matches suggested
    assert session.build_patched_text() == SUGG_MULTI

    # Reject Hunk #1, keep Hunk #2 accepted
    session.reject_hunk(1)
    partial = session.build_patched_text()
    assert "def greet():" in partial
    assert "return 'hi'" in partial
    assert "def farewell(polite=True):" in partial
    assert "return 'goodbye!'" in partial

    # Reject all -> matches original; Accept all -> matches suggested
    session.reject_all()
    assert session.build_patched_text() == ORIG_MULTI
    session.accept_all()
    assert session.build_patched_text() == SUGG_MULTI

    with pytest.raises(IndexError):
        session.accept_hunk(99)


def test_diff_edge_cases_identical_empty_add_delete():
    # Identical
    same = build_diff_session("alpha\nbeta", "alpha\nbeta")
    assert same.hunks == []
    assert same.unified_diff_text == ""
    assert same.build_patched_text() == "alpha\nbeta"

    # Both empty
    both_empty = build_diff_session("", "")
    assert both_empty.hunks == []
    assert both_empty.build_patched_text() == ""

    # Empty -> populated (additions only)
    added = build_diff_session("", "line 1\nline 2\n")
    assert len(added.hunks) == 1
    assert any(line.kind == "insert" for line in added.hunks[0].lines)
    assert added.build_patched_text() == "line 1\nline 2\n"
    added.reject_hunk(1)
    assert added.build_patched_text() == ""

    # Populated -> empty (deletions only)
    deleted = build_diff_session("old 1\nold 2", "")
    assert len(deleted.hunks) == 1
    assert any(line.kind == "delete" for line in deleted.hunks[0].lines)
    assert deleted.build_patched_text() == ""
    deleted.reject_hunk(1)
    assert deleted.build_patched_text() == "old 1\nold 2"

    # Direct unified diff helper
    udiff = compute_unified_diff("a\nb", "a\nc")
    assert "-b" in udiff and "+c" in udiff


def test_strings_have_symmetric_diff_keys():
    required = {
        "diff_btn",
        "diff_bubble_btn",
        "diff_title",
        "diff_orig_label",
        "diff_new_label",
        "diff_compare_btn",
        "diff_view_side_btn",
        "diff_view_unified_btn",
        "diff_accept_all_btn",
        "diff_reject_all_btn",
        "diff_copy_patched_btn",
        "diff_copied_status",
        "diff_no_changes",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_desktop_diff_reviewer_ui_hunk_toggle_and_copy(tmp_path: Path, monkeypatch):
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
        assert hasattr(app, "diff_btn")

        win = app.open_diff_viewer_dialog(original_text=ORIG_MULTI, suggested_text=SUGG_MULTI)
        assert win.session is not None
        assert len(win.session.hunks) == 2

        # Toggle between Side-by-Side and Unified views
        win.set_view_mode("unified")
        assert "@@" in win.diff_text.get("1.0", "end-1c")
        win.set_view_mode("side")
        assert "[Hunk #1" in win.diff_text.get("1.0", "end-1c")

        # Reject hunk #1, keep hunk #2, copy patched result to clipboard
        win.toggle_hunk(1, False)
        patched = win.copy_patched()
        assert "def greet():" in patched
        assert "def farewell(polite=True):" in patched
        assert root.clipboard_get() == patched
        win.destroy()
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        root.destroy()
