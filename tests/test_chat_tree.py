"""Tests for Non-Linear Conversation Tree Branching, Edit-and-Fork & Timeline Explorer (#130)."""
import json
import tkinter as tk
import types
from pathlib import Path
from unittest.mock import patch

import pytest

import assistant
import core
import desktop_app
from chat_tree import ChatTree, ensure_chat_tree, sync_chat_tree
from exporter import ConversationExporter
from strings import STRINGS
from vault import VaultManager


def test_lossless_flat_migration_and_vault_roundtrip(tmp_path: Path):
    legacy = [
        {
            "id": "c1",
            "title": "Legacy Chat",
            "messages": [
                {"role": "user", "content": "Hello", "time": "10:00 AM"},
                {"role": "assistant", "content": "Hi there!", "time": "10:01 AM"},
                {"role": "user", "content": "Oops", "time": "10:02 AM"},
                {"role": "assistant", "content": "Timeout", "time": "10:03 AM", "is_error": True},
            ],
        }
    ]
    hfile = tmp_path / "jugnu_history.json"
    vfile = tmp_path / "jugnu_history.enc"
    bdir = tmp_path / "backups"

    vm = VaultManager(history_file=str(hfile), vault_file=str(vfile), backup_dir=str(bdir))
    vm.enable_vault("SecretPass123", legacy)
    vm.lock()
    migrated = vm.unlock("SecretPass123")

    assert len(migrated) == 1
    assert "tree" in migrated[0]
    msgs = migrated[0]["messages"]
    assert [m["content"] for m in msgs] == ["Hello", "Hi there!", "Oops", "Timeout"]
    assert msgs[0]["time"] == "10:00 AM"
    assert msgs[3]["is_error"] is True


def test_multi_depth_branching_edit_fork_and_persistence():
    tree = ChatTree()
    u1 = tree.append_message("user", "Explain Python GIL", timestamp="09:00 AM")
    a1 = tree.append_message("assistant", "GIL limits threads.", timestamp="09:01 AM")
    u2 = tree.append_message("user", "Any workaround?", timestamp="09:02 AM")
    a2 = tree.append_message("assistant", "Use multiprocessing.", timestamp="09:03 AM")

    assert [n.content for n in tree.active_path_nodes()] == [
        "Explain Python GIL", "GIL limits threads.", "Any workaround?", "Use multiprocessing."
    ]

    # Edit & fork at u2 creates sibling branch B
    u2_alt = tree.edit_and_fork(u2.id, "What about asyncio?", timestamp="09:04 AM")
    a2_alt = tree.append_message("assistant", "Use asyncio for I/O.", timestamp="09:05 AM")
    assert tree.sibling_info(u2_alt.id) == (2, 2)
    assert [n.content for n in tree.active_path_nodes()] == [
        "Explain Python GIL", "GIL limits threads.", "What about asyncio?", "Use asyncio for I/O."
    ]

    # Switch back to sibling 1 (u2) and confirm downstream branch is preserved
    tree.switch_sibling(u2_alt.id, -1)
    assert [n.content for n in tree.active_path_nodes()] == [
        "Explain Python GIL", "GIL limits threads.", "Any workaround?", "Use multiprocessing."
    ]

    # Fork after a1 starts fresh branch C
    tree.fork_at(a1.id)
    assert [n.id for n in tree.active_path_nodes()] == [u1.id, a1.id]
    u2_c = tree.append_message("user", "Compare with Java?", timestamp="09:06 AM")
    assert tree.sibling_info(u2_c.id) == (3, 3)

    # JSON persistence & checkout to branch B leaf + core/exporter integration
    reloaded = ChatTree.from_dict(json.loads(json.dumps(tree.to_dict())))
    reloaded.checkout(a2_alt.id)
    active_msgs = reloaded.active_messages()
    assert [m["content"] for m in active_msgs] == [
        "Explain Python GIL", "GIL limits threads.", "What about asyncio?", "Use asyncio for I/O."
    ]
    built = core.build_messages("System", active_msgs)
    assert built[-1]["content"] == "Use asyncio for I/O."

    md_export = ConversationExporter({"id": "c1", "title": "GIL", "messages": active_msgs}).to_markdown()
    assert "What about asyncio?" in md_export
    assert "Compare with Java?" not in md_export


def test_strings_have_symmetric_tree_keys():
    required = {
        "tree_btn",
        "tree_title",
        "tree_fork_btn",
        "tree_edit_fork_btn",
        "tree_checkout_btn",
        "tree_fork_done_status",
        "tree_edit_prompt_title",
        "tree_switched_status",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_cli_branching_commands_and_context(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    tree = ChatTree()
    u1 = tree.append_message("user", "Topic A")
    a1 = tree.append_message("assistant", "Reply A")

    fake_result = types.SimpleNamespace(ok=True, answer="Reply B", error=None, detail="")
    inputs = iter(["/branches", f"/fork {u1.id}", "Follow-up A2", f"/checkout {a1.id}", "exit"])
    with patch("builtins.input", lambda _prompt="": next(inputs)), \
         patch("assistant.chat", return_value=fake_result) as mock_chat:
        assistant.run_assistant(chat_tree=tree)

    out = capsys.readouterr().out
    assert "Conversation Branches:" in out
    assert f"Forked after [{u1.id}]" in out
    assert f"Checked out [{a1.id}]" in out
    sent_msgs = mock_chat.call_args[0][0]
    assert [m["content"] for m in sent_msgs[1:]] == ["Topic A", "Follow-up A2"]


def test_desktop_branch_navigation_edit_fork_and_explorer(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(desktop_app.JugnuApp, "warm_up", lambda self: None)
    monkeypatch.setattr("desktop_app.TTSManager", lambda *a, **k: types.SimpleNamespace(
        available=False, speaking=False, voices=[],
        stop=lambda: None, speak=lambda _t: None,
        apply_settings=lambda *_a: None, shutdown=lambda: None,
    ))

    legacy_chat = {
        "id": "branch-ui-1",
        "title": "Tree Chat",
        "messages": [
            {"role": "user", "content": "First prompt", "time": "10:00 AM"},
            {"role": "assistant", "content": "First reply", "time": "10:01 AM"},
        ],
    }
    (tmp_path / "jugnu_history.json").write_text(json.dumps([legacy_chat]), encoding="utf-8")

    root = tk.Tk()
    root.withdraw()
    try:
        app = desktop_app.JugnuApp(root)
        assert hasattr(app, "tree_btn")
        chat = app.current_chat()
        tree = ensure_chat_tree(chat)
        first_user_id = tree.active_path_nodes()[0].id

        # Edit & fork user prompt without triggering background thread
        edited = app.edit_and_fork_message(first_user_id, new_text="Alternate first prompt", trigger_send=False)
        assert edited is not None
        assert [m["content"] for m in chat["messages"]] == ["Alternate first prompt"]

        # Switch back to sibling #1 via inline branch switcher
        app.switch_message_branch(edited.id, -1)
        assert [m["content"] for m in chat["messages"]] == ["First prompt", "First reply"]

        # Explorer dialog lists branches and supports checkout
        win = app.open_tree_explorer_dialog()
        assert win.listbox.size() >= 3
        alt_idx = win.nodes_map.index(edited.id)
        win.listbox.selection_clear(0, "end")
        win.listbox.selection_set(alt_idx)
        win.do_checkout()
        assert [m["content"] for m in chat["messages"]] == ["Alternate first prompt"]
        win.destroy()
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        root.destroy()
