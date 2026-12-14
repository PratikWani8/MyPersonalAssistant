"""Tests for Workspace Profiles & Project-Scoped Context Switching (#121)."""
import json
import tkinter as tk
import types
from pathlib import Path
from unittest.mock import patch

import pytest

import assistant
import desktop_app
from strings import STRINGS
from workspace_profiles import WorkspaceManager, WorkspaceProfile


def test_workspace_crud_persistence_and_switching(tmp_path: Path):
    ws_file = tmp_path / "workspaces.json"
    mgr = WorkspaceManager(filepath=str(ws_file))

    names = [p.name for p in mgr.list_profiles()]
    assert "General" in names
    assert "Python Coding" in names
    assert "Academic Study" in names
    assert "Technical Writing" in names
    assert mgr.get_active_profile().id == "general"

    created = mgr.create_profile(
        name="ML Research",
        default_model="qwen2.5:3b",
        persona_id="python_architect",
        temperature=0.3,
        num_ctx=16384,
        pinned_notes="Cite metrics and benchmark seeds.",
    )
    assert created.name == "ML Research"
    assert created.default_model == "qwen2.5:3b"
    assert created.num_ctx == 16384

    switched = mgr.switch_profile("ML Research")
    assert switched.id == created.id
    assert "Cite metrics" in switched.format_context_notes()

    # Reload from disk and verify persistence across restarts
    reloaded = WorkspaceManager(filepath=str(ws_file))
    active = reloaded.get_active_profile()
    assert active.name == "ML Research"
    assert active.default_model == "qwen2.5:3b"
    assert active.temperature == 0.3

    updated = reloaded.update_profile(created.id, temperature=0.45, pinned_notes="Updated notes")
    assert updated.temperature == 0.45
    assert "Updated notes" in reloaded.get_profile("ML Research").pinned_notes

    assert reloaded.delete_profile(created.id) is True
    assert reloaded.get_profile("ML Research") is None
    assert reloaded.get_active_profile().id == "general"
    assert reloaded.delete_profile("missing") is False


def test_workspace_validation_and_corrupt_recovery(tmp_path: Path):
    ws_file = tmp_path / "workspaces.json"
    mgr = WorkspaceManager(filepath=str(ws_file))

    with pytest.raises(ValueError, match="already exists"):
        mgr.create_profile(name="Python Coding")

    with pytest.raises(ValueError, match="cannot be empty"):
        mgr.create_profile(name="   ")

    with pytest.raises(ValueError, match="temperature"):
        mgr.create_profile(name="Bad Temp", temperature=3.5)

    with pytest.raises(ValueError, match="num_ctx"):
        mgr.create_profile(name="Bad Ctx", num_ctx=128)

    with pytest.raises(ValueError, match="not found"):
        mgr.switch_profile("nonexistent_workspace")

    with pytest.raises(ValueError, match="cannot be deleted"):
        mgr.delete_profile("general")

    # Corrupted JSON recovers built-in defaults cleanly
    ws_file.write_text("{corrupt json", encoding="utf-8")
    recovered = WorkspaceManager(filepath=str(ws_file))
    assert recovered.get_active_profile().id == "general"
    assert len(recovered.list_profiles()) >= 4


def test_strings_have_symmetric_workspace_keys():
    required = {
        "ws_header_btn",
        "ws_menu_manage",
        "ws_dialog_title",
        "ws_name_label",
        "ws_model_label",
        "ws_persona_label",
        "ws_temp_label",
        "ws_ctx_label",
        "ws_notes_label",
        "ws_switch_btn",
        "ws_save_btn",
        "ws_new_btn",
        "ws_delete_btn",
        "ws_switched_status",
        "ws_error_title",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_cli_workspace_command_and_ask_ai_options(tmp_path: Path, capsys):
    ws_mgr = WorkspaceManager(filepath=str(tmp_path / "cli_workspaces.json"))
    ws_mgr.create_profile(
        name="Backend Sprint",
        default_model="mistral:latest",
        persona_id="senior_reviewer",
        temperature=0.2,
        num_ctx=8192,
        pinned_notes="Target Python 3.11 and FastAPI.",
    )

    fake_result = types.SimpleNamespace(ok=True, answer="Ready!", error=None, detail="")
    inputs = iter(["/workspace", "/workspace Backend Sprint", "Check route", "exit"])
    with patch("builtins.input", lambda _prompt="": next(inputs)), \
         patch("assistant.chat", return_value=fake_result) as mock_chat:
        assistant.run_assistant(workspace_manager=ws_mgr)

    out = capsys.readouterr().out
    assert "Workspace Profiles:" in out
    assert "Switched to 'Backend Sprint'" in out
    assert ws_mgr.get_active_profile().name == "Backend Sprint"

    sent_msgs = mock_chat.call_args[0][0]
    sent_kwargs = mock_chat.call_args[1]
    assert "Target Python 3.11 and FastAPI." in sent_msgs[0]["content"]
    assert sent_kwargs["model"] == "mistral:latest"
    assert sent_kwargs["options"] == {"temperature": 0.2, "num_ctx": 8192}


def test_desktop_workspace_switching_and_ollama_options(tmp_path: Path, monkeypatch):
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
        assert hasattr(app, "workspace_btn")

        win = app.open_workspace_dialog()
        win.do_new()
        win.name_entry.insert(0, "Docs Sprint")
        win.model_entry.insert(0, "qwen2.5:3b")
        win.persona_entry.delete(0, "end")
        win.persona_entry.insert(0, "writing_tutor")
        win.temp_entry.delete(0, "end")
        win.temp_entry.insert(0, "0.35")
        win.ctx_entry.delete(0, "end")
        win.ctx_entry.insert(0, "12288")
        win.notes_text.insert("1.0", "Use concise Sphinx docstrings.")

        activated = win.do_activate()
        assert activated is not None
        assert app.workspace_manager.get_active_profile().name == "Docs Sprint"
        assert "Docs Sprint" in app.workspace_btn.cget("text")
        assert app.current_persona_id == "writing_tutor"

        chat_id = "ws-chat-1"
        app.chats.append({
            "id": chat_id,
            "title": "Docs Chat",
            "persona_id": "writing_tutor",
            "messages": [{"role": "user", "content": "Document this helper."}],
        })

        captured = {}

        def fake_chat(msgs, **kwargs):
            captured["msgs"] = msgs
            captured["kwargs"] = kwargs
            return types.SimpleNamespace(ok=True, answer="Docstring updated.", error=None, detail="")

        with patch("desktop_app.ollama_chat", side_effect=fake_chat), \
             patch.object(app.root, "after", side_effect=lambda _ms, fn=None: None):
            app.ask_ollama(chat_id)

        assert "Use concise Sphinx docstrings." in captured["msgs"][0]["content"]
        assert captured["kwargs"]["model"] == "qwen2.5:3b"
        assert captured["kwargs"]["options"]["temperature"] == 0.35
        assert captured["kwargs"]["options"]["num_ctx"] == 12288
        win.destroy()
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        root.destroy()
