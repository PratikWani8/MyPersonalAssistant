"""Tests for Custom Quick-Action Macro Builder (#123)."""
import json
import tkinter as tk
import types
from pathlib import Path
from unittest.mock import patch

import pytest

import assistant
import desktop_app
from macros import MacroManager, QuickMacro, shortcut_to_tk_sequence
from strings import STRINGS


def test_macro_crud_validation_and_persistence(tmp_path: Path):
    mfile = tmp_path / "macros.json"
    mgr = MacroManager(filepath=str(mfile))

    names = [m.name for m in mgr.list_macros()]
    assert "Explain Clipboard Error" in names
    assert "Summarize Selection" in names
    assert "Convert to SQL" in names

    created = mgr.create_macro(
        name="Refactor Helper",
        prompt_prefix="Refactor cleanly:\n{{selection}}\nContext:\n{{clipboard}}",
        shortcut="Ctrl+Alt+4",
        persona_id="senior_reviewer",
        model="qwen2.5:3b",
    )
    assert created.shortcut == "Ctrl+Alt+4"
    assert mgr.get_macro("Ctrl+Alt+4").id == created.id

    reloaded = MacroManager(filepath=str(mfile))
    found = reloaded.get_macro("Refactor Helper")
    assert found is not None
    assert found.model == "qwen2.5:3b"
    assert found.persona_id == "senior_reviewer"

    updated = reloaded.update_macro(created.id, model="mistral:latest")
    assert updated.model == "mistral:latest"

    with pytest.raises(ValueError, match="already exists"):
        reloaded.create_macro(name="Refactor Helper", prompt_prefix="dup")

    with pytest.raises(ValueError, match="Invalid macro shortcut"):
        reloaded.create_macro(name="Bad Key", prompt_prefix="hi", shortcut="Win+9")

    with pytest.raises(ValueError, match="cannot be deleted"):
        reloaded.delete_macro("explain_clipboard_error")

    assert reloaded.delete_macro(created.id) is True
    assert reloaded.delete_macro("missing") is False

    # Corrupt JSON recovers built-ins cleanly
    mfile.write_text("{bad json", encoding="utf-8")
    recovered = MacroManager(filepath=str(mfile))
    assert len(recovered.list_macros()) >= 3


def test_macro_variable_rendering_single_pass_and_fallback():
    macro = QuickMacro(
        id="m1",
        name="Inspect",
        prompt_prefix="Selection={{selection}} | Clip={{clipboard}}",
    )
    # Single-pass prevents double substitution of {{clipboard}} inside selection
    out = macro.render(clipboard="SECRET_CLIP", selection="literal {{clipboard}}")
    assert out == "Selection=literal {{clipboard}} | Clip=SECRET_CLIP"

    plain = QuickMacro(id="m2", name="Plain", prompt_prefix="Explain concisely:")
    assert plain.render(selection="def f(): pass") == "Explain concisely:\n\ndef f(): pass"
    assert shortcut_to_tk_sequence("Ctrl+Alt+1") == "<Control-Alt-1>"
    assert shortcut_to_tk_sequence("Ctrl+Shift+m") == "<Control-Shift-M>"


def test_macro_json_import_export(tmp_path: Path):
    src_mgr = MacroManager(filepath=str(tmp_path / "src_macros.json"))
    src_mgr.create_macro(
        name="Write Unit Test",
        prompt_prefix="Write pytest for:\n{{selection}}",
        shortcut="Ctrl+Alt+9",
        persona_id="python_architect",
        model="qwen2.5:3b",
    )
    export_path = tmp_path / "exported.json"
    raw_json = src_mgr.export_json(str(export_path), include_builtin=False)
    data = json.loads(raw_json)
    assert len(data["macros"]) == 1
    assert data["macros"][0]["name"] == "Write Unit Test"

    dst_mgr = MacroManager(filepath=str(tmp_path / "dst_macros.json"))
    imported = dst_mgr.import_json(str(export_path))
    assert len(imported) == 1
    assert dst_mgr.get_macro("Write Unit Test").model == "qwen2.5:3b"

    # Overwrite support
    modified_payload = json.dumps({
        "macros": [{
            "name": "Write Unit Test",
            "prompt_prefix": "Updated pytest:\n{{selection}}",
            "model": "mistral:latest",
        }]
    })
    overwritten = dst_mgr.import_json(modified_payload, overwrite=True)
    assert overwritten[0].model == "mistral:latest"

    with pytest.raises(ValueError, match="Invalid macro JSON"):
        dst_mgr.import_json("{not valid")


def test_strings_have_symmetric_macro_keys():
    required = {
        "macros_btn",
        "macros_title",
        "macro_name_label",
        "macro_shortcut_label",
        "macro_persona_label",
        "macro_model_label",
        "macro_prefix_label",
        "macro_run_btn",
        "macro_save_btn",
        "macro_new_btn",
        "macro_delete_btn",
        "macro_import_btn",
        "macro_export_btn",
        "macro_ran_status",
        "macro_error_title",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_cli_macros_commands(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    m_mgr = MacroManager(filepath=str(tmp_path / "cli_macros.json"))
    m_mgr.create_macro(
        name="SQL Gen",
        prompt_prefix="To SQL: {{selection}}",
        shortcut="Ctrl+Alt+5",
        model="qwen2.5:3b",
    )

    fake_result = types.SimpleNamespace(ok=True, answer="SELECT * FROM users;", error=None, detail="")
    inputs = iter(["/macros", "/macro SQL Gen get all active users", "exit"])
    with patch("builtins.input", lambda _prompt="": next(inputs)), \
         patch("assistant.chat", return_value=fake_result) as mock_chat:
        assistant.run_assistant(macro_manager=m_mgr)

    out = capsys.readouterr().out
    assert "Quick-Action Macros:" in out
    assert "Explain Clipboard Error" in out
    assert "SELECT * FROM users;" in out
    assert mock_chat.call_args[0][0][-1]["content"] == "To SQL: get all active users"
    assert mock_chat.call_args[1]["model"] == "qwen2.5:3b"


def test_desktop_macro_builder_and_execution(tmp_path: Path, monkeypatch):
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
        assert hasattr(app, "macros_btn")

        win = app.open_macros_dialog()
        win.do_new()
        win.name_entry.insert(0, "Fix Trace")
        win.shortcut_entry.insert(0, "Ctrl+Alt+6")
        win.persona_entry.delete(0, "end")
        win.persona_entry.insert(0, "debugger")
        win.model_entry.insert(0, "mistral:latest")
        win.prefix_text.insert("1.0", "Fix:\n{{clipboard}}\nNote:\n{{selection}}")
        saved = win.do_save()
        assert saved is not None

        root.clipboard_clear()
        root.clipboard_append("KeyError: 'x'")
        app.input_box.insert("1.0", "in parse()")
        rendered = app.run_macro(saved.id, send=False)
        assert rendered == "Fix:\nKeyError: 'x'\nNote:\nin parse()"
        assert app.current_persona_id == "debugger"
        assert app.input_box.get("1.0", "end-1c") == rendered

        # Verify model override passed to ask_ollama
        chat_id = "macro-chat-1"
        app.chats.append({
            "id": chat_id,
            "title": "Macro Test",
            "persona_id": "debugger",
            "model_override": "mistral:latest",
            "messages": [{"role": "user", "content": rendered}],
        })
        captured = {}

        def fake_chat(msgs, **kwargs):
            captured["kwargs"] = kwargs
            return types.SimpleNamespace(ok=True, answer="Fixed!", error=None, detail="")

        with patch("desktop_app.ollama_chat", side_effect=fake_chat), \
             patch.object(app.root, "after", side_effect=lambda _ms, fn=None: None):
            app.ask_ollama(chat_id)

        assert captured["kwargs"]["model"] == "mistral:latest"
        win.destroy()
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        root.destroy()
