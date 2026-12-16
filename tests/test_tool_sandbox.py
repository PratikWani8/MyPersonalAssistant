"""Tests for Local Tool-Calling Agent Loop & Approval-Gated Workspace Sandbox (#132)."""
import json
import tkinter as tk
import types
from pathlib import Path
from unittest.mock import patch

import pytest

import assistant
import desktop_app
from strings import STRINGS
from tool_sandbox import ToolAgentLoop, execute_tool, resolve_safe_path


def test_path_traversal_strictly_blocked_and_safe_tools_work(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (ws / "hello.py").write_text("VALUE = 42\nprint('ok')\n", encoding="utf-8")

    with pytest.raises(PermissionError):
        resolve_safe_path(str(ws), "../secret.txt")
    with pytest.raises(PermissionError):
        execute_tool("read_workspace_file", {"path": str(outside)}, workspace_root=str(ws))
    with pytest.raises(PermissionError):
        execute_tool("list_directory", {"path": ".."}, workspace_root=str(ws))
    with pytest.raises(PermissionError):
        execute_tool("search_text", {"query": "SECRET", "path": ".."}, workspace_root=str(ws))

    assert "hello.py" in execute_tool("list_directory", {}, workspace_root=str(ws))
    assert "VALUE = 42" in execute_tool("read_workspace_file", {"path": "hello.py"}, workspace_root=str(ws))
    assert "hello.py:1: VALUE = 42" in execute_tool("search_text", {"query": "VALUE"}, workspace_root=str(ws))
    assert execute_tool("system_datetime", {}, workspace_root=str(ws))


def test_python_snippet_timeout_and_truncation(tmp_path: Path):
    ok_out = execute_tool("run_python_snippet", {"code": "print('hi ' * 400)"}, workspace_root=str(tmp_path), max_output=120)
    assert "truncated" in ok_out

    with pytest.raises(TimeoutError):
        execute_tool("run_python_snippet", {"code": "import time; time.sleep(5)", "timeout_s": 1}, workspace_root=str(tmp_path))


def test_tool_loop_native_json_fallback_denial_and_read_only_session(tmp_path: Path):
    (tmp_path / "data.txt").write_text("alpha=99\n", encoding="utf-8")
    prompts_seen = []

    def approval_cb(tool_name, args, is_ro):
        prompts_seen.append((tool_name, is_ro))
        if tool_name == "list_directory":
            return "allow_read_only"
        if tool_name == "run_python_snippet":
            return "deny"
        return "allow_once"

    responses = iter([
        {"ok": True, "content": "", "tool_calls": [{"function": {"name": "list_directory", "arguments": {}}}]},
        {"ok": True, "content": '{"tool": "read_workspace_file", "arguments": {"path": "data.txt"}}', "tool_calls": []},
        {"ok": True, "content": "", "tool_calls": [{"function": {"name": "run_python_snippet", "arguments": {"code": "print(1)"}}}]},
        {"ok": True, "content": "alpha is 99; snippet was denied.", "tool_calls": []},
    ])

    loop = ToolAgentLoop(workspace_root=str(tmp_path), approval_cb=approval_cb, max_iterations=5)
    with patch("tool_sandbox.chat_raw", side_effect=lambda *a, **k: next(responses)):
        res = loop.run([{"role": "system", "content": "SYS"}, {"role": "user", "content": "Inspect"}])

    assert res.ok is True
    assert "alpha is 99" in res.answer
    # read_workspace_file skipped extra prompt because list_directory granted allow_read_only,
    # whereas run_python_snippet is NOT read-only so it still prompted!
    assert prompts_seen == [("list_directory", True), ("run_python_snippet", False)]
    assert [t["approved"] for t in res.trace] == [True, True, False]
    assert "alpha=99" in res.trace[1]["output"]
    assert res.trace[2]["output"] == "Tool call denied by user."


def test_strings_have_symmetric_tool_keys():
    required = {
        "tools_btn_on",
        "tools_btn_off",
        "tool_approval_title",
        "tool_approval_body",
        "tool_approve_once_btn",
        "tool_allow_ro_btn",
        "tool_deny_btn",
        "tool_trace_show",
        "tool_trace_hide",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_cli_tools_toggle_and_approval_prompt(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "info.txt").write_text("hello cli\n", encoding="utf-8")

    raw_replies = iter([
        {"ok": True, "content": "", "tool_calls": [{"function": {"name": "read_workspace_file", "arguments": {"path": "info.txt"}}}]},
        {"ok": True, "content": "File contains hello cli.", "tool_calls": []},
    ])
    inputs = iter(["/tools on", "Check info.txt", "a", "exit"])
    with patch("builtins.input", lambda _prompt="": next(inputs)), \
         patch("tool_sandbox.chat_raw", side_effect=lambda *a, **k: next(raw_replies)):
        assistant.run_assistant(workspace_root=str(tmp_path))

    out = capsys.readouterr().out
    assert "Workspace tool loop set to: on" in out
    assert "[Tool Trace]" in out
    assert "read_workspace_file (APPROVED)" in out
    assert "File contains hello cli." in out


def test_desktop_tool_toggle_approval_modal_and_collapsible_trace(tmp_path: Path, monkeypatch):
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
        assert app.tools_enabled is False
        assert app.toggle_tools_enabled() is True

        # Modal approval returns allow_read_only cleanly
        modal = app.show_tool_approval_modal("list_directory", {"path": "."}, True)
        modal.pick("allow_read_only")
        assert modal.decision_ref[0] == "allow_read_only"

        # ToolAgentLoop run via ask_ollama with mocked chat_raw & non-blocking approval
        (tmp_path / "app.txt").write_text("tool_ok\n", encoding="utf-8")
        app.tool_loop = ToolAgentLoop(workspace_root=str(tmp_path), approval_cb=lambda *_a: "allow_once")
        chat_id = "tool-ui-1"
        app.chats.append({
            "id": chat_id,
            "title": "Tools Chat",
            "messages": [{"role": "user", "content": "Read app.txt"}],
        })
        raw_replies = iter([
            {"ok": True, "content": "", "tool_calls": [{"function": {"name": "read_workspace_file", "arguments": {"path": "app.txt"}}}]},
            {"ok": True, "content": "Contains tool_ok.", "tool_calls": []},
        ])
        captured_finish = {}
        with patch("tool_sandbox.chat_raw", side_effect=lambda *a, **k: next(raw_replies)), \
             patch.object(app.root, "after", side_effect=lambda _ms, fn=None: fn() if fn else None), \
             patch.object(app, "finish_answer", side_effect=lambda ans, cid, is_error=False, trace=None: captured_finish.update({"ans": ans, "trace": trace})):
            app.ask_ollama(chat_id)

        assert captured_finish["ans"] == "Contains tool_ok."
        assert len(captured_finish["trace"]) == 1

        # Collapsible trace card toggles cleanly in bubble
        app.add_bubble("assistant", "Contains tool_ok.", timestamp="10:00 AM", trace=captured_finish["trace"])
        bubble_row = app.messages_frame.winfo_children()[-1]
        bubble_widget = bubble_row.winfo_children()[0]
        assert hasattr(bubble_widget, "trace_btn")
        bubble_widget.toggle_trace()
        assert "Hide Trace" in bubble_widget.trace_btn.cget("text")
        bubble_widget.toggle_trace()
        assert "Tool Trace" in bubble_widget.trace_btn.cget("text")
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        root.destroy()
