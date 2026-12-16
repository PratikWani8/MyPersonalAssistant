"""Tests for Ollama Offline Retry Connection & Auto-Recheck (#15)."""
import threading
import tkinter as tk
import types
from pathlib import Path
from unittest.mock import patch

import core
import desktop_app
from strings import STRINGS


def test_strings_have_connecting_and_retry_keys():
    for lang in ("en", "hinglish"):
        assert "status_connecting" in STRINGS[lang]
        assert "status_offline" in STRINGS[lang]
        assert "status_ready" in STRINGS[lang]
        assert "retry_conn_btn" in STRINGS[lang]


def test_offline_retry_button_recovery_and_no_duplicate_checks(tmp_path: Path, monkeypatch):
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
        # Restore real warm_up bound to app instance
        app.warm_up = types.MethodType(desktop_app.JugnuApp.warm_up.__wrapped__ if hasattr(desktop_app.JugnuApp.warm_up, "__wrapped__") else desktop_app.JugnuApp.warm_up, app)
        monkeypatch.undo()
        app.warm_up = lambda: desktop_app.JugnuApp.warm_up(app)

        assert app._status[0] == "status_connecting"
        assert "Connecting" in app.status.cget("text")

        # Simulate offline state
        app.set_status("status_offline")
        assert app._status[0] == "status_offline"
        assert bool(app.retry_btn.winfo_manager()) is True
        assert app._offline_retry_timer is not None

        # Prevent duplicate checks while a check is already running
        started = threading.Event()
        release = threading.Event()
        call_count = [0]

        def slow_chat(*_a, **_kw):
            call_count[0] += 1
            started.set()
            release.wait(2)
            return core.ChatResult(answer="OK")

        import queue
        ui_q = queue.SimpleQueue()
        orig_after = root.after

        def thread_safe_after(ms, fn=None, *args):
            if threading.current_thread() is threading.main_thread():
                return orig_after(ms, fn, *args)
            if fn is not None:
                ui_q.put(fn)
            return None

        with patch("desktop_app.ollama_chat", side_effect=slow_chat), \
             patch.object(app.root, "after", side_effect=thread_safe_after):
            assert app.retry_connection() is True
            assert app._status[0] == "status_connecting"
            assert started.wait(2)
            # Duplicate retry while active is ignored cleanly
            assert app.retry_connection() is False
            assert call_count[0] == 1
            release.set()

            for _ in range(40):
                while not ui_q.empty():
                    ui_q.get_nowait()()
                root.update()
                if app._status[0] == "status_ready":
                    break
                threading.Event().wait(0.05)

        assert app._status[0] == "status_ready"
        assert bool(app.retry_btn.winfo_manager()) is False
        assert app._offline_retry_timer is None
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        root.destroy()
