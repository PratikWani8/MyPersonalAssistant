"""Tests for Local HTML & Documentation Reader with Citation Grounding (#120)."""
import os
import tkinter as tk
from pathlib import Path
import types
from unittest.mock import MagicMock, patch

import pytest
import requests

import assistant
import desktop_app
from strings import STRINGS
from web_reader import DocChunk, WebDocument, chunk_markdown, html_to_markdown, read_document


SAMPLE_HTML = """<!DOCTYPE html>
<html>
<head>
  <title>Jugnu API Guide</title>
  <style>.nav { color: red; }</style>
  <script>console.log("tracking ad");</script>
</head>
<body>
  <nav><a href="/home">Home</a> | <a href="/docs">Docs</a></nav>
  <div class="ad-banner">Buy Pro Now!</div>
  <div role="complementary">Related Sponsor Link</div>
  <main>
    <h1>Getting Started</h1>
    <p>Install the package with <code>pip install jugnu</code> and read <a href="https://example.com/setup">Setup Docs</a>.</p>
    <pre>jugnu --init</pre>
    <h2>Configuration</h2>
    <p>Set <strong>OLLAMA_HOST</strong> before starting the server.</p>
    <ul><li>Port 11434</li><li>Model llama3.2</li></ul>
  </main>
  <footer>Copyright 2026 Jugnu</footer>
</body>
</html>
"""


def test_html_to_markdown_strips_boilerplate_and_formats_structure():
    title, md = html_to_markdown(SAMPLE_HTML)
    assert title == "Jugnu API Guide"
    assert "# Getting Started" in md
    assert "## Configuration" in md
    assert "`pip install jugnu`" in md
    assert "[Setup Docs](https://example.com/setup)" in md
    assert "```\njugnu --init\n```" in md
    assert "**OLLAMA_HOST**" in md
    assert "- Port 11434" in md

    for noise in ("tracking ad", "Buy Pro Now", "Related Sponsor Link", "Copyright 2026", "/home", ".nav"):
        assert noise not in md


def test_chunk_markdown_numbers_chunks_and_formats_citation_context():
    md = (
        "# Intro\n\nShort overview of Jugnu.\n\n"
        "# Authentication\n\n" + ("Bearer token rules apply here. " * 20) + "\n\n"
        "# Endpoints\n\nUse POST /api/chat for inference."
    )
    chunks = chunk_markdown(md, max_chars=250)
    assert len(chunks) >= 3
    assert [c.index for c in chunks] == list(range(1, len(chunks) + 1))
    assert chunks[0].citation_id == "[Doc #1]"
    assert chunks[0].heading == "Intro"

    doc = WebDocument(source="guide.html", title="API Guide", markdown=md, chunks=chunks)
    ctx = doc.format_context(query="How do I call /api/chat endpoints?", max_chunks=2)
    assert "Documentation Context (API Guide):" in ctx
    assert "[Doc #1]" in ctx or any(c.citation_id in ctx for c in chunks)
    assert "/api/chat" in ctx


def test_read_document_local_file_and_file_uri(tmp_path: Path):
    html_file = tmp_path / "local_doc.html"
    html_file.write_text(SAMPLE_HTML, encoding="utf-8")

    doc = read_document(str(html_file))
    assert doc.title == "Jugnu API Guide"
    assert len(doc.chunks) >= 2
    assert doc.chunks[0].citation_id == "[Doc #1]"

    uri = html_file.as_uri()
    doc_uri = read_document(uri)
    assert doc_uri.title == "Jugnu API Guide"
    assert doc_uri.markdown == doc.markdown


def test_read_document_url_success_and_error_handling():
    mock_resp = MagicMock()
    mock_resp.text = SAMPLE_HTML
    mock_resp.raise_for_status.return_value = None

    with patch("web_reader.requests.get", return_value=mock_resp) as mock_get:
        doc = read_document("https://docs.example.com/guide")
        mock_get.assert_called_once()
        assert doc.title == "Jugnu API Guide"
        assert "[Doc #1]" in doc.format_context()

    with pytest.raises(ValueError, match="Please provide"):
        read_document("   ")

    with pytest.raises(ValueError, match="Invalid URL"):
        read_document("https:///missing-host")

    with pytest.raises(ValueError, match="Unsupported scheme"):
        read_document("ftp://example.com/file.html")

    with pytest.raises(FileNotFoundError):
        read_document("/nonexistent/path/doc.html")

    with patch("web_reader.requests.get", side_effect=requests.ConnectionError("offline")):
        with pytest.raises(ConnectionError, match="Offline or unreachable"):
            read_document("https://docs.example.com/offline")

    with patch("web_reader.requests.get", side_effect=requests.Timeout("slow")):
        with pytest.raises(TimeoutError, match="Timed out"):
            read_document("https://docs.example.com/slow")

    bad_resp = MagicMock()
    bad_resp.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
    with patch("web_reader.requests.get", return_value=bad_resp):
        with pytest.raises(RuntimeError, match="HTTP error"):
            read_document("https://docs.example.com/missing")


def test_strings_have_symmetric_doc_keys():
    required = {
        "doc_attach_btn",
        "doc_dialog_title",
        "doc_prompt_label",
        "doc_browse_btn",
        "doc_load_btn",
        "doc_clear_btn",
        "doc_attached_status",
        "doc_cleared_status",
        "doc_error_title",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_cli_read_command_and_citation_grounding(tmp_path: Path, capsys):
    html_file = tmp_path / "cli_doc.html"
    html_file.write_text(SAMPLE_HTML, encoding="utf-8")

    fake_result = types.SimpleNamespace(ok=True, answer="Run `jugnu --init` [Doc #1].", error=None, detail="")
    with patch("assistant.chat", return_value=fake_result) as mock_chat:
        reply = assistant.ask_ai(
            "How do I initialize Jugnu?",
            doc_context="Documentation Context:\n[Doc #1] (Getting Started)\njugnu --init",
        )
        assert "[Doc #1]" in reply
        sent_messages = mock_chat.call_args[0][0]
        assert "[Doc #1]" in sent_messages[0]["content"]

    inputs = iter([f"/read {html_file}", "How do I init?", "/read clear", "exit"])
    with patch("builtins.input", lambda _prompt="": next(inputs)), \
         patch("assistant.chat", return_value=fake_result) as mock_chat:
        assistant.run_assistant()

    out = capsys.readouterr().out
    assert "[Doc Reader] Loaded" in out
    assert "Cleared attached document" in out
    sent_messages = mock_chat.call_args[0][0]
    assert "Jugnu API Guide" in sent_messages[0]["content"]


def test_desktop_attach_doc_ui_and_ollama_grounding(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(desktop_app.JugnuApp, "warm_up", lambda self: None)
    monkeypatch.setattr("desktop_app.TTSManager", lambda *a, **k: types.SimpleNamespace(
        available=False, speaking=False, voices=[],
        stop=lambda: None, speak=lambda _t: None,
        apply_settings=lambda *_a: None, shutdown=lambda: None,
    ))
    html_file = tmp_path / "ui_doc.html"
    html_file.write_text(SAMPLE_HTML, encoding="utf-8")

    root = tk.Tk()
    root.withdraw()
    try:
        app = desktop_app.JugnuApp(root)
        assert hasattr(app, "attach_doc_btn")
        assert app.attached_doc is None

        win = app.open_attach_doc_dialog()
        win.path_entry.delete(0, "end")
        win.path_entry.insert(0, str(html_file))
        loaded = win.do_load()
        assert loaded is not None
        assert app.attached_doc.title == "Jugnu API Guide"
        assert str(len(loaded.chunks)) in app.attach_doc_btn.cget("text")

        # Verify ask_ollama injects attached document citation context
        chat_id = "test-doc-chat"
        app.chats.append({
            "id": chat_id,
            "title": "Doc Test",
            "messages": [{"role": "user", "content": "What command initializes Jugnu?"}],
        })

        captured_messages = []

        def fake_chat(msgs, **_kwargs):
            captured_messages.append(msgs)
            return types.SimpleNamespace(ok=True, answer="Use `jugnu --init` [Doc #1].", error=None, detail="")

        with patch("desktop_app.ollama_chat", side_effect=fake_chat), \
             patch.object(app.root, "after", side_effect=lambda _ms, fn=None: None):
            app.ask_ollama(chat_id)

        assert captured_messages
        assert "Jugnu API Guide" in captured_messages[0][0]["content"]
        assert "[Doc #1]" in captured_messages[0][0]["content"]

        # Verify Clear removes attached doc
        win2 = app.open_attach_doc_dialog()
        win2.do_clear()
        assert app.attached_doc is None
        win2.destroy()
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        root.destroy()
