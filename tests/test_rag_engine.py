"""Tests for Local Semantic Vector Knowledge Base & Multi-Document RAG (#129)."""
import json
import tkinter as tk
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

import assistant
import core
import desktop_app
from rag_engine import RAGEngine, chunk_file_content
from strings import STRINGS


def _make_sample_docs(base: Path) -> Path:
    docs = base / "kb_docs"
    docs.mkdir()
    (docs / "architecture.md").write_text(
        "# System Overview\nJugnu runs locally via Ollama.\n\n"
        "# Security Vault\nThe vault encrypts chat history with AES-GCM and Argon2.\n",
        encoding="utf-8",
    )
    (docs / "helpers.py").write_text(
        "def compute_checksum(data: bytes) -> str:\n"
        "    \"\"\"Return SHA256 digest for integrity verification.\"\"\"\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )
    (docs / "notes.txt").write_text(
        "SQLite tuning tips: enable WAL mode for concurrent reads.\n",
        encoding="utf-8",
    )
    (docs / "config.json").write_text('{"port": 8080, "cache_ttl": 300}\n', encoding="utf-8")
    (docs / "metrics.csv").write_text("model,tps\nllama,42.5\n", encoding="utf-8")
    # Ignored directory and unsupported extension
    ignored = docs / "__pycache__"
    ignored.mkdir()
    (ignored / "noise.py").write_text("vault encrypts history\n", encoding="utf-8")
    (docs / "image.png").write_bytes(b"binary")
    return docs


def test_core_embed_texts_success_and_graceful_fallback():
    ok_resp = MagicMock()
    ok_resp.json.return_value = {"embedding": [0.5, 0.25, 0.75]}
    ok_resp.raise_for_status.return_value = None

    with patch("core.requests.post", return_value=ok_resp) as post:
        res = core.embed_texts(["hello", "world"], model="nomic-embed-text")
        assert post.call_count == 2
        assert res["ok"] is True
        assert res["fallback"] is False
        assert len(res["embeddings"]) == 2

    assert core.embed_texts([])["embeddings"] == []

    with patch("core.requests.post", side_effect=requests.ConnectionError("offline")):
        fail_res = core.embed_texts(["hello"])
        assert fail_res["ok"] is False
        assert fail_res["fallback"] is True
        assert fail_res["error"] == core.ERROR_CONNECTION

    bad_resp = MagicMock()
    bad_resp.json.return_value = {"no_embedding": []}
    bad_resp.raise_for_status.return_value = None
    with patch("core.requests.post", return_value=bad_resp):
        inv_res = core.embed_texts(["hello"])
        assert inv_res["ok"] is False
        assert inv_res["fallback"] is True


def test_chunk_file_content_tracks_sections_and_lines():
    md = "# Alpha\nFirst line\nSecond line\n# Beta\nThird line"
    chunks = chunk_file_content(md, "guide.md", max_chars=500)
    assert len(chunks) == 2
    assert chunks[0]["section"] == "Alpha"
    assert chunks[0]["start_line"] == 1
    assert chunks[1]["section"] == "Beta"
    assert chunks[1]["start_line"] == 4

    py_code = "def foo():\n    return 1\n\nclass Bar:\n    pass\n"
    py_chunks = chunk_file_content(py_code, "mod.py", max_chars=500)
    assert [c["section"] for c in py_chunks] == ["def foo", "class Bar"]


def test_rag_incremental_hash_dedup_pruning_and_lexical_fallback(tmp_path: Path):
    docs = _make_sample_docs(tmp_path)
    idx_file = tmp_path / "rag_index.json"
    engine = RAGEngine(index_path=str(idx_file))

    with patch("rag_engine.embed_texts", return_value={"ok": False, "fallback": True, "embeddings": []}):
        first = engine.index_path_source(str(docs), collection="proj")
        assert first["indexed_files"] == 5
        assert first["skipped_unchanged"] == 0
        assert first["mode"] == "lexical_fallback"

        # Second pass with unchanged files skips all 5 cleanly
        second = engine.index_path_source(str(docs), collection="proj")
        assert second["indexed_files"] == 0
        assert second["skipped_unchanged"] == 5

        # Update one file and delete another
        (docs / "notes.txt").write_text("Postgres vacuum and WAL tuning guide.\n", encoding="utf-8")
        (docs / "metrics.csv").unlink()
        third = engine.index_path_source(str(docs), collection="proj")
        assert third["indexed_files"] == 1
        assert third["skipped_unchanged"] == 3

    res = engine.search("How does Security Vault encrypt history?", collection="proj")
    assert res["mode"] == "lexical_fallback"
    assert res["results"]
    top = res["results"][0]
    assert top.citation_id == "[KB #1]"
    assert "architecture.md" in top.source_label
    assert "AES-GCM" in top.chunk.text

    ctx = engine.format_context("SQLite Postgres WAL tuning", collection="proj")
    assert "Knowledge Base Context:" in ctx
    assert "[KB #1]" in ctx
    assert "notes.txt" in ctx


def test_rag_hybrid_semantic_retrieval_and_collections(tmp_path: Path):
    docs = _make_sample_docs(tmp_path)
    idx_file = tmp_path / "rag_hybrid.json"
    engine = RAGEngine(index_path=str(idx_file))

    def fake_embed(texts, model=None, timeout=15):
        vecs = []
        for t in texts:
            low = t.lower()
            if "checksum" in low or "sha256" in low or "digest" in low:
                vecs.append([1.0, 0.0, 0.0])
            elif "vault" in low or "encrypt" in low:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return {"ok": True, "embeddings": vecs, "fallback": False, "error": None}

    with patch("rag_engine.embed_texts", side_effect=fake_embed):
        rep = engine.index_path_source(str(docs), collection="core_col")
        assert rep["mode"] == "hybrid"

        search_res = engine.search("integrity digest verification", collection="core_col")
        assert search_res["mode"] == "hybrid"
        assert search_res["results"]
        assert "helpers.py" in search_res["results"][0].source_label

    # Reload from disk + collection clear
    reloaded = RAGEngine(index_path=str(idx_file))
    assert "core_col" in reloaded.list_collections()
    assert reloaded.clear("core_col") > 0
    assert reloaded.stats("core_col")["chunks"] == 0


def test_strings_have_symmetric_kb_keys():
    required = {
        "kb_btn",
        "kb_title",
        "kb_folder_label",
        "kb_collection_label",
        "kb_browse_btn",
        "kb_index_btn",
        "kb_clear_btn",
        "kb_toggle_label",
        "kb_search_label",
        "kb_search_btn",
        "kb_status_indexed",
        "kb_status_cleared",
        "kb_empty",
        "kb_error_title",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_cli_kb_commands_and_grounding(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    docs = _make_sample_docs(tmp_path)
    kb = RAGEngine(index_path=str(tmp_path / "cli_kb.json"))
    fake_result = types.SimpleNamespace(ok=True, answer="Uses AES-GCM [KB #1].", error=None, detail="")

    inputs = iter([
        f"/kb add {docs}",
        "/kb search Security Vault",
        "How does Security Vault work?",
        "/kb clear",
        "exit",
    ])
    with patch("builtins.input", lambda _prompt="": next(inputs)), \
         patch("rag_engine.embed_texts", return_value={"ok": False, "fallback": True, "embeddings": []}), \
         patch("assistant.chat", return_value=fake_result) as mock_chat:
        assistant.run_assistant(rag_engine=kb)

    out = capsys.readouterr().out
    assert "[Knowledge Base] Indexed 5 files" in out
    assert "[KB #1]" in out
    assert "Cleared" in out
    sys_msg = mock_chat.call_args[0][0][0]["content"]
    assert "Knowledge Base Context:" in sys_msg
    assert "AES-GCM" in sys_msg


def test_desktop_kb_dialog_indexing_search_and_ollama_grounding(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(desktop_app.JugnuApp, "warm_up", lambda self: None)
    monkeypatch.setattr("desktop_app.TTSManager", lambda *a, **k: types.SimpleNamespace(
        available=False, speaking=False, voices=[],
        stop=lambda: None, speak=lambda _t: None,
        apply_settings=lambda *_a: None, shutdown=lambda: None,
    ))
    docs = _make_sample_docs(tmp_path)

    root = tk.Tk()
    root.withdraw()
    try:
        app = desktop_app.JugnuApp(root)
        app.rag_engine = RAGEngine(index_path=str(tmp_path / "ui_kb.json"))
        assert hasattr(app, "kb_btn")

        win = app.open_kb_dialog()
        win.collection_entry.delete(0, "end")
        win.collection_entry.insert(0, "docs")
        win.path_entry.insert(0, str(docs))

        with patch("rag_engine.embed_texts", return_value={"ok": False, "fallback": True, "embeddings": []}):
            res = win.do_index(background=False)
            assert res is not None and res["indexed_files"] == 5

            win.search_entry.insert(0, "AES-GCM encrypt")
            sres = win.do_search()
            assert sres["results"]
            assert "[KB #1]" in win.output_text.get("1.0", "end-1c")

            chat_id = "kb-chat-1"
            app.chats.append({
                "id": chat_id,
                "title": "KB Chat",
                "messages": [{"role": "user", "content": "How does Security Vault encrypt history?"}],
            })
            captured = []

            def fake_chat(msgs, **_kwargs):
                captured.append(msgs)
                return types.SimpleNamespace(ok=True, answer="AES-GCM [KB #1].", error=None, detail="")

            with patch("desktop_app.ollama_chat", side_effect=fake_chat), \
                 patch.object(app.root, "after", side_effect=lambda _ms, fn=None: None):
                app.ask_ollama(chat_id)

        assert captured
        assert "Knowledge Base Context:" in captured[0][0]["content"]
        assert "[KB #1]" in captured[0][0]["content"]

        removed = win.do_clear()
        assert removed > 0
        win.destroy()
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        root.destroy()
