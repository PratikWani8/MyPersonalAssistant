"""Tests for Offline Multimodal Image & Clipboard Screenshot Q&A (#131)."""
import base64
import struct
import tkinter as tk
import types
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import assistant
import core
import desktop_app
from strings import STRINGS
from vision_ingest import (
    MAX_IMAGE_BYTES,
    load_image_bytes,
    load_image_file,
    resolve_vision_model,
)


def make_synthetic_png(width: int = 2, height: int = 2) -> bytes:
    """Create a valid minimal RGBA PNG byte payload using stdlib only."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    raw_scanlines = b"".join(b"\x00" + (b"\xff\x00\x00\xff" * width) for _ in range(height))
    idat = zlib.compress(raw_scanlines)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def test_core_build_messages_and_vision_detection():
    msgs = core.build_messages(
        "SYS",
        [
            {"role": "user", "content": "Look at this", "images": ["b64abc"]},
            {"role": "assistant", "content": "It is red."},
            {"role": "user", "content": "No image here"},
        ],
    )
    assert msgs[1] == {"role": "user", "content": "Look at this", "images": ["b64abc"]}
    assert "images" not in msgs[2]
    assert "images" not in msgs[3]

    assert core.is_vision_model("llava:latest") is True
    assert core.is_vision_model("moondream:latest") is True
    assert core.is_vision_model("mistral:latest") is False

    tags_resp = MagicMock()
    tags_resp.status_code = 200
    tags_resp.json.return_value = {
        "models": [{"name": "mistral:latest"}, {"name": "moondream:latest"}]
    }
    tags_resp.raise_for_status.return_value = None
    with patch("core.requests.get", return_value=tags_resp):
        assert core.detect_vision_models() == ["moondream:latest"]


def test_vision_ingest_validation_and_error_handling(tmp_path: Path):
    png_path = tmp_path / "diagram.png"
    png_bytes = make_synthetic_png(4, 4)
    png_path.write_bytes(png_bytes)

    loaded = load_image_file(str(png_path))
    assert loaded.filename == "diagram.png"
    assert loaded.mime_type == "image/png"
    assert base64.b64decode(loaded.base64_data)[:8] == b"\x89PNG\r\n\x1a\n"

    # Error cases: missing file, unsupported ext, corrupt bytes, oversize
    with pytest.raises(FileNotFoundError):
        load_image_file(str(tmp_path / "missing.png"))

    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported image format"):
        load_image_file(str(txt_path))

    bad_png = tmp_path / "corrupt.png"
    bad_png.write_bytes(b"not a png at all")
    with pytest.raises(ValueError):
        load_image_file(str(bad_png))

    with pytest.raises(ValueError, match="limit"):
        load_image_bytes(b"x" * (MAX_IMAGE_BYTES + 1))


def test_resolve_vision_model_routing_and_warning():
    with patch("vision_ingest.detect_vision_models", return_value=["llava:13b"]):
        direct = resolve_vision_model("llava:13b")
        assert direct["ok"] is True and direct["auto_switched"] is False

        routed = resolve_vision_model("mistral:latest")
        assert routed["ok"] is True
        assert routed["model"] == "llava:13b"
        assert routed["auto_switched"] is True

    with patch("vision_ingest.detect_vision_models", return_value=[]):
        missing = resolve_vision_model("mistral:latest")
        assert missing["ok"] is False
        assert "moondream" in missing["warning"]


def test_strings_have_symmetric_image_keys():
    required = {
        "img_attach_btn",
        "img_paste_btn",
        "img_clear_btn",
        "img_attached_status",
        "img_cleared_status",
        "img_error_title",
        "img_vision_warning_title",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_cli_image_command_and_payload(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    png_path = tmp_path / "bug.png"
    png_path.write_bytes(make_synthetic_png())

    fake_result = types.SimpleNamespace(ok=True, answer="Looks like a layout shift.", error=None, detail="")
    inputs = iter([f"/image {png_path}", "What is wrong here?", "exit"])
    with patch("builtins.input", lambda _prompt="": next(inputs)), \
         patch("vision_ingest.detect_vision_models", return_value=["moondream:latest"]), \
         patch("assistant.chat", return_value=fake_result) as mock_chat:
        assistant.run_assistant()

    out = capsys.readouterr().out
    assert "Attached 'bug.png'" in out
    assert "Looks like a layout shift." in out
    sent_msgs = mock_chat.call_args[0][0]
    assert sent_msgs[-1]["images"]
    assert mock_chat.call_args[1]["model"] == "moondream:latest"


def test_desktop_image_attachment_preview_and_vision_routing(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(desktop_app.JugnuApp, "warm_up", lambda self: None)
    monkeypatch.setattr("desktop_app.TTSManager", lambda *a, **k: types.SimpleNamespace(
        available=False, speaking=False, voices=[],
        stop=lambda: None, speak=lambda _t: None,
        apply_settings=lambda *_a: None, shutdown=lambda: None,
    ))
    png_path = tmp_path / "shot.png"
    png_path.write_bytes(make_synthetic_png(8, 8))

    root = tk.Tk()
    root.withdraw()
    try:
        app = desktop_app.JugnuApp(root)
        assert hasattr(app, "attach_img_btn")

        with patch("vision_ingest.detect_vision_models", return_value=["llava:latest"]):
            im = app.attach_image_file(str(png_path))
            assert len(app.pending_images) == 1
            assert im.filename == "shot.png"

            chat_id = "vis-chat-1"
            app.chats.append({
                "id": chat_id,
                "title": "Vision Chat",
                "messages": [{"role": "user", "content": "Describe diagram", "images": [im.base64_data]}],
            })
            captured = {}

            def fake_chat(msgs, **kwargs):
                captured["msgs"] = msgs
                captured["kwargs"] = kwargs
                return types.SimpleNamespace(ok=True, answer="It shows 2 boxes.", error=None, detail="")

            with patch("desktop_app.ollama_chat", side_effect=fake_chat), \
                 patch.object(app.root, "after", side_effect=lambda _ms, fn=None: None):
                app.ask_ollama(chat_id)

        assert captured["msgs"][-1]["images"] == [im.base64_data]
        assert captured["kwargs"]["model"] == "llava:latest"

        # Inline bubble thumbnail renders without error
        app.add_bubble("user", "See attached", timestamp="10:00 AM", images=[im.base64_data])
        app.clear_pending_images()
        assert app.pending_images == []
    finally:
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            try:
                root.after_cancel(timer)
            except tk.TclError:
                pass
        app.welcome_photo = None
        app._bubble_photos = []
        root.destroy()
