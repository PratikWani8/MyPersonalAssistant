"""Offline Multimodal Image & Clipboard Screenshot Ingestion for JUGNU.

Validates, resizes/compresses (using Pillow when available with stdlib
PNG/JPEG/WebP header inspection fallback), and base64-encodes images for
local Ollama vision models via core.py.
"""
from __future__ import annotations

import base64
import io
import os
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from core import MODEL, detect_vision_models, is_vision_model


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap


def _inspect_image_header(raw: bytes) -> Tuple[str, int, int]:
    """Inspect magic bytes and dimensions without third-party dependencies."""
    if not raw or len(raw) < 12:
        raise ValueError("Image data is empty or corrupted.")

    if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) >= 24:
        w, h = struct.unpack(">II", raw[16:24])
        if w <= 0 or h <= 0:
            raise ValueError("Corrupted PNG dimensions.")
        return "image/png", int(w), int(h)

    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg", 0, 0

    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp", 0, 0

    raise ValueError("Unsupported or corrupted image format (expected PNG, JPG, or WEBP).")


def _encode_with_optional_pillow(raw: bytes, max_dim: int = 1024) -> Tuple[bytes, str, int, int]:
    """Resize/compress image via Pillow if installed; otherwise validate header with stdlib."""
    mime, w, h = _inspect_image_header(raw)
    try:
        from PIL import Image  # optional runtime dependency
    except ImportError:
        return raw, mime, w, h

    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw)) as img:
            orig_w, orig_h = img.size
            out_bytes = raw
            if max(orig_w, orig_h) > max_dim:
                copy_img = img.copy()
                copy_img.thumbnail((max_dim, max_dim))
                buf = io.BytesIO()
                fmt = "PNG" if mime == "image/png" else ("WEBP" if mime == "image/webp" else "JPEG")
                if fmt == "JPEG" and copy_img.mode not in ("RGB", "L"):
                    copy_img = copy_img.convert("RGB")
                copy_img.save(buf, format=fmt, optimize=True)
                out_bytes = buf.getvalue()
                orig_w, orig_h = copy_img.size
            return out_bytes, mime, int(orig_w), int(orig_h)
    except Exception as exc:
        raise ValueError(f"Corrupted or unreadable image file: {exc}") from exc


@dataclass
class VisionImage:
    """Validated and base64-encoded image ready for Ollama chat messages."""
    source: str
    filename: str
    mime_type: str
    width: int
    height: int
    base64_data: str
    byte_size: int


def load_image_file(path: str, max_dim: int = 1024) -> VisionImage:
    """Validate, optionally resize/compress, and encode a local image file."""
    raw_path = (path or "").strip().strip('"').strip("'")
    if not raw_path:
        raise ValueError("Please provide an image file path.")
    if not os.path.isfile(raw_path):
        raise FileNotFoundError(f"Image file not found: {raw_path}")

    ext = os.path.splitext(raw_path)[1].lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format '{ext}'. Use PNG, JPG, or WEBP.")

    size = os.path.getsize(raw_path)
    if size > MAX_IMAGE_BYTES:
        raise ValueError(f"Image file exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.")

    with open(raw_path, "rb") as f:
        raw = f.read()

    return load_image_bytes(raw, source=raw_path, filename=os.path.basename(raw_path), max_dim=max_dim)


def load_image_bytes(
    raw: bytes,
    source: str = "clipboard",
    filename: str = "screenshot.png",
    max_dim: int = 1024,
) -> VisionImage:
    """Validate, optionally resize/compress, and encode raw image bytes."""
    if not raw:
        raise ValueError("Image data is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.")

    processed, mime, w, h = _encode_with_optional_pillow(raw, max_dim=max_dim)
    b64 = base64.b64encode(processed).decode("ascii")
    return VisionImage(
        source=source,
        filename=filename,
        mime_type=mime,
        width=w,
        height=h,
        base64_data=b64,
        byte_size=len(processed),
    )


def load_clipboard_image() -> VisionImage:
    """Load an image or image path from the OS clipboard (requires Pillow ImageGrab)."""
    try:
        from PIL import Image, ImageGrab
    except ImportError as exc:
        raise RuntimeError("Clipboard image paste requires Pillow (pip install pillow), or use Browse Image.") from exc

    clip = ImageGrab.grabclipboard()
    if clip is None:
        raise ValueError("No image found in clipboard.")
    if isinstance(clip, list) and clip:
        return load_image_file(str(clip[0]))
    if isinstance(clip, Image.Image):
        buf = io.BytesIO()
        clip.save(buf, format="PNG")
        return load_image_bytes(buf.getvalue(), source="clipboard", filename="clipboard.png")
    raise ValueError("Clipboard content is not a supported image.")


def resolve_vision_model(active_model: str = "") -> Dict[str, Any]:
    """Select an appropriate vision-capable Ollama model or report missing vision support."""
    candidate = (active_model or MODEL).strip()
    if is_vision_model(candidate):
        return {"ok": True, "model": candidate, "auto_switched": False, "warning": ""}

    installed = detect_vision_models()
    if installed:
        chosen = installed[0]
        return {
            "ok": True,
            "model": chosen,
            "auto_switched": True,
            "warning": f"Active model '{candidate}' is text-only; routing image query to '{chosen}'.",
        }
    return {
        "ok": False,
        "model": candidate,
        "auto_switched": False,
        "warning": (
            f"Active model '{candidate}' does not appear to support images and no local vision model "
            "(e.g. llava, moondream) was detected. Run 'ollama pull moondream' or switch models."
        ),
    }
