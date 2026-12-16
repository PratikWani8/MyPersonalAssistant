"""Approval-Gated Local Tool-Calling Agent Loop & Workspace Sandbox for JUGNU.

Defines 5 workspace-confined tools (read_workspace_file, list_directory,
search_text, run_python_snippet, system_datetime) with path-traversal blocking,
execution timeouts, output truncation, explicit approval gates, and Ollama
native + JSON fallback tool-calling orchestration via core.chat_raw().
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from core import ERROR_OTHER, chat_raw, local_datetime_text


MAX_TOOL_OUTPUT = 3000
DEFAULT_MAX_ITERATIONS = 4
IGNORE_SEARCH_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"}
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

READ_ONLY_TOOLS = {"read_workspace_file", "list_directory", "search_text", "system_datetime"}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": "Read up to max_lines from a file inside the configured workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_lines": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and folders inside a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search for matching text lines across files inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python_snippet",
            "description": "Run a short isolated Python snippet inside the workspace with timeout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "system_datetime",
            "description": "Get the current local date, time, and timezone.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

TOOL_SYSTEM_INSTRUCTIONS = (
    "You may invoke local workspace tools when needed. Available tools: "
    "read_workspace_file(path, max_lines), list_directory(path), search_text(query, path), "
    "run_python_snippet(code, timeout_s), system_datetime(). "
    "If native tool calls are unsupported, reply with a single JSON object: "
    '{"tool": "<name>", "arguments": {...}}.'
)


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def resolve_safe_path(workspace_root: str, rel_path: str = ".") -> str:
    """Resolve rel_path strictly within workspace_root; block traversal & escapes."""
    root_real = os.path.realpath(os.path.abspath(workspace_root or "."))
    raw = (rel_path or ".").strip()
    if os.path.isabs(raw):
        candidate = os.path.realpath(raw)
    else:
        candidate = os.path.realpath(os.path.join(root_real, raw))
    try:
        common = os.path.commonpath([root_real, candidate])
    except ValueError as exc:
        raise PermissionError(f"Path '{rel_path}' escapes workspace root.") from exc
    if common != root_real:
        raise PermissionError(f"Path '{rel_path}' is outside workspace root.")
    return candidate


def execute_tool(
    name: str,
    arguments: Optional[Dict[str, Any]],
    workspace_root: str = ".",
    max_output: int = MAX_TOOL_OUTPUT,
) -> str:
    """Execute one sandboxed tool call safely inside workspace_root."""
    args = arguments if isinstance(arguments, dict) else {}

    if name == "system_datetime":
        return local_datetime_text()

    if name == "list_directory":
        target = resolve_safe_path(workspace_root, str(args.get("path", ".")))
        if not os.path.isdir(target):
            raise NotADirectoryError(f"Not a directory: {args.get('path', '.')}")
        entries = sorted(os.listdir(target))
        labeled = [
            f"{e}/" if os.path.isdir(os.path.join(target, e)) else e
            for e in entries[:150]
        ]
        return _truncate("\n".join(labeled) or "(empty directory)", max_output)

    if name == "read_workspace_file":
        rel = str(args.get("path", ""))
        if not rel.strip():
            raise ValueError("'path' is required.")
        target = resolve_safe_path(workspace_root, rel)
        if not os.path.isfile(target):
            raise FileNotFoundError(f"File not found: {rel}")
        max_lines = max(1, min(int(args.get("max_lines", 200)), 500))
        lines: List[str] = []
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f, start=1):
                if idx > max_lines:
                    lines.append(f"... [line limit {max_lines} reached]")
                    break
                lines.append(f"{idx}: {line.rstrip()}")
        return _truncate("\n".join(lines), max_output)

    if name == "search_text":
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("'query' is required.")
        root_target = resolve_safe_path(workspace_root, str(args.get("path", ".")))
        q_low = query.lower()
        hits: List[str] = []
        root_real = os.path.realpath(os.path.abspath(workspace_root or "."))
        walk_targets = [root_target] if os.path.isfile(root_target) else []
        if os.path.isdir(root_target):
            for r, dirs, files in os.walk(root_target):
                dirs[:] = sorted(d for d in dirs if d not in IGNORE_SEARCH_DIRS)
                for fn in sorted(files):
                    walk_targets.append(os.path.join(r, fn))
        for fp in walk_targets:
            if len(hits) >= 40:
                break
            try:
                if os.path.getsize(fp) > 512 * 1024:
                    continue
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    for lineno, line in enumerate(f, start=1):
                        if q_low in line.lower():
                            rel_disp = os.path.relpath(fp, root_real)
                            hits.append(f"{rel_disp}:{lineno}: {line.strip()[:120]}")
                            if len(hits) >= 40:
                                break
            except OSError:
                continue
        return _truncate("\n".join(hits) or "No matches found.", max_output)

    if name == "run_python_snippet":
        code = str(args.get("code", ""))
        if not code.strip():
            raise ValueError("'code' is required.")
        timeout_s = max(1, min(int(args.get("timeout_s", 4)), 10))
        root_real = os.path.realpath(os.path.abspath(workspace_root or "."))
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                cwd=root_real,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            combined = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
            return _truncate(f"[exit={proc.returncode}]\n{combined or '(no output)'}", max_output)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Python snippet timed out after {timeout_s}s.") from exc

    raise ValueError(f"Unknown tool '{name}'.")


def extract_tool_call_from_text(content: str) -> Optional[Dict[str, Any]]:
    """Fallback parser for structured JSON tool-action objects when native tools aren't emitted."""
    raw = (content or "").strip()
    if not raw:
        return None
    candidates = [m.group(1) for m in _JSON_FENCE_RE.finditer(raw)]
    if raw.startswith("{") and raw.endswith("}"):
        candidates.insert(0, raw)
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str) and obj["tool"].strip():
            args = obj.get("arguments") or obj.get("args") or {}
            if isinstance(args, dict):
                return {"name": obj["tool"].strip(), "arguments": args}
    return None


@dataclass
class ToolRunResult:
    answer: str = ""
    trace: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None


class ToolAgentLoop:
    """Multi-step approval-gated tool loop calling Ollama via core.chat_raw()."""

    def __init__(
        self,
        workspace_root: str = ".",
        approval_cb: Optional[Callable[[str, Dict[str, Any], bool], str]] = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
    ):
        self.workspace_root = os.path.abspath(workspace_root or ".")
        self.approval_cb = approval_cb
        self.max_iterations = max(1, int(max_iterations))
        self.allow_read_only_session = False

    def _authorize(self, tool_name: str, args: Dict[str, Any]) -> bool:
        is_ro = tool_name in READ_ONLY_TOOLS
        if is_ro and self.allow_read_only_session:
            return True
        if self.approval_cb is None:
            return False
        decision = (self.approval_cb(tool_name, args, is_ro) or "deny").strip().lower()
        if decision == "allow_read_only" and is_ro:
            self.allow_read_only_session = True
            return True
        return decision in ("allow", "allow_once", "yes", "approve")

    def run(self, messages: List[Dict[str, Any]], **chat_kwargs) -> ToolRunResult:
        convo = [dict(m) for m in messages]
        if convo and convo[0].get("role") == "system":
            convo[0] = {
                "role": "system",
                "content": f"{convo[0]['content']}\n\n{TOOL_SYSTEM_INSTRUCTIONS}",
            }
        trace: List[Dict[str, Any]] = []

        for _step in range(self.max_iterations):
            res = chat_raw(convo, tools=TOOL_SCHEMAS, **chat_kwargs)
            if not res.get("ok"):
                return ToolRunResult(
                    answer="",
                    trace=trace,
                    error=res.get("error") or ERROR_OTHER,
                    detail=res.get("detail", ""),
                )

            native_calls = res.get("tool_calls") or []
            parsed_calls: List[Dict[str, Any]] = []
            for tc in native_calls:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    parsed_calls.append({"name": fn["name"], "arguments": args if isinstance(args, dict) else {}})

            if not parsed_calls:
                fallback = extract_tool_call_from_text(res.get("content", ""))
                if fallback:
                    parsed_calls.append(fallback)

            if not parsed_calls:
                return ToolRunResult(answer=res.get("content", ""), trace=trace)

            convo.append({"role": "assistant", "content": res.get("content", "")})
            for call in parsed_calls:
                tname = call["name"]
                targs = call["arguments"]
                approved = self._authorize(tname, targs)
                if not approved:
                    out = "Tool call denied by user."
                    trace.append({"tool": tname, "arguments": targs, "approved": False, "output": out})
                    convo.append({"role": "tool", "name": tname, "content": out})
                    continue
                try:
                    out = execute_tool(tname, targs, workspace_root=self.workspace_root)
                except Exception as exc:
                    out = f"Tool error ({type(exc).__name__}): {exc}"
                trace.append({"tool": tname, "arguments": targs, "approved": True, "output": out})
                convo.append({"role": "tool", "name": tname, "content": out})

        final_res = chat_raw(convo, **chat_kwargs)
        if not final_res.get("ok"):
            return ToolRunResult(
                answer="",
                trace=trace,
                error=final_res.get("error") or ERROR_OTHER,
                detail=final_res.get("detail", ""),
            )
        return ToolRunResult(answer=final_res.get("content", ""), trace=trace)
