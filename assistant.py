"""Command-line version of JUGNU.

Only the terminal screen lives here: the greeting, the commands, and the wording
of the messages. Everything shared with the desktop app (the model, the clock, the
calculator and the request to Ollama) comes from core.py.
"""
from core import (
    ERROR_CONNECTION,
    ERROR_INVALID,
    ERROR_TIMEOUT,
    build_messages,
    calculate,
    chat,
    is_time_question,
    local_now,
)
from prompt_library import PromptLibraryManager
from pii_guard import GUARD_MODES, PIIGuard
from snippet_shelf import SnippetShelfManager
from web_reader import read_document
from workspace_profiles import WorkspaceManager
from macros import MacroManager
from rag_engine import RAGEngine
from chat_tree import ChatTree
from vision_ingest import load_image_file, resolve_vision_model
from tool_sandbox import ToolAgentLoop
from memory_store import MemoryStore
from knowledge_graph import KnowledgeGraph, VALID_RELATIONS
from clipboard_history import ClipboardHistoryManager

# calculate() and is_time_question() now live in core.py; they stay importable from here.
__all__ = ["calculate", "is_time_question", "ask_ai", "run_assistant", "list_prompts", "use_prompt_template"]

# ---------------- CONFIGURATION ----------------

SYSTEM_PROMPT = """
You are a helpful personal AI assistant.

Rules:
1. Always answer in clear and simple English only.
2. Never answer in Hindi or Hinglish.
3. Explain concepts in an easy-to-understand way.
4. Be polite, friendly, and helpful.
5. If you do not know something, say so honestly.
"""

# ---------------- GREETING ----------------

def greet():
    hour = local_now().hour

    if hour < 12:
        greeting = "Good morning!"
    elif hour < 17:
        greeting = "Good afternoon!"
    else:
        greeting = "Good evening!"

    print("\n" + "=" * 45)
    print("       MY PERSONAL AI ASSISTANT")
    print("=" * 45)
    print(greeting)
    print("I am ready to help you.")
    print("Type 'help' to see commands.")
    print("Type 'bye' to exit.")
    print("=" * 45)


# ---------------- TIME ----------------

def get_time():
    current_time = local_now().strftime("%I:%M:%S %p")
    return f"The current time is {current_time}."


# ---------------- DATE ----------------

def get_date():
    current_date = local_now().strftime("%d %B %Y")
    return f"Today's date is {current_date}."


# ---------------- AI CHAT ----------------

def ask_ai(user_message, doc_context=None, workspace=None, model_override=None, kb_context=None, history_messages=None, memory_context=None):
    sys_prompt = SYSTEM_PROMPT
    if workspace is not None:
        ws_notes = workspace.format_context_notes()
        if ws_notes:
            sys_prompt = f"{sys_prompt}\n\n{ws_notes}"
    if memory_context:
        sys_prompt = f"{sys_prompt}\n\n{memory_context}"
    if kb_context:
        sys_prompt = f"{sys_prompt}\n\n{kb_context}"
    if doc_context:
        sys_prompt = f"{sys_prompt}\n\n{doc_context}"

    convo = history_messages if history_messages else [{"role": "user", "content": user_message}]
    messages = build_messages(sys_prompt, convo)
    model_name = (model_override or "").strip() or (workspace.default_model if workspace is not None else "")
    if workspace is not None or model_name:
        kwargs = {}
        if workspace is not None:
            kwargs["options"] = {"temperature": workspace.temperature, "num_ctx": workspace.num_ctx}
        if model_name:
            kwargs["model"] = model_name
        result = chat(messages, **kwargs)
    else:
        result = chat(messages)

    if result.ok:
        return result.answer

    if result.error == ERROR_CONNECTION:
        return (
            "I cannot connect to Ollama. "
            "Please make sure Ollama is running."
        )

    if result.error == ERROR_TIMEOUT:
        return (
            "The AI is taking too long to respond. "
            "Please try again."
        )

    if result.error == ERROR_INVALID:
        return "An error occurred: Ollama returned an invalid response."

    return f"An error occurred: {result.detail}"


# ---------------- HELP ----------------

def show_help():
    print("\nAvailable commands:")
    print("1. time       - Show current time")
    print("2. date       - Show today's date")
    print("3. calculate  - Calculate a mathematical expression")
    print("4. /prompts   - List reusable prompt templates")
    print("5. /use <name>- Fill variables & run a prompt template")
    print("6. /privacy <off|warn|redact> - Configure Privacy & PII Guard")
    print("7. /snippets  - List saved/pinned code & answer snippets")
    print("8. /snippet save [text] - Bookmark snippet or last answer")
    print("9. /read <path|url>     - Load HTML docs/URL for citation Q&A (/read clear to reset)")
    print("10. /workspace [name]   - List or switch workspace profile context")
    print("11. /macros             - List reusable quick-action macros")
    print("12. /macro <name> [txt] - Run a quick-action macro")
    print("13. /kb add|search|clear- Local semantic RAG Knowledge Base")
    print("14. /fork [id]          - Fork conversation from message or active turn")
    print("15. /branches           - Inspect conversation tree branches")
    print("16. /checkout <id>      - Switch active branch node")
    print("17. /image <path|clear> - Attach image for offline vision Q&A")
    print("18. /tools <on|off>     - Toggle approval-gated workspace tool loop")
    print("19. /remember <fact>    - Save a fact to long-term user memory")
    print("20. /memories [query]   - List or toggle (/memories on|off) long-term memories")
    print("21. /forget <id>        - Remove a memory entry")
    print("22. /graph [...]        - Manage local concept graph (/graph add|link|neighbors|path|search)")
    print("23. /clip [...]         - Manage local clipboard history (/clip add|search|pin|clear|<id>)")
    print("24. help                - Show available commands")
    print("25. bye                 - Exit the assistant")
    print("\nYou can also ask any general question.")


def apply_cli_privacy_guard(guard: PIIGuard, text: str):
    """Apply configured PII Guard mode to a prompt before sending to Ollama."""
    if guard.mode == "off":
        return text
    matches = guard.scan(text)
    if not matches:
        return text
    summary = guard.format_summary(matches)
    if guard.mode == "redact":
        res = guard.redact(text)
        print(f"\n[Privacy Guard] Redacted sensitive data: {summary}")
        return res.redacted_text
    # Warn mode
    choice = input(
        f"\n[Privacy Guard] Detected sensitive data ({summary}). "
        "(R)edact & send / (S)end as-is / (C)ancel [R]: "
    ).strip().lower()
    if choice in ("c", "cancel"):
        print("\nAssistant: Cancelled prompt.")
        return None
    if choice in ("s", "send", "as-is"):
        return text
    res = guard.redact(text)
    print(f"[Privacy Guard] Redacted: {summary}")
    return res.redacted_text


def list_prompts(manager: PromptLibraryManager, query: str = ""):
    """Print available prompt templates in CLI."""
    templates = manager.list_templates(query=query or None)
    if not templates:
        print("\nAssistant: No matching prompt templates found.")
        return
    print("\nPrompt Templates:")
    for tpl in templates:
        vars_str = ", ".join(
            f"{v['name']}:{v['default']}" if v["default"] is not None else v["name"]
            for v in tpl.variables
        ) or "none"
        print(f"  - {tpl.name} [{tpl.category}] (vars: {vars_str})")
        if tpl.description:
            print(f"      {tpl.description}")


def use_prompt_template(manager: PromptLibraryManager, identifier: str,
                        guard: PIIGuard = None):
    """Interactively fill template variables and submit rendered prompt to Ollama."""
    if not identifier.strip():
        print("\nAssistant: Usage: /use <template_name>")
        return
    tpl = manager.get_template(identifier)
    if tpl is None:
        print(f"\nAssistant: Template '{identifier}' not found. Type '/prompts' to see available templates.")
        return

    print(f"\nUsing template: {tpl.name} [{tpl.category}]")
    values = {}
    for var in tpl.variables:
        name = str(var["name"])
        default = var["default"]
        if default is not None:
            raw = input(f"  {name} [default: {default}]: ").strip()
            values[name] = raw if raw else default
        else:
            while True:
                raw = input(f"  {name} (required): ").strip()
                if raw.lower() == "/cancel":
                    print("\nAssistant: Cancelled template.")
                    return
                if raw:
                    values[name] = raw
                    break
                print("  Value is required (or type '/cancel').")

    rendered = tpl.render(values)
    print("\n--- Rendered Prompt ---")
    print(rendered)
    print("-----------------------")
    if guard is not None:
        rendered = apply_cli_privacy_guard(guard, rendered)
        if rendered is None:
            return
    print("\nAssistant: Thinking...")
    answer = ask_ai(rendered)
    print("\nAssistant:", answer)


# ---------------- MAIN ASSISTANT ----------------

def run_assistant(prompt_manager: PromptLibraryManager = None, pii_guard: PIIGuard = None,
                  snippet_manager: SnippetShelfManager = None,
                  workspace_manager: WorkspaceManager = None,
                  macro_manager: MacroManager = None,
                  rag_engine: RAGEngine = None,
                  chat_tree: ChatTree = None,
                  workspace_root: str = None,
                  memory_store: MemoryStore = None,
                  knowledge_graph: KnowledgeGraph = None,
                  clipboard_manager: ClipboardHistoryManager = None):
    greet()
    manager = prompt_manager or PromptLibraryManager()
    guard = pii_guard or PIIGuard()
    shelf = snippet_manager or SnippetShelfManager()
    ws_manager = workspace_manager or WorkspaceManager()
    macros_mgr = macro_manager or MacroManager()
    kb = rag_engine or RAGEngine()
    tree = chat_tree or ChatTree()
    mem_store = memory_store or MemoryStore()
    kg = knowledge_graph or KnowledgeGraph()
    clip_mgr = clipboard_manager or ClipboardHistoryManager()
    kb_enabled = True
    tools_enabled = False
    last_answer = ""
    attached_doc = None
    pending_image = None

    def cli_tool_approval(tool_name, args, is_read_only):
        kind = "read-only" if is_read_only else "EXECUTION"
        raw = input(
            f"\n[Tool Approval - {kind}] Run '{tool_name}' with {args}? "
            "(A)pprove once / (R)ead-only session / (D)eny [D]: "
        ).strip().lower()
        if raw in ("r", "ro", "read", "readonly"):
            return "allow_read_only"
        if raw in ("a", "y", "yes", "approve"):
            return "allow_once"
        return "deny"

    tool_loop = ToolAgentLoop(workspace_root=workspace_root or ".", approval_cb=cli_tool_approval)

    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        command = user_input.lower()

        # Exit
        if command in ["bye", "exit", "quit", "goodbye"]:
            print("\nAssistant: Goodbye! Have a great day.")
            break

        # Help
        elif command == "help":
            show_help()

        # Privacy Guard
        elif command == "/privacy" or command.startswith("/privacy "):
            arg = user_input[8:].strip().lower()
            if not arg:
                print(f"\n[Privacy Guard] Current mode: {guard.mode} (options: {', '.join(GUARD_MODES)})")
            elif arg in GUARD_MODES:
                guard.set_mode(arg)
                print(f"\n[Privacy Guard] Mode set to: {guard.mode}")
            else:
                print(f"\n[Privacy Guard] Unknown mode '{arg}'. Use: {', '.join(GUARD_MODES)}")

        # Prompt Library
        elif command == "/prompts" or command.startswith("/prompts "):
            list_prompts(manager, user_input[8:].strip())

        elif command == "/use" or command.startswith("/use "):
            use_prompt_template(manager, user_input[4:].strip(), guard=guard)

        # Snippet Shelf
        elif command == "/snippets" or command.startswith("/snippets "):
            q = user_input[9:].strip()
            items = shelf.list_snippets(query=q)
            if not items:
                print("\n[Snippet Shelf] No snippets saved yet.")
            else:
                print("\nSaved Snippets:")
                for s in items:
                    pin = "[PIN] " if s.pinned else ""
                    tags = (" #" + " #".join(s.tags)) if s.tags else ""
                    print(f"  - {pin}{s.title} [{s.language}]{tags}")

        elif command == "/snippet save" or command.startswith("/snippet save "):
            raw_content = user_input[13:].strip() or last_answer
            if not raw_content:
                print("\n[Snippet Shelf] Nothing to save yet. Provide text or ask a question first.")
            else:
                snip = shelf.pin_from_message(raw_content)
                print(f"\n[Snippet Shelf] Saved snippet: {snip.title} [{snip.language}]")

        # Long-Term User Memory
        elif command == "/remember" or command.startswith("/remember "):
            fact = user_input[9:].strip()
            if not fact:
                print("\n[Memory] Usage: /remember <fact>")
            else:
                try:
                    entry = mem_store.remember(fact)
                    print(f"\n[Memory] Remembered [{entry.id}]: {entry.fact}")
                except ValueError as exc:
                    print(f"\n[Memory] Blocked: {exc}")

        elif command == "/memories" or command.startswith("/memories "):
            arg = user_input[9:].strip()
            if arg.lower() in ("on", "off"):
                mem_store.set_enabled(arg.lower() == "on")
                print(f"\n[Memory] Auto-recall set to: {'on' if mem_store.enabled else 'off'}")
            else:
                items = mem_store.list_memories(query=arg or None)
                if not items:
                    print("\n[Memory] No memories stored yet.")
                else:
                    print(f"\nLong-Term Memories (enabled={'on' if mem_store.enabled else 'off'}):")
                    for m in items:
                        pin = "[PIN] " if m.pinned else ""
                        print(f"  - [{m.id}] {pin}[{m.category}] {m.fact}")

        elif command == "/forget" or command.startswith("/forget "):
            target = user_input[7:].strip()
            if not target:
                print("\n[Memory] Usage: /forget <id>")
            elif mem_store.forget(target):
                print(f"\n[Memory] Forgot '{target}'.")
            else:
                print(f"\n[Memory] Memory '{target}' not found.")

        # Concept Knowledge Graph
        elif command == "/graph" or command.startswith("/graph "):
            arg = user_input[6:].strip()
            if not arg:
                st = kg.stats()
                print(f"\n[Graph] nodes={st['nodes']}, edges={st['edges']}")
                for node in kg.search_nodes():
                    note = f" — {node.notes}" if node.notes else ""
                    print(f"  - {node.label} [{node.kind}]{note}")
            elif arg.lower().startswith("add "):
                body = arg[4:].strip()
                label, _, notes = body.partition("|")
                try:
                    n = kg.add_node(label.strip(), notes=notes.strip())
                    print(f"\n[Graph] Added node '{n.label}' ({n.id})")
                except ValueError as exc:
                    print(f"\n[Graph] Error: {exc}")
            elif arg.lower().startswith("link "):
                parts = arg[5:].strip().split()
                if len(parts) == 3:
                    try:
                        edge = kg.add_edge(parts[0], parts[2], relation=parts[1])
                        print(f"\n[Graph] Linked {edge.source} -[{edge.relation}]-> {edge.target}")
                    except Exception as exc:
                        print(f"\n[Graph] Error: {exc}")
                else:
                    print(f"\n[Graph] Usage: /graph link <source> <{'|'.join(VALID_RELATIONS)}> <target>")
            elif arg.lower().startswith("extract "):
                edges = kg.extract_from_text(arg[8:].strip())
                print(f"\n[Graph] Extracted {len(edges)} relationship(s).")
            elif arg.lower().startswith("neighbors "):
                node_q = arg[10:].strip()
                nbrs = kg.get_neighbors(node_q)
                if not nbrs:
                    print(f"\n[Graph] No neighbors found for '{node_q}'.")
                else:
                    print(f"\nNeighbors of '{node_q}':")
                    for item in nbrs:
                        arrow = "->" if item["direction"] == "out" else "<-"
                        print(f"  {arrow} [{item['relation']}] {item['node'].label}")
            elif arg.lower().startswith("path "):
                raw_p = arg[5:].strip()
                if "->" in raw_p:
                    src, dst = [x.strip() for x in raw_p.split("->", 1)]
                else:
                    parts = raw_p.split()
                    src, dst = (parts[0], parts[1]) if len(parts) == 2 else ("", "")
                hops = kg.find_path(src, dst) if (src and dst) else []
                if not hops:
                    print("\n[Graph] No path found.")
                else:
                    print("\n[Graph] Path: " + " ; ".join(f"{h['source']} -[{h['relation']}]-> {h['target']}" for h in hops))
            elif arg.lower().startswith("search "):
                matches = kg.search_nodes(arg[7:].strip())
                if not matches:
                    print("\n[Graph] No matching nodes.")
                else:
                    for n in matches:
                        print(f"  - {n.label} [{n.kind}] ({n.id})")
            elif arg.lower().startswith("del "):
                target = arg[4:].strip()
                if kg.delete_node(target):
                    print(f"\n[Graph] Deleted node '{target}'.")
                else:
                    print(f"\n[Graph] Node '{target}' not found.")
            else:
                print("\n[Graph] Usage: /graph [add <label>|link <src> <rel> <dst>|extract <text>|neighbors <node>|path <src> -> <dst>|search <q>|del <node>]")

        # Smart Clipboard History
        elif command == "/clip" or command.startswith("/clip "):
            arg = user_input[5:].strip()
            if not arg:
                items = clip_mgr.list_items()
                if not items:
                    print("\n[Clipboard] History is empty.")
                else:
                    print("\nClipboard History:")
                    for it in items:
                        pin = "[PIN] " if it.pinned else ""
                        prev = it.text.replace("\n", " ")[:70]
                        print(f"  - [{it.id}] {pin}{prev}")
            elif arg.lower().startswith("add "):
                added = clip_mgr.add(arg[4:].strip(), source="cli")
                if added:
                    print(f"\n[Clipboard] Saved [{added.id}]")
            elif arg.lower().startswith("search "):
                matches = clip_mgr.list_items(query=arg[7:].strip())
                if not matches:
                    print("\n[Clipboard] No matching items.")
                else:
                    for it in matches:
                        pin = "[PIN] " if it.pinned else ""
                        print(f"  - [{it.id}] {pin}{it.text.replace(chr(10), ' ')[:70]}")
            elif arg.lower().startswith("pin "):
                try:
                    toggled = clip_mgr.toggle_pin(arg[4:].strip())
                    print(f"\n[Clipboard] {'Pinned' if toggled.pinned else 'Unpinned'} [{toggled.id}]")
                except KeyError as exc:
                    print(f"\n[Clipboard] Error: {exc}")
            elif arg.lower() == "clear":
                removed = clip_mgr.clear(keep_pinned=True)
                print(f"\n[Clipboard] Cleared {removed} unpinned item(s).")
            else:
                found = clip_mgr.get_item(arg)
                if found:
                    print(f"\n[Clipboard] {found.text}")
                else:
                    print("\n[Clipboard] Usage: /clip [add <text>|search <q>|pin <id>|clear|<id>]")

        # Tool Sandbox Toggle
        elif command == "/tools" or command.startswith("/tools "):
            arg = user_input[6:].strip().lower()
            if not arg:
                print(f"\n[Tools] Workspace tool loop is {'on' if tools_enabled else 'off'}.")
            elif arg in ("on", "off"):
                tools_enabled = arg == "on"
                tool_loop.allow_read_only_session = False
                print(f"\n[Tools] Workspace tool loop set to: {'on' if tools_enabled else 'off'}.")
            else:
                print("\n[Tools] Usage: /tools <on|off>")

        # Vision / Multimodal Image Attachment
        elif command == "/image" or command.startswith("/image "):
            arg = user_input[6:].strip()
            if not arg:
                print("\n[Vision] Usage: /image <path_to_png_jpg_webp> (or '/image clear')")
            elif arg.lower() == "clear":
                pending_image = None
                print("\n[Vision] Cleared attached image.")
            else:
                try:
                    pending_image = load_image_file(arg)
                    kb_size = max(1, pending_image.byte_size // 1024)
                    print(f"\n[Vision] Attached '{pending_image.filename}' ({pending_image.mime_type}, {kb_size} KB)")
                    route = resolve_vision_model(ws_manager.get_active_profile().default_model)
                    if route.get("warning"):
                        print(f"[Vision] Notice: {route['warning']}")
                except Exception as exc:
                    print(f"\n[Vision] Error: {exc}")

        # Conversation Branching
        elif command == "/branches":
            items = tree.list_branches()
            if not items:
                print("\n[Branches] Conversation tree is empty.")
            else:
                print("\nConversation Branches:")
                for item in items:
                    indent = "  " * item["depth"]
                    mark = "*" if item["active"] else " "
                    sib = f" ({item['sibling']})" if item["has_siblings"] else ""
                    print(f"  {mark} {indent}[{item['id']}] {item['role']}{sib}: {item['preview']}")

        elif command == "/fork" or command.startswith("/fork "):
            target = user_input[5:].strip() or tree.active_leaf_id()
            if not target:
                print("\n[Branches] Nothing to fork yet.")
            else:
                try:
                    node = tree.fork_at(target)
                    print(f"\n[Branches] Forked after [{node.id}] ({node.role}). Next prompt creates a new branch.")
                except KeyError:
                    print(f"\n[Branches] Node '{target}' not found.")

        elif command == "/checkout" or command.startswith("/checkout "):
            target = user_input[9:].strip()
            if not target:
                print("\n[Branches] Usage: /checkout <node_id>")
            else:
                try:
                    path = tree.checkout(target)
                    print(f"\n[Branches] Checked out [{target}] (active path depth={len(path)}).")
                except KeyError:
                    print(f"\n[Branches] Node '{target}' not found.")

        # Knowledge Base (RAG)
        elif command == "/kb" or command.startswith("/kb "):
            arg = user_input[3:].strip()
            if not arg:
                st = kb.stats()
                print(
                    f"\n[Knowledge Base] enabled={'on' if kb_enabled else 'off'}, "
                    f"files={st['files']}, chunks={st['chunks']}, "
                    f"collections={', '.join(st['collections']) or 'none'}"
                )
            elif arg.lower() in ("on", "off"):
                kb_enabled = arg.lower() == "on"
                print(f"\n[Knowledge Base] Active KB set to: {'on' if kb_enabled else 'off'}")
            elif arg.lower() == "clear" or arg.lower().startswith("clear "):
                col = arg[5:].strip() or None
                removed = kb.clear(collection=col)
                print(f"\n[Knowledge Base] Cleared {removed} chunks.")
            elif arg.lower().startswith("add "):
                target_path = arg[4:].strip()
                try:
                    res = kb.index_path_source(target_path)
                    print(
                        f"\n[Knowledge Base] Indexed {res['indexed_files']} files "
                        f"(+{res['added_chunks']} chunks, skipped {res['skipped_unchanged']}, mode={res['mode']})"
                    )
                except Exception as exc:
                    print(f"\n[Knowledge Base] Error: {exc}")
            elif arg.lower().startswith("search "):
                query_text = arg[7:].strip()
                res = kb.search(query_text)
                if not res["results"]:
                    print("\n[Knowledge Base] No matching chunks found.")
                else:
                    print(f"\n[Knowledge Base] Top results ({res['mode']}):")
                    for item in res["results"]:
                        preview = item.chunk.text.replace("\n", " ")[:90]
                        print(f"  {item.citation_id} ({item.source_label}) [{item.score}]: {preview}...")
            else:
                print("\n[Knowledge Base] Usage: /kb | /kb add <path> | /kb search <query> | /kb clear | /kb <on|off>")

        # Quick-Action Macros
        elif command == "/macros":
            print("\nQuick-Action Macros:")
            for m in macros_mgr.list_macros():
                sc = f" [{m.shortcut}]" if m.shortcut else ""
                print(f"  - {m.name}{sc} (persona={m.persona_id}, model={m.model or 'default'})")

        elif command == "/macro" or command.startswith("/macro "):
            arg = user_input[6:].strip()
            if not arg:
                print("\n[Macros] Usage: /macro <name_or_shortcut> [input text]")
                continue
            matched = macros_mgr.get_macro(arg)
            extra = ""
            if matched is None:
                # Try matching longest macro name/id/shortcut prefix followed by text
                for cand in sorted(macros_mgr.list_macros(), key=lambda x: len(x.name), reverse=True):
                    for key in (cand.name, cand.id, cand.shortcut):
                        if key and arg.lower().startswith(key.lower() + " "):
                            matched = cand
                            extra = arg[len(key):].strip()
                            break
                    if matched is not None:
                        break
            if matched is None:
                print(f"\n[Macros] Macro '{arg}' not found. Type '/macros' to list available macros.")
            else:
                rendered = matched.render(clipboard=extra, selection=extra)
                protected = apply_cli_privacy_guard(guard, rendered)
                if protected is None:
                    continue
                print(f"\n[Macros] Running '{matched.name}'...")
                answer = ask_ai(
                    protected,
                    doc_context=attached_doc.format_context(query=protected) if attached_doc else None,
                    workspace=ws_manager.get_active_profile(),
                    model_override=matched.model or None,
                )
                last_answer = answer
                print("\nAssistant:", answer)

        # Workspace Profiles
        elif command == "/workspace" or command.startswith("/workspace "):
            target = user_input[10:].strip()
            if not target:
                active = ws_manager.get_active_profile()
                print("\nWorkspace Profiles:")
                for prof in ws_manager.list_profiles():
                    mark = "*" if prof.id == active.id else " "
                    mdl = prof.default_model or "default"
                    print(f"  {mark} {prof.name} [model={mdl}, persona={prof.persona_id}, temp={prof.temperature}, ctx={prof.num_ctx}]")
            else:
                try:
                    prof = ws_manager.switch_profile(target)
                    print(f"\n[Workspace] Switched to '{prof.name}' (model={prof.default_model or 'default'}, persona={prof.persona_id}, temp={prof.temperature}, ctx={prof.num_ctx})")
                except ValueError as exc:
                    print(f"\n[Workspace] Error: {exc}")

        # Documentation / HTML Reader
        elif command == "/read" or command.startswith("/read "):
            target = user_input[5:].strip()
            if not target:
                print("\n[Doc Reader] Usage: /read <local_html_path_or_url> (or '/read clear')")
            elif target.lower() == "clear":
                attached_doc = None
                print("\n[Doc Reader] Cleared attached document context.")
            else:
                try:
                    attached_doc = read_document(target)
                    print(f"\n[Doc Reader] Loaded '{attached_doc.title}' ({len(attached_doc.chunks)} citation chunks)")
                    for ch in attached_doc.chunks[:3]:
                        preview = ch.text.replace("\n", " ")[:90]
                        print(f"  {ch.citation_id} ({ch.heading}): {preview}...")
                except Exception as exc:
                    print(f"\n[Doc Reader] Error: {exc}")

        # Time
        elif command in ["time", "what is the time", "what time is it"]:
            print("\nAssistant:", get_time())

        # Date
        elif command in ["date", "what is the date", "today's date"]:
            print("\nAssistant:", get_date())

        # Calculator
        elif command.startswith("calculate "):
            expression = user_input[10:].strip()
            print("\nAssistant:", calculate(expression))

        # General AI question
        else:
            protected = apply_cli_privacy_guard(guard, user_input)
            if protected is None:
                continue
            print("\nAssistant: Thinking...")
            img_list = [pending_image.base64_data] if pending_image else None
            tree.append_message("user", protected, images=img_list)
            mem_store.extract_from_text(protected)
            mem_ctx = mem_store.format_context(protected)
            ctx = attached_doc.format_context(query=protected) if attached_doc else None
            kb_ctx = kb.format_context(protected) if (kb_enabled and kb.chunks) else None
            active_ws = ws_manager.get_active_profile()
            vision_override = None
            if img_list:
                route = resolve_vision_model(active_ws.default_model)
                if route.get("ok"):
                    vision_override = route["model"]
                elif route.get("warning"):
                    print(f"[Vision] Warning: {route['warning']}")
            if tools_enabled:
                from core import build_messages as _build_msgs
                sys_p = SYSTEM_PROMPT
                if mem_ctx:
                    sys_p = f"{sys_p}\n\n{mem_ctx}"
                if kb_ctx:
                    sys_p = f"{sys_p}\n\n{kb_ctx}"
                if ctx:
                    sys_p = f"{sys_p}\n\n{ctx}"
                msgs = _build_msgs(sys_p, tree.active_messages())
                t_res = tool_loop.run(msgs, model=vision_override or active_ws.default_model or None)
                if t_res.trace:
                    print("\n[Tool Trace]")
                    for step in t_res.trace:
                        st_lbl = "APPROVED" if step.get("approved") else "DENIED"
                        print(f"  - {step['tool']} ({st_lbl})")
                answer = t_res.answer if t_res.ok else f"An error occurred: {t_res.detail}"
            else:
                answer = ask_ai(
                    protected,
                    doc_context=ctx,
                    workspace=active_ws,
                    model_override=vision_override,
                    kb_context=kb_ctx,
                    history_messages=tree.active_messages(),
                    memory_context=mem_ctx,
                )
            pending_image = None
            tree.append_message("assistant", answer)
            last_answer = answer
            print("\nAssistant:", answer)


# ---------------- START ----------------

if __name__ == "__main__":
    run_assistant()