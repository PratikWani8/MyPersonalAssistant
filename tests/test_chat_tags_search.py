from jugnu_core import (
    add_chat_tag,
    collect_all_tags,
    load_history,
    normalize_tag,
    remove_chat_tag,
    save_history,
)
from search_engine import SearchEngine
import strings


def test_tag_normalization_and_crud():
    chat = {"id": "c1", "title": "Python Async", "messages": [{"role": "user", "content": "asyncio loop"}]}
    assert normalize_tag("  #Python Async  ") == "python-async"
    assert normalize_tag("   ") == ""

    assert add_chat_tag(chat, "#Python") is True
    assert add_chat_tag(chat, "python") is False
    assert add_chat_tag(chat, "Backend API") is True
    assert chat["tags"] == ["python", "backend-api"]

    assert remove_chat_tag(chat, "#PYTHON") is True
    assert remove_chat_tag(chat, "missing") is False
    assert chat["tags"] == ["backend-api"]

    assert remove_chat_tag(chat, "backend-api") is True
    assert "tags" not in chat


def test_history_roundtrip_preserves_tags_and_legacy_chats(tmp_path):
    history_file = tmp_path / "history.json"
    chats = [
        {
            "id": "tagged-1",
            "title": "FastAPI Notes",
            "tags": ["python", "backend"],
            "messages": [{"role": "user", "content": "How does dependency injection work?"}],
        },
        {
            "id": "legacy-1",
            "title": "Legacy Chat",
            "messages": [{"role": "user", "content": "Hello there"}],
        },
    ]
    save_history(chats, path=str(history_file))
    loaded = load_history(path=str(history_file))

    assert len(loaded) == 2
    assert loaded[0]["tags"] == ["python", "backend"]
    assert "tags" not in loaded[1]
    assert collect_all_tags(loaded) == ["backend", "python"]


def test_search_engine_tag_and_persona_filters():
    chats = [
        {
            "id": "chat-python",
            "title": "Sorting Algorithms",
            "tags": ["python", "dsa"],
            "persona_id": "debugger",
            "messages": [
                {"role": "user", "content": "Explain binary search vs quicksort"},
                {"role": "assistant", "content": "Binary search runs in O(log n) on sorted lists."},
            ],
        },
        {
            "id": "chat-sql",
            "title": "SQL Indexing",
            "tags": ["database"],
            "persona_id": "default",
            "messages": [
                {"role": "user", "content": "When should I add a B-tree index?"},
            ],
        },
    ]
    engine = SearchEngine(chats)

    tag_hits = engine.search("#python")
    assert [r.chat_id for r in tag_hits] == ["chat-python"]

    filtered_hits = engine.search("tag:python persona:debugger quicksort")
    assert len(filtered_hits) == 1
    assert filtered_hits[0].chat_id == "chat-python"

    persona_hits = engine.search("persona:database")
    assert persona_hits == []


def test_strings_tag_keys_present_in_all_languages():
    for lang in strings.LANGUAGES:
        for key in ("chat_menu_tags", "tags_dialog_title", "tags_dialog_prompt"):
            assert key in strings.STRINGS[lang]
            assert strings.STRINGS[lang][key].strip()
