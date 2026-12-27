"""Tests for Local Personal Note & Concept Graph Builder (#146)."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import assistant
from knowledge_graph import KnowledgeGraph, VALID_RELATIONS


def test_node_and_edge_crud_validation_and_persistence(tmp_path: Path):
    gfile = tmp_path / "knowledge_graph.json"
    kg = KnowledgeGraph(filepath=str(gfile))

    n_api = kg.add_node("FastAPI", kind="tool", notes="Python web framework", tags=["backend"])
    n_py = kg.add_node("Python", kind="language", notes="Primary language")
    edge = kg.add_edge("FastAPI", "Python", relation="depends_on")

    assert edge.relation == "depends_on"
    assert kg.stats() == {"nodes": 2, "edges": 1}

    # Updating node preserves id and merges info
    updated = kg.update_node("FastAPI", notes="Async Python API framework", tags=["api", "web"])
    assert updated.id == n_api.id
    assert "Async Python" in updated.notes

    # Reload from JSON confirms persistence across restarts
    reloaded = KnowledgeGraph(filepath=str(gfile))
    assert reloaded.stats() == {"nodes": 2, "edges": 1}
    assert reloaded.get_node("FastAPI").tags == ["api", "web"]

    # Validation errors
    with pytest.raises(ValueError, match="empty"):
        reloaded.add_node("   ")
    with pytest.raises(ValueError, match="Invalid relation"):
        reloaded.add_edge("FastAPI", "Python", relation="invented_by")
    with pytest.raises(ValueError, match="Self-referential"):
        reloaded.add_edge("FastAPI", "FastAPI", relation="related_to")

    # Edge removal & node cascade delete
    assert reloaded.remove_edge("FastAPI", "Python", relation="depends_on") == 1
    assert reloaded.stats()["edges"] == 0
    reloaded.add_edge("FastAPI", "Python", relation="related_to")
    assert reloaded.delete_node("FastAPI") is True
    assert reloaded.stats() == {"nodes": 1, "edges": 0}
    assert reloaded.delete_node("Missing") is False

    # Corrupt JSON recovers safely
    gfile.write_text("{corrupt", encoding="utf-8")
    recovered = KnowledgeGraph(filepath=str(gfile))
    assert recovered.stats() == {"nodes": 0, "edges": 0}


def test_cycle_safe_traversal_search_and_extraction(tmp_path: Path):
    kg = KnowledgeGraph(filepath=str(tmp_path / "cycle_graph.json"))
    # Build cyclic graph: A -> B -> C -> A, and C -> D
    kg.add_edge("Alpha", "Beta", relation="depends_on")
    kg.add_edge("Beta", "Gamma", relation="part_of")
    kg.add_edge("Gamma", "Alpha", relation="related_to")
    kg.add_edge("Gamma", "Delta", relation="depends_on")
    kg.add_node("Isolated", notes="Disconnected concept")

    nbrs = kg.get_neighbors("Alpha", direction="out", max_depth=4)
    labels = [item["node"].label for item in nbrs]
    assert labels == ["Beta", "Gamma", "Delta"]

    # Shortest directed path across cycle nodes without looping forever
    path = kg.find_path("Alpha", "Delta")
    assert [p["target"] for p in path] == ["beta", "gamma", "delta"]
    assert kg.find_path("Alpha", "Isolated") == []
    assert kg.find_path("Alpha", "Alpha") == []

    # Incoming / undirected search
    in_nbrs = kg.get_neighbors("Beta", direction="in")
    assert [i["node"].label for i in in_nbrs] == ["Alpha"]
    assert len(kg.search_nodes("Discon")) == 1

    # Text extraction
    extracted = kg.extract_from_text("JUGNU depends on Ollama. RagEngine belongs to JUGNU. Memory connects to PIIGuard.")
    rels = {e.relation for e in extracted}
    assert rels <= set(VALID_RELATIONS)
    assert len(extracted) == 3
    assert kg.find_path("jugnu", "ollama")


def test_cli_graph_commands(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    kg = KnowledgeGraph(filepath=str(tmp_path / "cli_graph.json"))

    inputs = iter([
        "/graph add JUGNU | Offline AI Assistant",
        "/graph link JUGNU depends_on Ollama",
        "/graph extract RAG depends on SQLite",
        "/graph neighbors JUGNU",
        "/graph path JUGNU -> Ollama",
        "/graph search Ollama",
        "/graph",
        "/graph del SQLite",
        "exit",
    ])
    with patch("builtins.input", lambda _prompt="": next(inputs)):
        assistant.run_assistant(knowledge_graph=kg)

    out = capsys.readouterr().out
    assert "Added node 'JUGNU'" in out
    assert "Linked jugnu -[depends_on]-> ollama" in out
    assert "Extracted 1 relationship(s)." in out
    assert "Neighbors of 'JUGNU'" in out
    assert "Path: jugnu -[depends_on]-> ollama" in out
    assert "Deleted node 'SQLite'" in out
