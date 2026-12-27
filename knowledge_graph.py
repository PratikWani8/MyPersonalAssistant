"""Local Personal Note & Concept Graph Builder for JUGNU.

Extracts and stores lightweight entity/topic nodes and directed relationships
(related_to, depends_on, part_of) in knowledge_graph.json with cycle-safe
neighbor/path traversal helpers.
"""
from __future__ import annotations

import json
import os
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


GRAPH_FILE = "knowledge_graph.json"
VALID_RELATIONS = ("related_to", "depends_on", "part_of")

_EXTRACTION_RULES = (
    (re.compile(r"\b([A-Za-z0-9_.-]{2,40})\s+(?:depends on|requires)\s+([A-Za-z0-9_.-]{2,40})\b", re.IGNORECASE), "depends_on"),
    (re.compile(r"\b([A-Za-z0-9_.-]{2,40})\s+(?:is part of|belongs to)\s+([A-Za-z0-9_.-]{2,40})\b", re.IGNORECASE), "part_of"),
    (re.compile(r"\b([A-Za-z0-9_.-]{2,40})\s+(?:is related to|relates to|connects to)\s+([A-Za-z0-9_.-]{2,40})\b", re.IGNORECASE), "related_to"),
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_id(label_or_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (label_or_id or "").strip().lower()).strip("_")


@dataclass
class GraphNode:
    id: str
    label: str
    kind: str = "concept"
    notes: str = ""
    tags: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "notes": self.notes,
            "tags": list(self.tags),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GraphNode":
        label = str(data.get("label") or data.get("id") or "").strip()
        nid = str(data.get("id") or _normalize_id(label))
        return cls(
            id=nid,
            label=label or nid,
            kind=str(data.get("kind") or "concept").strip() or "concept",
            notes=str(data.get("notes") or "").strip(),
            tags=[str(t).strip() for t in (data.get("tags") or []) if str(t).strip()],
            created_at=str(data.get("created_at") or _now_iso()),
        )


@dataclass
class GraphEdge:
    source: str
    target: str
    relation: str = "related_to"
    weight: float = 1.0
    created_at: str = field(default_factory=_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "weight": round(float(self.weight), 3),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GraphEdge":
        rel = str(data.get("relation") or "related_to").strip()
        if rel not in VALID_RELATIONS:
            rel = "related_to"
        return cls(
            source=str(data.get("source") or "").strip(),
            target=str(data.get("target") or "").strip(),
            relation=rel,
            weight=float(data.get("weight", 1.0)),
            created_at=str(data.get("created_at") or _now_iso()),
        )


class KnowledgeGraph:
    """Persistent directed concept/entity graph with cycle-safe traversal queries."""

    def __init__(self, filepath: str = GRAPH_FILE):
        self.filepath = filepath
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: List[GraphEdge] = []
        self.load()

    def load(self) -> None:
        self.nodes = {}
        self.edges = []
        if not os.path.isfile(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return
            for raw_n in data.get("nodes", []):
                if isinstance(raw_n, dict):
                    node = GraphNode.from_dict(raw_n)
                    if node.id:
                        self.nodes[node.id] = node
            for raw_e in data.get("edges", []):
                if isinstance(raw_e, dict):
                    edge = GraphEdge.from_dict(raw_e)
                    if edge.source in self.nodes and edge.target in self.nodes and edge.source != edge.target:
                        self.edges.append(edge)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            self.nodes = {}
            self.edges = []

    def save(self) -> None:
        parent = os.path.dirname(self.filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "nodes": [n.to_dict() for n in sorted(self.nodes.values(), key=lambda x: x.label.lower())],
            "edges": [e.to_dict() for e in self.edges],
        }
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def stats(self) -> Dict[str, int]:
        return {"nodes": len(self.nodes), "edges": len(self.edges)}

    def add_node(
        self,
        label: str,
        kind: str = "concept",
        notes: str = "",
        tags: Optional[List[str]] = None,
    ) -> GraphNode:
        clean_label = (label or "").strip()
        nid = _normalize_id(clean_label)
        if not nid:
            raise ValueError("Node label cannot be empty.")

        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        existing = self.nodes.get(nid)
        if existing is not None:
            if notes.strip():
                existing.notes = notes.strip()
            if kind.strip():
                existing.kind = kind.strip()
            for tag in clean_tags:
                if tag not in existing.tags:
                    existing.tags.append(tag)
            self.save()
            return existing

        node = GraphNode(
            id=nid,
            label=clean_label,
            kind=(kind or "concept").strip() or "concept",
            notes=(notes or "").strip(),
            tags=clean_tags,
        )
        self.nodes[nid] = node
        self.save()
        return node

    def get_node(self, label_or_id: str) -> Optional[GraphNode]:
        nid = _normalize_id(label_or_id)
        return self.nodes.get(nid)

    def update_node(
        self,
        label_or_id: str,
        label: Optional[str] = None,
        kind: Optional[str] = None,
        notes: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> GraphNode:
        node = self.get_node(label_or_id)
        if node is None:
            raise KeyError(f"Node '{label_or_id}' not found.")
        if label is not None and label.strip():
            node.label = label.strip()
        if kind is not None and kind.strip():
            node.kind = kind.strip()
        if notes is not None:
            node.notes = notes.strip()
        if tags is not None:
            node.tags = [str(t).strip() for t in tags if str(t).strip()]
        self.save()
        return node

    def delete_node(self, label_or_id: str) -> bool:
        nid = _normalize_id(label_or_id)
        if nid not in self.nodes:
            return False
        del self.nodes[nid]
        self.edges = [e for e in self.edges if e.source != nid and e.target != nid]
        self.save()
        return True

    def add_edge(
        self,
        source: str,
        target: str,
        relation: str = "related_to",
        weight: float = 1.0,
        auto_create: bool = True,
    ) -> GraphEdge:
        rel = (relation or "").strip().lower()
        if rel not in VALID_RELATIONS:
            raise ValueError(f"Invalid relation '{relation}'. Use one of: {', '.join(VALID_RELATIONS)}")

        src_id = _normalize_id(source)
        dst_id = _normalize_id(target)
        if not src_id or not dst_id:
            raise ValueError("Source and target nodes cannot be empty.")
        if src_id == dst_id:
            raise ValueError("Self-referential edges are not allowed.")

        if src_id not in self.nodes:
            if not auto_create:
                raise KeyError(f"Source node '{source}' not found.")
            self.add_node(source)
        if dst_id not in self.nodes:
            if not auto_create:
                raise KeyError(f"Target node '{target}' not found.")
            self.add_node(target)

        for existing in self.edges:
            if existing.source == src_id and existing.target == dst_id and existing.relation == rel:
                existing.weight = float(weight)
                self.save()
                return existing

        edge = GraphEdge(source=src_id, target=dst_id, relation=rel, weight=float(weight))
        self.edges.append(edge)
        self.save()
        return edge

    def remove_edge(self, source: str, target: str, relation: Optional[str] = None) -> int:
        src_id = _normalize_id(source)
        dst_id = _normalize_id(target)
        before = len(self.edges)
        self.edges = [
            e for e in self.edges
            if not (e.source == src_id and e.target == dst_id and (relation is None or e.relation == relation))
        ]
        removed = before - len(self.edges)
        if removed:
            self.save()
        return removed

    def extract_from_text(self, text: str) -> List[GraphEdge]:
        """Extract lightweight entity relationships from plain text into the graph."""
        created: List[GraphEdge] = []
        raw = (text or "").strip()
        if not raw:
            return created
        for pattern, rel in _EXTRACTION_RULES:
            for match in pattern.finditer(raw):
                src, dst = match.group(1).strip(), match.group(2).strip()
                if _normalize_id(src) and _normalize_id(dst) and _normalize_id(src) != _normalize_id(dst):
                    created.append(self.add_edge(src, dst, relation=rel, auto_create=True))
        return created

    def search_nodes(self, query: str = "") -> List[GraphNode]:
        q = (query or "").strip().lower()
        items = list(self.nodes.values())
        if q:
            items = [
                n for n in items
                if q in n.id or q in n.label.lower() or q in n.kind.lower()
                or q in n.notes.lower() or any(q in t.lower() for t in n.tags)
            ]
        return sorted(items, key=lambda n: n.label.lower())

    def get_neighbors(
        self,
        label_or_id: str,
        relation: Optional[str] = None,
        direction: str = "both",
        max_depth: int = 1,
    ) -> List[Dict[str, Any]]:
        """Cycle-safe BFS neighbor lookup supporting outgoing, incoming, or both directions."""
        start_id = _normalize_id(label_or_id)
        if start_id not in self.nodes:
            return []
        depth_limit = max(1, int(max_depth))
        visited = {start_id}
        queue = deque([(start_id, 0)])
        results: List[Dict[str, Any]] = []

        while queue:
            curr_id, depth = queue.popleft()
            if depth >= depth_limit:
                continue
            for edge in self.edges:
                if relation and edge.relation != relation:
                    continue
                nxt = None
                edge_dir = None
                if direction in ("out", "both") and edge.source == curr_id:
                    nxt, edge_dir = edge.target, "out"
                elif direction in ("in", "both") and edge.target == curr_id:
                    nxt, edge_dir = edge.source, "in"
                if nxt and nxt in self.nodes and nxt not in visited:
                    visited.add(nxt)
                    results.append({
                        "node": self.nodes[nxt],
                        "relation": edge.relation,
                        "direction": edge_dir,
                        "depth": depth + 1,
                        "via": curr_id,
                    })
                    queue.append((nxt, depth + 1))
        return results

    def find_path(
        self,
        source: str,
        target: str,
        max_depth: int = 8,
        undirected: bool = False,
    ) -> List[Dict[str, str]]:
        """Cycle-safe BFS shortest path between source and target nodes."""
        src_id = _normalize_id(source)
        dst_id = _normalize_id(target)
        if src_id not in self.nodes or dst_id not in self.nodes or src_id == dst_id:
            return []

        visited = {src_id}
        queue = deque([(src_id, [])])
        while queue:
            curr_id, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            for edge in self.edges:
                nxt = None
                step = None
                if edge.source == curr_id:
                    nxt = edge.target
                    step = {"source": edge.source, "relation": edge.relation, "target": edge.target}
                elif undirected and edge.target == curr_id:
                    nxt = edge.source
                    step = {"source": curr_id, "relation": edge.relation, "target": nxt}
                if nxt and nxt in self.nodes and nxt not in visited:
                    new_path = path + [step]
                    if nxt == dst_id:
                        return new_path
                    visited.add(nxt)
                    queue.append((nxt, new_path))
        return []
