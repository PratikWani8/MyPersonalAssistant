"""Non-Linear Conversation Tree Branching & Timeline Explorer for JUGNU.

Supports tree-structured chat nodes (id, parent_id, children_ids, active_child_id,
role, content, timestamp), lossless migration from flat history/vault chats,
forking from any turn, edit-and-fork user prompts, sibling switching, and
linear active-path reconstruction for core.build_messages() and exporter.py.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TreeNode:
    """Single message turn inside a branching conversation tree."""
    id: str
    parent_id: Optional[str]
    role: str
    content: str
    timestamp: Optional[str] = None
    is_error: bool = False
    images: List[str] = field(default_factory=list)
    trace: List[Dict[str, Any]] = field(default_factory=list)
    children_ids: List[str] = field(default_factory=list)
    active_child_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "id": self.id,
            "parent_id": self.parent_id,
            "children_ids": list(self.children_ids),
            "active_child_id": self.active_child_id,
            "role": self.role,
            "content": self.content,
        }
        if self.timestamp:
            data["timestamp"] = self.timestamp
        if self.is_error:
            data["is_error"] = True
        if self.images:
            data["images"] = list(self.images)
        if self.trace:
            data["trace"] = list(self.trace)
        return data

    def to_message_dict(self) -> Dict[str, Any]:
        msg: Dict[str, Any] = {
            "id": self.id,
            "role": self.role,
            "content": self.content,
        }
        if self.timestamp:
            msg["time"] = self.timestamp
        if self.is_error:
            msg["is_error"] = True
        if self.images:
            msg["images"] = list(self.images)
        if self.trace:
            msg["trace"] = list(self.trace)
        return msg

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TreeNode":
        return cls(
            id=str(data.get("id") or f"n_{uuid.uuid4().hex[:8]}"),
            parent_id=data.get("parent_id"),
            role=str(data.get("role", "user")),
            content=str(data.get("content", "")),
            timestamp=data.get("timestamp") or data.get("time"),
            is_error=bool(data.get("is_error", False)),
            images=[str(x) for x in (data.get("images") or []) if x],
            trace=list(data.get("trace") or []),
            children_ids=list(data.get("children_ids") or []),
            active_child_id=data.get("active_child_id"),
        )


class ChatTree:
    """DAG/tree structure managing branching message history for a single chat."""

    def __init__(
        self,
        root_ids: Optional[List[str]] = None,
        active_root_id: Optional[str] = None,
        nodes: Optional[Dict[str, TreeNode]] = None,
    ):
        self.root_ids: List[str] = list(root_ids or [])
        self.active_root_id: Optional[str] = active_root_id
        self.nodes: Dict[str, TreeNode] = dict(nodes or {})

    def _new_id(self) -> str:
        nid = f"n_{uuid.uuid4().hex[:8]}"
        while nid in self.nodes:
            nid = f"n_{uuid.uuid4().hex[:8]}"
        return nid

    def active_path_nodes(self) -> List[TreeNode]:
        """Follow active_root_id -> active_child_id pointers to reconstruct active branch."""
        path: List[TreeNode] = []
        seen = set()
        curr_id = self.active_root_id
        while curr_id and curr_id in self.nodes and curr_id not in seen:
            seen.add(curr_id)
            node = self.nodes[curr_id]
            path.append(node)
            curr_id = node.active_child_id
        return path

    def active_messages(self) -> List[Dict[str, Any]]:
        """Reconstruct linear message dicts matching core.build_messages() and exporter.py."""
        return [n.to_message_dict() for n in self.active_path_nodes()]

    def active_leaf_id(self) -> Optional[str]:
        path = self.active_path_nodes()
        return path[-1].id if path else None

    def append_message(
        self,
        role: str,
        content: str,
        timestamp: Optional[str] = None,
        is_error: bool = False,
        parent_id: Optional[str] = "__ACTIVE_LEAF__",
        node_id: Optional[str] = None,
        images: Optional[List[str]] = None,
        trace: Optional[List[Dict[str, Any]]] = None,
    ) -> TreeNode:
        """Append a message node under the active leaf (or explicit parent_id)."""
        if parent_id == "__ACTIVE_LEAF__":
            parent_id = self.active_leaf_id()
        elif parent_id is not None and parent_id not in self.nodes:
            raise KeyError(f"Parent node '{parent_id}' not found.")

        nid = node_id or self._new_id()
        node = TreeNode(
            id=nid,
            parent_id=parent_id,
            role=role,
            content=content,
            timestamp=timestamp,
            is_error=is_error,
            images=[str(x) for x in (images or []) if x],
            trace=list(trace or []),
        )
        self.nodes[nid] = node
        if parent_id is None:
            self.root_ids.append(nid)
            self.active_root_id = nid
        else:
            parent = self.nodes[parent_id]
            parent.children_ids.append(nid)
            parent.active_child_id = nid
        return node

    def fork_at(self, node_id: str) -> TreeNode:
        """Checkout node_id and clear its active_child_id so the next turn starts a new fork."""
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found.")
        self.checkout(node_id)
        node = self.nodes[node_id]
        node.active_child_id = None
        return node

    def edit_and_fork(
        self,
        node_id: str,
        new_content: str,
        timestamp: Optional[str] = None,
    ) -> TreeNode:
        """Create a sibling branch replacing an existing turn's content and switch to it."""
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found.")
        clean = (new_content or "").strip()
        if not clean:
            raise ValueError("Edited prompt content cannot be empty.")
        orig = self.nodes[node_id]
        return self.append_message(
            role=orig.role,
            content=clean,
            timestamp=timestamp,
            is_error=False,
            parent_id=orig.parent_id,
        )

    def siblings_of(self, node_id: str) -> List[str]:
        if node_id not in self.nodes:
            return []
        parent_id = self.nodes[node_id].parent_id
        if parent_id is None:
            return list(self.root_ids)
        parent = self.nodes.get(parent_id)
        return list(parent.children_ids) if parent else []

    def sibling_info(self, node_id: str) -> Tuple[int, int]:
        """Return 1-based (index, total) sibling counts for inline ◀ 2/3 ▶ controls."""
        sibs = self.siblings_of(node_id)
        if not sibs or node_id not in sibs:
            return (1, 1)
        return (sibs.index(node_id) + 1, len(sibs))

    def switch_sibling(self, node_id: str, delta: int) -> TreeNode:
        """Cycle to next/previous sibling branch at node_id's level."""
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found.")
        sibs = self.siblings_of(node_id)
        if len(sibs) <= 1:
            return self.nodes[node_id]
        new_idx = (sibs.index(node_id) + delta) % len(sibs)
        target_id = sibs[new_idx]
        parent_id = self.nodes[node_id].parent_id
        if parent_id is None:
            self.active_root_id = target_id
        else:
            self.nodes[parent_id].active_child_id = target_id
        return self.nodes[target_id]

    def checkout(self, node_id: str) -> List[TreeNode]:
        """Activate the root-to-node_id path (preserving any active descendant if set)."""
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found.")
        chain: List[str] = []
        curr: Optional[str] = node_id
        seen = set()
        while curr and curr in self.nodes and curr not in seen:
            seen.add(curr)
            chain.append(curr)
            curr = self.nodes[curr].parent_id
        chain.reverse()
        if chain:
            self.active_root_id = chain[0]
            for parent_id, child_id in zip(chain[:-1], chain[1:]):
                self.nodes[parent_id].active_child_id = child_id
        return self.active_path_nodes()

    def list_branches(self) -> List[Dict[str, Any]]:
        """Return pre-order traversal of nodes with depth, sibling info, and active flag."""
        active_ids = {n.id for n in self.active_path_nodes()}
        items: List[Dict[str, Any]] = []

        def walk(nid: str, depth: int) -> None:
            node = self.nodes.get(nid)
            if not node:
                return
            pos, total = self.sibling_info(nid)
            preview = node.content.replace("\n", " ").strip()[:64]
            items.append({
                "id": node.id,
                "role": node.role,
                "depth": depth,
                "preview": preview,
                "sibling": f"{pos}/{total}",
                "has_siblings": total > 1,
                "active": node.id in active_ids,
                "children_count": len(node.children_ids),
            })
            for cid in node.children_ids:
                walk(cid, depth + 1)

        for rid in self.root_ids:
            walk(rid, 0)
        return items

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_ids": list(self.root_ids),
            "active_root_id": self.active_root_id,
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatTree":
        raw_nodes = data.get("nodes") or {}
        nodes = {
            str(nid): TreeNode.from_dict(ndata)
            for nid, ndata in raw_nodes.items()
            if isinstance(ndata, dict)
        }
        root_ids = [str(r) for r in (data.get("root_ids") or []) if str(r) in nodes]
        active_root = data.get("active_root_id")
        if active_root not in nodes:
            active_root = root_ids[0] if root_ids else None
        return cls(root_ids=root_ids, active_root_id=active_root, nodes=nodes)

    @classmethod
    def from_messages(cls, messages: List[Dict[str, Any]]) -> "ChatTree":
        """Losslessly convert a flat legacy message list into a linear ChatTree."""
        tree = cls()
        for msg in messages or []:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = msg.get("content")
            if role not in ("user", "assistant") or not isinstance(content, str):
                continue
            tree.append_message(
                role=role,
                content=content,
                timestamp=msg.get("time") or msg.get("timestamp"),
                is_error=bool(msg.get("is_error", False)),
                node_id=msg.get("id") if isinstance(msg.get("id"), str) else None,
            )
        return tree


def ensure_chat_tree(chat: Dict[str, Any]) -> ChatTree:
    """Ensure a chat dict has a valid 'tree' synchronized with 'messages'."""
    if not isinstance(chat, dict):
        return ChatTree()

    raw_tree = chat.get("tree")
    if isinstance(raw_tree, dict) and isinstance(raw_tree.get("nodes"), dict):
        tree = ChatTree.from_dict(raw_tree)
        if tree.nodes:
            # Keep external message appends in sync if flat messages grew beyond tree
            active_msgs = tree.active_messages()
            flat_msgs = chat.get("messages") or []
            if len(flat_msgs) > len(active_msgs) and all(
                i < len(flat_msgs) and flat_msgs[i].get("content") == active_msgs[i].get("content")
                for i in range(len(active_msgs))
            ):
                for extra in flat_msgs[len(active_msgs):]:
                    if isinstance(extra, dict) and extra.get("role") in ("user", "assistant"):
                        tree.append_message(
                            role=extra["role"],
                            content=str(extra.get("content", "")),
                            timestamp=extra.get("time"),
                            is_error=bool(extra.get("is_error", False)),
                        )
                chat["tree"] = tree.to_dict()
            chat["messages"] = tree.active_messages()
            return tree

    tree = ChatTree.from_messages(chat.get("messages") or [])
    if tree.nodes:
        chat["tree"] = tree.to_dict()
        chat["messages"] = tree.active_messages()
    return tree


def sync_chat_tree(chat: Dict[str, Any], tree: ChatTree) -> Dict[str, Any]:
    """Persist tree changes back onto a chat dict and synchronize chat['messages']."""
    chat["tree"] = tree.to_dict()
    chat["messages"] = tree.active_messages()
    return chat


def migrate_chats(chats: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Losslessly migrate a list of legacy flat or tree chats in place."""
    if not isinstance(chats, list):
        return []
    for chat in chats:
        if isinstance(chat, dict):
            ensure_chat_tree(chat)
    return chats
