"""Execution tree: nested nodes, persisted to workflow/tree.json after every change.

A node is either
  * a group  - has children; it was split because it held more than one file, or
  * a leaf   - owns exactly one file and is executed in one fresh LLM session.
Depth is not fixed: a node is split only while it still holds more than one file,
so small parts of the project stay shallow and big parts grow deeper.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

UNEXPANDED, GROUP, LEAF = "unexpanded", "group", "leaf"
PENDING, IN_PROGRESS, COMPLETED, FAILED = "pending", "in_progress", "completed", "failed"


@dataclass
class Node:
    id: str
    title: str
    spec: str = ""
    files: list[str] = field(default_factory=list)
    parent: str | None = None
    depth: int = 0
    kind: str = UNEXPANDED
    children: list[str] = field(default_factory=list)
    status: str = PENDING
    uses: list[str] = field(default_factory=list)   # files this leaf imports from
    attempts: int = 0
    error: str = ""
    fix_of: str | None = None                        # fix nodes point at the leaf they repair


def slug(text: str, fallback: str = "node") -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:40] or fallback


class Tree:
    def __init__(self, path: Path):
        self.path = path
        self.nodes: dict[str, Node] = {}
        self.root_id = "root"

    # ---------- persistence ----------
    @classmethod
    def load(cls, path: Path) -> "Tree":
        t = cls(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        t.root_id = data["root"]
        t.nodes = {n["id"]: Node(**n) for n in data["nodes"]}
        # A crash mid-call leaves nodes in_progress; they simply run again.
        for n in t.nodes.values():
            if n.status == IN_PROGRESS:
                n.status = PENDING
        return t

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"root": self.root_id,
                                   "nodes": [asdict(n) for n in self.nodes.values()]},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: tree.json is never half-written

    # ---------- structure ----------
    @property
    def root(self) -> Node:
        return self.nodes[self.root_id]

    def add_root(self, title: str, spec: str, files: list[str]) -> Node:
        node = Node(id=self.root_id, title=title, spec=spec, files=list(files))
        self.nodes[node.id] = node
        return node

    def add_child(self, parent: Node, title: str, spec: str, files: list[str],
                  kind: str = UNEXPANDED, fix_of: str | None = None) -> Node:
        base = f"{parent.id}.{slug(title)}" if parent.id != self.root_id else slug(title)
        nid, i = base, 2
        while nid in self.nodes:
            nid, i = f"{base}_{i}", i + 1
        node = Node(id=nid, title=title, spec=spec, files=list(files), parent=parent.id,
                    depth=parent.depth + 1, kind=kind, fix_of=fix_of)
        self.nodes[nid] = node
        parent.children.append(nid)
        return node

    def walk(self, start: str | None = None):
        stack = [start or self.root_id]
        while stack:
            n = self.nodes[stack.pop()]
            yield n
            stack.extend(reversed(n.children))

    def unexpanded(self) -> list[Node]:
        """Breadth-first, so the top of the tree is decided before its details."""
        return sorted((n for n in self.walk() if n.kind == UNEXPANDED), key=lambda n: n.depth)

    def leaves(self) -> list[Node]:
        return [n for n in self.walk() if n.kind == LEAF]

    def owner_of(self, path: str) -> Node | None:
        for n in self.leaves():
            if n.files == [path] and n.fix_of is None:
                return n
        return None

    def ancestors(self, node: Node) -> list[Node]:
        out = []
        while node.parent:
            node = self.nodes[node.parent]
            out.append(node)
        return out

    # ---------- execution order ----------
    def ready_leaves(self, done_files: set[str]) -> list[Node]:
        """Pending leaves whose `uses` files all exist (completed leaf or fixed template)."""
        return [n for n in self.leaves()
                if n.status == PENDING and n.fix_of is None
                and all(u in done_files for u in n.uses)]

    def group_status(self, node: Node) -> str:
        if node.kind == LEAF:
            return node.status
        states = {self.group_status(self.nodes[c]) for c in node.children}
        if not states:
            return PENDING
        if states == {COMPLETED}:
            return COMPLETED
        if FAILED in states:
            return FAILED
        return IN_PROGRESS if COMPLETED in states or IN_PROGRESS in states else PENDING

    # ---------- display ----------
    def render(self) -> str:
        icon = {PENDING: " ", IN_PROGRESS: "~", COMPLETED: "x", FAILED: "!"}
        lines: list[str] = []

        def rec(nid: str, prefix: str, last: bool, top: bool):
            n = self.nodes[nid]
            st = self.group_status(n)
            label = n.title
            if n.kind == LEAF:
                label += f"  -> {n.files[0]}" + ("  (fix)" if n.fix_of else "")
            elif n.kind == UNEXPANDED:
                label += f"  [{len(n.files)} files, not split yet]"
            if top:
                lines.append(f"[{icon[st]}] {label}")
                child_prefix = ""
            else:
                lines.append(f"{prefix}{'`-- ' if last else '|-- '}[{icon[st]}] {label}")
                child_prefix = prefix + ("    " if last else "|   ")
            for i, c in enumerate(n.children):
                rec(c, child_prefix, i == len(n.children) - 1, False)

        rec(self.root_id, "", True, True)
        return "\n".join(lines)
