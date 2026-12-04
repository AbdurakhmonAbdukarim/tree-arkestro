"""Generic task tree, persisted to workflow/tree.json after every change.

Any request becomes a root node. Each node is, in turn,
  * unexpanded - not decided yet;
  * group      - split into ordered children (step by step, top to bottom);
  * leaf       - one step: write one file, run one command, write one answer,
                 or hand the whole node to a profile.
Depth is dynamic: the planner splits a node only while it is too big for one step.
Execution is depth-first in child order, so the tree is also the step-by-step plan.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

UNEXPANDED, GROUP, LEAF = "unexpanded", "group", "leaf"
PENDING, IN_PROGRESS, COMPLETED, FAILED, SKIPPED = (
    "pending", "in_progress", "completed", "failed", "skipped")
DONE_STATES = (COMPLETED, SKIPPED)

ACTIONS = ("write_file", "run_command", "answer", "profile")


@dataclass
class TaskNode:
    id: str
    title: str
    goal: str
    done_when: str = ""
    parent: str | None = None
    depth: int = 0
    kind: str = UNEXPANDED
    children: list[str] = field(default_factory=list)
    status: str = PENDING
    # leaf action
    action: str = ""          # one of ACTIONS
    path: str = ""            # write_file: the file; profile: output folder
    command: str = ""         # run_command
    profile: str = ""         # profile name
    # results
    summary: str = ""         # what was done, for later steps (also groups, after integration)
    facts: list[str] = field(default_factory=list)  # names, paths, types, decisions
    error: str = ""
    attempts: int = 0
    fix_round: int = 0        # how many times this step was turned into fix + retry
    integrate_round: int = 0  # how many times "missing" children were added
    role: str = ""            # "" | fix_group | fix | retry | added


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:32] or "step"


class TaskTree:
    def __init__(self, path: Path):
        self.path = path
        self.nodes: dict[str, TaskNode] = {}
        self.root_id = "root"

    @classmethod
    def load(cls, path: Path) -> "TaskTree":
        t = cls(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        t.root_id = data["root"]
        t.nodes = {n["id"]: TaskNode(**n) for n in data["nodes"]}
        for n in t.nodes.values():  # interrupted mid-step: that step runs again
            if n.status == IN_PROGRESS and n.kind == LEAF:
                n.status = PENDING
        return t

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"root": self.root_id,
                                   "nodes": [asdict(n) for n in self.nodes.values()]},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    @property
    def root(self) -> TaskNode:
        return self.nodes[self.root_id]

    def add_root(self, title: str, goal: str, done_when: str) -> TaskNode:
        n = TaskNode(id=self.root_id, title=title, goal=goal, done_when=done_when)
        self.nodes = {n.id: n}
        return n

    def add_child(self, parent: TaskNode, title: str, goal: str, done_when: str = "",
                  **leaf) -> TaskNode:
        base = f"{parent.id}.{slug(title)}" if parent.id != self.root_id else slug(title)
        nid, i = base, 2
        while nid in self.nodes:
            nid, i = f"{base}_{i}", i + 1
        n = TaskNode(id=nid, title=title, goal=goal, done_when=done_when, parent=parent.id,
                     depth=parent.depth + 1, **leaf)
        self.nodes[nid] = n
        parent.children.append(nid)
        return n

    def ancestors(self, node: TaskNode) -> list[TaskNode]:
        out = []
        while node.parent:
            node = self.nodes[node.parent]
            out.append(node)
        return out

    def earlier_siblings(self, node: TaskNode) -> list[TaskNode]:
        if not node.parent:
            return []
        sibs = self.nodes[node.parent].children
        return [self.nodes[s] for s in sibs[:sibs.index(node.id)]]

    def walk(self):
        stack = [self.root_id]
        while stack:
            n = self.nodes[stack.pop()]
            yield n
            stack.extend(reversed(n.children))

    def unexpanded(self) -> list[TaskNode]:
        return sorted((n for n in self.walk() if n.kind == UNEXPANDED), key=lambda n: n.depth)

    def next_action(self) -> tuple[str, TaskNode] | None:
        """The next thing to do, depth-first: ('expand'|'execute'|'integrate', node).

        Returns None when the root is finished, or when a failed step blocks the way
        (steps are sequential: later steps may rely on the failed one)."""
        def visit(n: TaskNode):
            if n.status in DONE_STATES or n.status == FAILED:
                return None
            if n.kind == UNEXPANDED:
                return ("expand", n)
            if n.kind == LEAF:
                return ("execute", n)
            for c in n.children:
                child = self.nodes[c]
                if child.status == FAILED:
                    return ("blocked", child)
                found = visit(child)
                if found:
                    return found
            return ("integrate", n)
        found = visit(self.root)
        return None if found is None or found[0] == "blocked" else found

    def failed(self) -> list[TaskNode]:
        return [n for n in self.walk() if n.status == FAILED]

    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for n in self.walk():
            if n.kind == LEAF:
                c[n.status] = c.get(n.status, 0) + 1
        return c

    def render(self, show_goal: bool = False) -> str:
        icon = {PENDING: " ", IN_PROGRESS: "~", COMPLETED: "x", FAILED: "!", SKIPPED: "-"}
        lines: list[str] = []

        def label(n: TaskNode) -> str:
            s = n.title
            if n.kind == LEAF:
                detail = {"write_file": f"write {n.path}",
                          "run_command": f"run: {n.command}" if n.command else "run a command",
                          "answer": "answer", "profile": f"profile {n.profile} -> {n.path}"}
                s += f"  <{detail.get(n.action, n.action)}>"
            elif n.kind == UNEXPANDED:
                s += "  (not split yet)"
            if show_goal and n.goal and n.goal != n.title:
                s += f"\n{' ' * 4}{n.goal[:110]}"
            return s

        def rec(nid: str, prefix: str, last: bool, top: bool):
            n = self.nodes[nid]
            if top:
                lines.append(f"[{icon[n.status]}] {label(n)}")
                cp = ""
            else:
                text = label(n).replace("\n", "\n" + prefix + ("    " if last else "|   "))
                lines.append(f"{prefix}{'`-- ' if last else '|-- '}[{icon[n.status]}] {text}")
                cp = prefix + ("    " if last else "|   ")
            for i, c in enumerate(n.children):
                rec(c, cp, i == len(n.children) - 1, False)

        rec(self.root_id, "", True, True)
        return "\n".join(lines)
