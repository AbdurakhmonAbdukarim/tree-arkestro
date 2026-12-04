"""Shared memory: what earlier steps produced, sliced for one fresh session.

Every finished step leaves a short summary and a list of facts (file paths, names,
types, decisions) on its node. A group's integration replaces the details of its
subtree with one summary. A new session sees:
  * the main goal and where this step sits in the tree;
  * the results of the steps before it - its earlier siblings, then its parent's
    earlier siblings, and so on up to the root (nearest first, until the budget is used);
  * the list of files that exist in the workspace.
Never the chat history, never unrelated branches' details.
"""
from __future__ import annotations

from pathlib import Path

from ..llm import estimate_tokens
from .task_tree import DONE_STATES, TaskNode, TaskTree

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
             ".mypy_cache", "dist", "build", ".idea", ".vscode"}


def workspace_listing(root: Path, limit: int = 80) -> list[str]:
    if not root.exists():
        return []
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or p.is_dir():
            continue
        out.append(rel.as_posix())
        if len(out) >= limit:
            out.append("... (more files)")
            break
    return out


def node_result(n: TaskNode, max_chars: int = 600) -> str:
    text = f"- {n.title}: {n.summary or '(no summary)'}"
    if n.status == "skipped":
        text = f"- {n.title}: SKIPPED by the user. {n.summary}"
    if n.facts:
        text += "\n  facts: " + "; ".join(n.facts)
    return text[:max_chars]


def earlier_results(tree: TaskTree, node: TaskNode, budget_tokens: int) -> str:
    chosen: list[tuple[int, str]] = []   # (order key, text)
    used = 0
    level, cur = 0, node
    while cur is not None:
        sibs = tree.earlier_siblings(cur)
        for idx, s in reversed(list(enumerate(sibs))):  # nearest first
            if s.status not in DONE_STATES:
                continue
            text = node_result(s)
            cost = estimate_tokens(text)
            if used + cost > budget_tokens:
                break
            used += cost
            chosen.append(((-level, idx), text))
        cur = tree.nodes[cur.parent] if cur.parent else None
        level += 1
    chosen.sort()
    return "\n".join(t for _, t in chosen) or "(nothing done yet)"


def where(tree: TaskTree, node: TaskNode) -> str:
    chain = [a.title for a in reversed(tree.ancestors(node))] + [node.title]
    return " > ".join(chain)


def context_block(tree: TaskTree, node: TaskNode, workspace: Path, budget_tokens: int) -> dict:
    files = workspace_listing(workspace)
    return {
        "main_goal": tree.root.goal[:600],
        "where": where(tree, node),
        "earlier": earlier_results(tree, node, budget_tokens),
        "files": "\n".join(files) if files else "(empty)",
    }
