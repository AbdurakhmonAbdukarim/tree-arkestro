"""Decompose: one fresh session per node decides 'one step' or 'split into children'.

The model's reply is validated; invalid replies are retried, a split that makes no
progress (one child) is retried as a forced single step, and at max depth the node is
forced to be one step. If the model still cannot answer, the node becomes an `answer`
step, so planning always terminates.
"""
from __future__ import annotations

import re

from ..llm import LLMBackend, parse_json_reply
from ..profiles import PROFILES
from . import prompts
from .memory import context_block
from .settings import Settings
from .task_tree import ACTIONS, GROUP, LEAF, TaskNode, TaskTree

BAD_PATH = re.compile(r"(^[/\\])|(^[A-Za-z]:)|(\.\.)")


def safe_path(path: str) -> str | None:
    p = str(path or "").strip().strip("`'\"").replace("\\", "/")
    if p.startswith("./"):
        p = p[2:]
    if not p or BAD_PATH.search(p) or p.endswith("/"):
        return None
    return p


def profiles_text() -> str:
    lines = "\n".join(f"  {name}: {mod.DESCRIPTION}" for name, mod in PROFILES.items())
    return prompts.PROFILE_LINE.format(lines=lines) if PROFILES else ""


def decompose(llm: LLMBackend, tree: TaskTree, node: TaskNode, workspace, cfg: Settings,
              log=print) -> None:
    force = node.depth >= cfg.max_depth
    for attempt in range(cfg.retries + 2):
        ctx = context_block(tree, node, workspace, cfg.context_budget)
        user = prompts.DECIDE_USER.format(
            **ctx, goal=node.goal, done_when=node.done_when or "the goal is achieved",
            profiles=profiles_text(), min_children=cfg.min_children,
            max_children=cfg.max_children, force=prompts.FORCE_LEAF if force else "")
        reply = llm.chat(prompts.DECIDE_SYSTEM, user, schema=prompts.DECIDE_SCHEMA,
                         max_tokens=1500, tag=f"decide.{node.id}").text
        try:
            data = parse_json_reply(reply)
        except ValueError:
            log(f"  decide {node.id}: reply is not JSON (attempt {attempt + 1})")
            continue
        if not isinstance(data, dict):
            continue
        if data.get("decision") == "split" and not force:
            children = _valid_children(data.get("children"), cfg)
            if children is None:
                log(f"  decide {node.id}: bad split (attempt {attempt + 1})")
                continue
            if len(children) == 1:
                force = True  # splitting into one part makes no progress
                continue
            node.kind = GROUP
            for c in children:
                tree.add_child(node, c["title"], c["goal"], c["done_when"])
            log(f"  split {node.id} -> " + " | ".join(c["title"] for c in children))
            return
        if _apply_leaf(node, data):
            log(f"  step  {node.id}: {node.action}"
                + (f" {node.path}" if node.path else "") + (f" `{node.command}`" if node.command else ""))
            return
        log(f"  decide {node.id}: bad step (attempt {attempt + 1})")
    node.kind, node.action = LEAF, "answer"
    log(f"  decide {node.id}: no usable plan from the model, doing it as one answer step")


def _valid_children(raw, cfg: Settings) -> list[dict] | None:
    if not isinstance(raw, list):
        return None
    out, seen = [], set()
    for c in raw:
        if not isinstance(c, dict):
            continue
        title = " ".join(str(c.get("title") or "").split())[:60]
        goal = str(c.get("goal") or "").strip()
        if not goal:
            continue
        title = title or goal[:40]
        if title.lower() in seen:
            continue
        seen.add(title.lower())
        out.append({"title": title, "goal": goal[:1200],
                    "done_when": str(c.get("done_when") or "").strip()[:300]})
    if not out:
        return None
    if len(out) > cfg.max_children + 2:
        return None  # far too many: ask again rather than drop work silently
    return out


def _apply_leaf(node: TaskNode, data: dict) -> bool:
    action = str(data.get("action") or "").strip().lower()
    if action not in ACTIONS:
        return False
    if action == "write_file":
        path = safe_path(data.get("path", ""))
        if not path:
            return False
        node.path = path
    elif action == "run_command":
        node.command = str(data.get("command") or "").strip()  # may be chosen at run time
    elif action == "profile":
        name = str(data.get("profile") or "").strip()
        if name not in PROFILES:
            return False
        node.profile = name
        node.path = safe_path(data.get("path", "")) or name
    node.kind, node.action = LEAF, action
    return True
