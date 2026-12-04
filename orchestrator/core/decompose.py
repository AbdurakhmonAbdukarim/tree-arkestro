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
    others = other_steps(tree, node)
    others_text = "\n".join(f"- {o.title}: {o.goal[:120]}" for o in others[:14]) \
        or "(none: this is the whole task)"
    for attempt in range(cfg.retries + 2):
        ctx = context_block(tree, node, workspace, cfg.context_budget)
        user = prompts.DECIDE_USER.format(
            **ctx, goal=node.goal, done_when=node.done_when or "the goal is achieved",
            main_goal_short=" ".join(tree.root.goal.split())[:200], others=others_text,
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
            # Small models re-plan the whole goal inside a sub-task ("create csv | write
            # script | run it" again under "write script"). Drop children that repeat work
            # another step already owns.
            kept = [c for c in children if not any(similar(c["title"], o.title) for o in others)]
            if len(kept) < len(children):
                dropped = [c["title"] for c in children if c not in kept]
                log(f"  decide {node.id}: dropped children that repeat other steps: "
                    + " | ".join(dropped))
            children = kept
            if len(children) <= 1:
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
    guess_leaf(node)
    log(f"  decide {node.id}: no usable plan from the model, guessed one step: {node.action}"
        + (f" {node.path}" if node.path else ""))


FILE_IN_TEXT = re.compile(
    r"[\w./-]+\.(?:py|csv|js|jsx|ts|tsx|json|md|txt|html|css|ya?ml|java|go|rs|sh|ps1|sql|toml|ini|cfg|xml)\b",
    re.I)
RUN_WORDS = re.compile(r"^\s*(run|execute|install|start|launch|test)\b", re.I)


def guess_leaf(node: TaskNode) -> None:
    """Last resort when the model gives no usable decision: read the task's own words."""
    if RUN_WORDS.search(node.title) or RUN_WORDS.search(node.goal):
        node.kind, node.action = LEAF, "run_command"   # the command is chosen at run time
        return
    # the goal names the file to write more precisely than the title does
    m = FILE_IN_TEXT.search(node.goal) or FILE_IN_TEXT.search(node.title)
    path = safe_path(m.group(0)) if m else None
    if path:
        node.kind, node.action, node.path = LEAF, "write_file", path
        return
    node.kind, node.action = LEAF, "answer"


STOP_WORDS = {"a", "an", "the", "to", "and", "of", "for", "in", "on", "with", "file",
              "sample", "new", "it", "that", "this", "step"}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS}


def similar(a: str, b: str, threshold: float = 0.75) -> bool:
    """Overlap of meaningful words; 'Create grades.csv' ~ 'Create sample grades.csv file'."""
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return False
    return len(wa & wb) / min(len(wa), len(wb)) >= threshold


def other_steps(tree: TaskTree, node: TaskNode) -> list[TaskNode]:
    """Steps that own work outside this node: its siblings and its ancestors' siblings."""
    out, cur = [], node
    while cur.parent:
        parent = tree.nodes[cur.parent]
        out += [tree.nodes[s] for s in parent.children if s != cur.id]
        cur = parent
    return out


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
