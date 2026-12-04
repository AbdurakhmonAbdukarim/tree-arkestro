"""Decompose: one fresh session per node lists the concrete parts of that node.

A concrete part (one file, one command, one text, one profile) becomes a step at once
and is never planned again; only "subtask" parts are planned further, on their own turn.
So depth grows only where the work is really bigger. Replies are validated: parts that
repeat another step's work are dropped, a single vague part is re-asked as one concrete
step, at max depth the node must be one step, and if the model still cannot answer the
step is guessed from the task's own words, so planning always terminates.
"""
from __future__ import annotations

import re
from pathlib import Path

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


def strip_workspace(path: str, workspace) -> str:
    """Paths are relative to the workspace, but models copy its own location from error
    messages ("runs/a/workspace/average_grade.py"). Drop any prefix that names it."""
    p = str(path or "").strip().strip("`'\"")
    rest = _after_workspace(p, workspace)
    return p.replace("\\", "/") if rest is None else rest


def _after_workspace(path: str, workspace) -> str | None:
    """The part of path after a prefix naming the workspace, or None if there is none."""
    if workspace is None or not path:
        return None
    p = re.sub(r"/+", "/", path.replace("\\", "/"))
    parts = [x for x in Path(workspace).resolve().as_posix().split("/") if x]
    low = p.lower()
    for i in range(len(parts)):  # longest prefix first, down to just "workspace/"
        prefix = "/".join(parts[i:]).lower() + "/"
        idx = low.find(prefix)
        if idx != -1 and (idx == 0 or low[idx - 1] in "/:"):
            return p[idx + len(prefix):]
    return None


PATH_TOKEN = re.compile(r"[\w.:-]*[/\\][\w./\\:-]+")


def command_in_workspace(command: str, workspace) -> str:
    """'python runs/a/workspace/avg.py' -> 'python avg.py' (commands run in the workspace)."""
    def fix(m):
        rest = _after_workspace(m.group(0), workspace)
        return m.group(0) if rest is None else (rest or ".")
    return PATH_TOKEN.sub(fix, command) if workspace is not None else command


def profiles_text() -> str:
    lines = "\n".join(f"  {name}: {mod.DESCRIPTION}" for name, mod in PROFILES.items())
    return prompts.PROFILE_LINE.format(lines=lines) if PROFILES else ""


def matching_profile(text: str) -> str | None:
    """A profile whose matches() says this task is plainly its job (small models do not
    pick profiles reliably)."""
    for name, mod in PROFILES.items():
        if getattr(mod, "matches", None) and mod.matches(text):
            return name
    return None


def decompose(llm: LLMBackend, tree: TaskTree, node: TaskNode, workspace, cfg: Settings,
              log=print) -> None:
    """Ask for the concrete parts of this node.

    one concrete part  -> this node becomes that step
    several parts      -> a group; concrete parts become steps at once (never re-planned),
                          "subtask" parts stay unexpanded and are planned on their own turn
    """
    name = matching_profile(node.goal)
    if name:
        node.kind, node.action, node.profile, node.path = LEAF, "profile", name, "backend"
        log(f"  step  {node.id}: {describe(node)} (the task matches this profile)")
        return
    force = node.depth >= cfg.max_depth
    others = other_steps(tree, node)
    background = ""
    if node.parent:
        others_text = "\n".join(f"- {o.title}: {o.goal[:120]}" for o in others[:14])
        background = prompts.BACKGROUND.format(
            main_goal_short=" ".join(tree.root.goal.split())[:200], others=others_text or "-")
    for attempt in range(cfg.retries + 2):
        ctx = context_block(tree, node, workspace, cfg.context_budget)
        user = prompts.DECIDE_USER.format(
            **ctx, goal=node.goal, done_when=node.done_when or "the goal is achieved",
            background=background, profiles=profiles_text(),
            max_children=cfg.max_children, force=prompts.FORCE_LEAF if force else "")
        reply = llm.chat(prompts.DECIDE_SYSTEM, user, schema=prompts.DECIDE_SCHEMA,
                         max_tokens=1500, tag=f"decide.{node.id}").text
        try:
            parts = to_parts(parse_json_reply(reply), node)
        except ValueError:
            parts = None
        if not parts:
            log(f"  decide {node.id}: unusable reply (attempt {attempt + 1})")
            continue
        if len(parts) > cfg.max_children + 2:
            log(f"  decide {node.id}: {len(parts)} parts is too many (attempt {attempt + 1})")
            continue
        # Small models re-plan the whole goal inside a part ("create csv | write script |
        # run it" again under "write script"). Drop parts that repeat another step's work.
        kept = [p for p in parts if not any(similar(p["title"], o.title) for o in others)]
        if len(kept) < len(parts):
            log(f"  decide {node.id}: dropped parts that repeat other steps: "
                + " | ".join(p["title"] for p in parts if p not in kept))
        parts = kept or parts[:1]
        parts = drop_repeated_parts(parts, node, log)
        parts = add_missing_writes(parts, tree, node, workspace, log)

        if len(parts) == 1 or force:
            concrete = [p for p in parts if p["kind"] != "subtask"]
            if len(parts) == 1 and concrete and apply_part(node, concrete[0], workspace):
                log(f"  step  {node.id}: {describe(node)}")
                return
            force = True  # one vague part, or a forced node: ask for one concrete step
            continue

        node.kind = GROUP
        for p in parts:
            child = tree.add_child(node, p["title"], p["goal"], p["done_when"])
            name = matching_profile(f"{p['title']}. {p['goal']}")
            if name:
                # Seen with real qwen2.5-coder:3b: "user crud service" became one placeholder
                # file. A part that is plainly a profile's job goes to the profile, with the
                # user's own words, since the model's goal for it may be a stub.
                child.goal = f"{p['title']}: {p['goal']}\nFrom the request: {tree.root.goal}"
                child.kind, child.action, child.profile, child.path = LEAF, "profile", name, "backend"
                continue
            if p["kind"] != "subtask" and not apply_part(child, p, workspace):
                child.kind = "unexpanded"  # concrete but incomplete: plan it on its own turn
        log(f"  split {node.id} -> " + " | ".join(
            f"{tree.nodes[c].title} [{tree.nodes[c].action or 'subtask'}]" for c in node.children))
        return
    guess_leaf(node, workspace)
    log(f"  decide {node.id}: no usable plan from the model, guessed one step: {node.action}"
        + (f" {node.path}" if node.path else ""))


FILE_IN_TEXT = re.compile(
    r"[\w./-]+\.(?:py|csv|js|jsx|ts|tsx|json|md|txt|html|css|ya?ml|java|go|rs|sh|ps1|sql|toml|ini|cfg|xml)\b",
    re.I)
RUN_WORDS = re.compile(r"^\s*(run|execute|install|start|launch|test)\b", re.I)


def guess_leaf(node: TaskNode, workspace=None) -> None:
    """Last resort when the model gives no usable decision: read the task's own words."""
    if RUN_WORDS.search(node.title) or RUN_WORDS.search(node.goal):
        node.kind, node.action = LEAF, "run_command"   # the command is chosen at run time
        return
    # the goal names the file to write more precisely than the title does
    m = FILE_IN_TEXT.search(node.goal) or FILE_IN_TEXT.search(node.title)
    path = safe_path(strip_workspace(m.group(0), workspace)) if m else None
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


def drop_repeated_parts(parts: list[dict], node: TaskNode, log=print) -> list[dict]:
    """Parts of one reply that repeat an earlier part of the same reply. Seen with real
    qwen2.5-coder:3b: "Project Plan | Goals | ... | Project Plan Document". Only a part of
    the same kind whose title words all appear in the other title counts as a repeat:
    "Write avg.py" / "Run avg.py" (different kinds) and "Create User Schema" / "Create
    Lesson Schema" (different words) are both kept."""
    kept = []
    for p in parts:
        if any(p["kind"] == k["kind"] and similar(p["title"], k["title"], threshold=1.0)
               for k in kept):
            log(f"  decide {node.id}: dropped a part that repeats another part: {p['title']}")
            continue
        kept.append(p)
    return kept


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


def describe(node: TaskNode) -> str:
    return node.action + (f" {node.path}" if node.path else "") + \
        (f" `{node.command}`" if node.command else "")


def to_parts(data, node: TaskNode) -> list[dict] | None:
    """Normalise the reply to a list of parts. Also accepts the older
    {"decision": "leaf"|"split"} shape, which models sometimes fall back to."""
    if not isinstance(data, dict):
        return None
    if data.get("decision") == "leaf":
        raw = [{**data, "kind": data.get("action"), "title": node.title, "goal": node.goal,
                "done_when": node.done_when}]
    elif data.get("decision") == "split":
        raw = [{**c, "kind": "subtask"} for c in (data.get("children") or []) if isinstance(c, dict)]
    else:
        raw = data.get("parts")
    if not isinstance(raw, list):
        return None
    out, seen = [], set()
    for p in raw:
        if not isinstance(p, dict):
            continue
        kind = str(p.get("kind") or p.get("action") or "subtask").strip().lower()
        if kind not in ACTIONS:
            kind = "subtask"
        goal = " ".join(str(p.get("goal") or "").split())
        title = " ".join(str(p.get("title") or "").split())[:60] or goal[:40]
        if not goal and not title:
            continue
        if title.lower() in seen:
            continue
        seen.add(title.lower())
        out.append({"kind": kind, "title": title, "goal": (goal or title)[:1200],
                    "done_when": str(p.get("done_when") or "").strip()[:300],
                    "path": p.get("path", ""), "command": p.get("command", ""),
                    "profile": p.get("profile", "")})
    return out or None


def apply_part(node: TaskNode, part: dict, workspace=None) -> bool:
    return _apply_leaf(node, {**part, "action": part["kind"]}, workspace)


SCRIPT_IN_COMMAND = re.compile(r"[\w./\\:-]+\.(?:py|js|mjs|cjs|ts|sh|ps1|rb|php|pl)\b", re.I)


def add_missing_writes(parts: list[dict], tree: TaskTree, node: TaskNode, workspace,
                       log=print) -> list[dict]:
    """A command that runs a script no step writes always fails. Seen with qwen2.5-coder:3b:
    "create grades.csv | run python average_grade.py" with no step writing the script.
    Add the write step right before the command."""
    written = {n.path for n in tree.walk() if n.path}
    out = []
    for p in parts:
        if p["kind"] == "write_file":
            written.add(safe_path(strip_workspace(p.get("path"), workspace)) or "")
        elif p["kind"] == "run_command":
            for m in SCRIPT_IN_COMMAND.finditer(str(p.get("command") or "")):
                f = safe_path(strip_workspace(m.group(0), workspace))
                if not f or f in written or (workspace and (Path(workspace) / f).exists()):
                    continue
                written.add(f)
                log(f"  decide {node.id}: `{p['command']}` runs {f}, which no step writes; "
                    "adding a step that writes it")
                out.append({"kind": "write_file", "title": f"Write {f}"[:60],
                            "goal": (f"Write {f}, which `{p['command']}` runs. It must: "
                                     f"{p['goal']} Whole task: {node.goal}")[:1200],
                            "done_when": f"{f} exists and `{p['command']}` works",
                            "path": f, "command": "", "profile": ""})
        out.append(p)
    return out


def _apply_leaf(node: TaskNode, data: dict, workspace=None) -> bool:
    action = str(data.get("action") or "").strip().lower()
    if action not in ACTIONS:
        return False
    if action == "write_file":
        path = safe_path(strip_workspace(data.get("path", ""), workspace))
        if not path:
            return False
        node.path = path
    elif action == "run_command":
        # may be chosen at run time; it runs inside the workspace, so paths in it are relative
        node.command = command_in_workspace(str(data.get("command") or "").strip(), workspace)
    elif action == "profile":
        name = str(data.get("profile") or "").strip()
        if name not in PROFILES:
            return False
        node.profile = name
        node.path = safe_path(data.get("path", "")) or name
    node.kind, node.action = LEAF, action
    return True
