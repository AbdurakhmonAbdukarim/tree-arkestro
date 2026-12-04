"""Planner: request -> contracts + root node, then recursive splitting until every leaf owns one file.

Splitting is dynamic: a node with one file becomes a leaf at once; a node with many files
is split by the model into 2..6 groups, and each group is split again on its own turn,
each in a fresh session. Big parts of a project therefore end up deeper than small ones.
Whatever the model returns is validated; when it is unusable a deterministic split is used,
so planning always terminates.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import prompts
from .contracts import Contracts, normalize_entities, snake
from .llm import LLMBackend, parse_json_reply
from .stacks import fastapi_stack as stack
from .tree import LEAF, Node, Tree


@dataclass
class PlanConfig:
    max_depth: int = 5
    min_groups: int = 2
    max_groups: int = 6
    retries: int = 2


def analyze(llm: LLMBackend, goal: str, contracts: Contracts, tree: Tree,
            cfg: PlanConfig, log=print) -> dict[str, str]:
    """First call: natural-language goal -> entities. Then the stack fixes layout and contracts.

    Returns the fixed files (written verbatim, no LLM)."""
    data = None
    for attempt in range(cfg.retries + 1):
        res = llm.chat(prompts.ANALYZE_SYSTEM, prompts.ANALYZE_USER.format(goal=goal),
                       schema=prompts.ANALYZE_SCHEMA, max_tokens=1500, tag="analyze")
        try:
            data = parse_json_reply(res.text)
            if isinstance(data, dict) and data.get("entities"):
                break
        except ValueError:
            pass
        log(f"  analyze: unusable reply (attempt {attempt + 1})")
        data = None
    if data is None:
        raise RuntimeError("The model could not extract any entities from the request. "
                           "Name the entities and their fields explicitly in the request.")

    entities, warnings = normalize_entities(data.get("entities", []))
    for w in warnings:
        log(f"  contract: {w}")

    extras = []
    for x in data.get("extras") or []:
        path = str(x.get("path", "")).strip().replace("\\", "/")
        if not path.endswith(".py"):
            path += ".py"
        if not path.startswith("app/"):
            path = "app/" + path.lstrip("/")
        if stack.valid_extra_path(path):
            req = [str(r) for r in (x.get("requires") or [])][:8]
            extras.append({"path": path, "purpose": str(x.get("purpose", ""))[:300],
                           "requires": req})
        else:
            log(f"  contract: dropped extra module with bad path {x.get('path')!r}")

    planned, fixed = stack.plan_files(entities, extras)
    name = snake(str(data.get("project_name") or "project"))
    summary = " ".join(str(data.get("summary") or goal).split())[:400]
    contracts.data.update({
        "project": {"name": name, "goal": goal, "summary": summary},
        "stack": stack.NAME,
        "entities": entities,
        "files": {**{p: {**m, "api": []} for p, m in planned.items()},
                  **{p: {"purpose": "fixed", "fixed": True, "uses": [], "requires": [],
                         "entities": [], "api": []} for p in fixed}},
    })
    contracts.save()
    tree.nodes.clear()
    tree.add_root(name, summary, list(planned))
    tree.save()
    return fixed


def expand_all(llm: LLMBackend, contracts: Contracts, tree: Tree, cfg: PlanConfig,
               log=print) -> None:
    while True:
        todo = tree.unexpanded()
        if not todo:
            return
        expand(llm, contracts, tree, todo[0], cfg, log)
        tree.save()


def expand(llm: LLMBackend, contracts: Contracts, tree: Tree, node: Node,
           cfg: PlanConfig, log=print) -> None:
    files = contracts.files
    if len(node.files) == 1:
        path = node.files[0]
        node.kind = LEAF
        node.uses = list(files[path].get("uses", []))
        purpose = files[path].get("purpose", "")
        parent = tree.nodes[node.parent] if node.parent else None
        context = node.spec if node.spec and node.spec != purpose else (parent.spec if parent else "")
        node.spec = purpose + (f" (Part of: {context})" if context else "")
        return

    groups = None
    if node.depth < cfg.max_depth and len(node.files) > cfg.max_groups // 2:
        groups = _ask_split(llm, contracts, node, cfg, log)
    if groups is None:
        groups = stack.fallback_groups(node.files, files)
        if len(groups) < 2:  # same entity, several files: one leaf each
            groups = [{"title": f.rsplit("/", 2)[-2] + " " + f.rsplit("/", 1)[-1][:-3],
                       "spec": files[f].get("purpose", ""), "files": [f]} for f in node.files]
    node.kind = "group"
    for g in groups:
        tree.add_child(node, g["title"], g.get("spec", ""), g["files"])
    log(f"  split {node.id}: " + ", ".join(f"{g['title']}({len(g['files'])})" for g in groups))


def _ask_split(llm: LLMBackend, contracts: Contracts, node: Node, cfg: PlanConfig,
               log) -> list[dict] | None:
    listing = "\n".join(f"- {f}: {contracts.files[f].get('purpose', '')}" for f in node.files)
    user = prompts.SPLIT_USER.format(summary=contracts.summary(), title=node.title,
                                     spec=node.spec, files=listing,
                                     min_groups=cfg.min_groups,
                                     max_groups=min(cfg.max_groups, len(node.files)))
    for attempt in range(cfg.retries + 1):
        res = llm.chat(prompts.SPLIT_SYSTEM, user, schema=prompts.SPLIT_SCHEMA,
                       max_tokens=1200, tag=f"split.{node.id}")
        try:
            groups = validate_split(parse_json_reply(res.text), node.files, cfg)
        except ValueError as e:
            groups, reason = None, str(e)
        else:
            reason = "no usable groups"
        if groups:
            return groups
        log(f"  split {node.id}: rejected ({reason}), attempt {attempt + 1}")
    return None


def validate_split(data, files: list[str], cfg: PlanConfig) -> list[dict] | None:
    """Every file in exactly one group, 2..max groups, and the split must make progress."""
    if not isinstance(data, dict) or not isinstance(data.get("groups"), list):
        return None
    known, used = set(files), set()
    groups = []
    for g in data["groups"]:
        if not isinstance(g, dict):
            continue
        gf = []
        for f in g.get("files") or []:
            f = str(f).strip().replace("\\", "/")
            if f in known and f not in used:
                used.add(f)
                gf.append(f)
        if gf:
            title = " ".join(str(g.get("title") or gf[0]).split())[:60]
            groups.append({"title": title, "spec": str(g.get("spec") or "")[:300], "files": gf})
    missing = [f for f in files if f not in used]
    if missing:  # the model forgot some files: keep them, do not lose work
        groups.append({"title": "remaining", "spec": "Files not placed by the split.",
                       "files": missing})
    if len(groups) < 2 or len(groups) > cfg.max_groups + 1:
        return None
    return groups
