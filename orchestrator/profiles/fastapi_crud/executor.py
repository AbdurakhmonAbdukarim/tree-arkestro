"""Executor: one leaf = one file = one fresh LLM session.

The session sees only: the 3-sentence project summary, this file's task and required
names, the *actual* API of the files it depends on, the entities it touches, and the
stack rules. After the reply, cheap deterministic checks run before the file is accepted
(syntax, required names, allowed imports, imported names really exist). A failed check is
fed back into a new fresh session, not appended to a growing chat.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

from . import prompts
from .contracts import Contracts, defined_names, extract_api, module_name, required_names
from ...llm import LLMBackend, estimate_tokens
from . import stack
from .tree import COMPLETED, FAILED, IN_PROGRESS, Node, Tree

CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.S)
STDLIB = set(getattr(sys, "stdlib_module_names", ()))


def extract_code(reply: str) -> str:
    blocks = CODE_BLOCK.findall(reply)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    if "```" in reply:  # opened but never closed (output cut off)
        return reply.split("```", 1)[1].split("\n", 1)[-1].strip() + "\n"
    return reply.strip() + "\n"


def render_deps(sl: dict, compact: bool = False) -> str:
    if not sl["deps"]:
        return "(none - use only external libraries)"
    out = []
    for path, d in sl["deps"].items():
        api = d["api"]
        names = [n for n in (_api_name(a) for a in api) if n]
        out.append(f"{d['module']}  (from {d['module']} import {', '.join(names) or '...'})")
        if not compact:
            out += [f"    {a}" for a in api]
    return "\n".join(out)


def _api_name(api_line: str) -> str | None:
    m = re.match(r"\s*(?:async\s+def|def|class)\s+([A-Za-z_]\w*)", api_line) \
        or re.match(r"\s*([A-Za-z_]\w*)\s*[:=]", api_line)
    return m.group(1) if m else None


def build_context(contracts: Contracts, path: str) -> dict:
    sl = contracts.slice_for(path)
    return {
        "summary": contracts.summary(),
        "path": path,
        "requires": "\n".join(f"- {r}" for r in sl["requires"]) or "- (free: whatever the task needs)",
        "deps": render_deps(sl),
        "entities": stack.render_entities(sl["entities"]) or "(no entities in this file)",
        "rules": stack.RULES,
        "_slice": sl,
    }


def fit_budget(ctx: dict, template: str, budget: int, extra: dict) -> str:
    """Render the prompt; if it is too big, shrink the dependency listing first."""
    fields = {k: v for k, v in ctx.items() if not k.startswith("_")} | extra
    text = template.format(**fields)
    if estimate_tokens(text) > budget:
        fields["deps"] = render_deps(ctx["_slice"], compact=True)
        text = template.format(**fields)
    return text


# ---------------------------------------------------------------- checks

def check_code(code: str, path: str, contracts: Contracts, uses: list[str]) -> list[str]:
    """Deterministic acceptance checks. Returns a list of problems (empty = accepted)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError line {e.lineno}: {e.msg}"]
    problems = []
    have = defined_names(code)
    for name in required_names(contracts.files[path].get("requires", [])):
        if name not in have:
            problems.append(f"`{name}` is required but not defined at module level")

    allowed_modules = {module_name(u): u for u in uses}
    allowed_modules["app.database"] = "app/database.py"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [(a.name, None) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append("use absolute imports like `from app.x import y`, not relative ones")
                continue
            mods = [(node.module or "", [a.name for a in node.names])]
        else:
            continue
        for mod, names in mods:
            root = mod.split(".")[0]
            if root == "app":
                if mod not in allowed_modules and names and \
                        all(f"{mod}.{n}" in allowed_modules for n in names):
                    continue  # `from app.crud import user` imports the module app.crud.user
                if mod not in allowed_modules:
                    ok = ", ".join(sorted(allowed_modules))
                    problems.append(f"imports `{mod}`, which is not a dependency of this file "
                                    f"(allowed project modules: {ok})")
                    continue
                dep = contracts.files.get(allowed_modules[mod], {})
                if dep.get("api") and names:
                    exported = {n for n in (_api_name(a) for a in dep["api"]) if n}
                    for n in names:
                        if n != "*" and n not in exported:
                            problems.append(f"`{n}` does not exist in {mod} "
                                            f"(it defines: {', '.join(sorted(exported))})")
            elif root not in stack.ALLOWED_IMPORT_ROOTS and root not in STDLIB:
                problems.append(f"imports unknown library `{root}`")
    return problems


# ---------------------------------------------------------------- run one leaf

class Executor:
    def __init__(self, llm: LLMBackend, contracts: Contracts, tree: Tree, project_dir: Path,
                 num_ctx: int, max_output: int = 2048, retries: int = 2, log=print):
        self.llm, self.contracts, self.tree = llm, contracts, tree
        self.project_dir, self.retries, self.log = project_dir, retries, log
        self.max_output = max_output
        self.budget = num_ctx - max_output

    def write_fixed(self, fixed: dict[str, str]) -> None:
        for path, content in fixed.items():
            self._write(path, content)
            if path.endswith(".py") and content.strip() and path in self.contracts.files:
                self.contracts.files[path]["api"] = extract_api(content)
        self.contracts.save()

    def done_files(self) -> set[str]:
        done = {p for p, f in self.contracts.files.items() if f.get("fixed")}
        done |= {n.files[0] for n in self.tree.leaves() if n.status == COMPLETED}
        return done

    def run_all(self) -> bool:
        """Execute ready leaves until none is left. Returns True if every leaf completed."""
        while True:
            ready = self.tree.ready_leaves(self.done_files())
            if not ready:
                break
            self.run_leaf(ready[0])
        pending = [n for n in self.tree.leaves() if n.status != COMPLETED]
        for n in pending:
            blocked = [u for u in n.uses if u not in self.done_files()]
            self.log(f"  not done: {n.id} ({n.status})" +
                     (f", waiting for {', '.join(blocked)}" if blocked else ""))
        return not pending

    def run_leaf(self, node: Node) -> None:
        path = node.files[0]
        node.status = IN_PROGRESS
        self.tree.save()
        ctx = build_context(self.contracts, path)
        task = node.spec or self.contracts.files[path].get("purpose", "")
        feedback, best = "", None
        for attempt in range(self.retries + 1):
            node.attempts += 1
            user = fit_budget(ctx, prompts.LEAF_USER, self.budget,
                              {"task": task, "feedback": feedback})
            reply = self.llm.chat(prompts.LEAF_SYSTEM, user, max_tokens=self.max_output,
                                  tag=f"leaf.{node.id}").text
            code = extract_code(reply)
            problems = check_code(code, path, self.contracts, node.uses)
            if not problems:
                self._accept(node, path, code)
                self.log(f"  [x] {path}" + (f"  (attempt {attempt + 1})" if attempt else ""))
                return
            self.log(f"  [ ] {path}: " + "; ".join(problems)[:300])
            if best is None or not problems[0].startswith("SyntaxError"):
                best = (code, problems)
            feedback = ("\nYOUR PREVIOUS ATTEMPT WAS REJECTED:\n" +
                        "\n".join(f"- {p}" for p in problems) +
                        "\nAvoid these mistakes.\n")
        code, problems = best
        if not problems[0].startswith("SyntaxError"):
            # Parses, but a check failed: keep it and let the verifier's fix loop see the
            # real runtime error, which is often more precise than our static check.
            node.error = "; ".join(problems)
            self._accept(node, path, code)
            self.log(f"  [~] {path}: accepted with warnings, verifier will check it")
        else:
            node.status, node.error = FAILED, "; ".join(problems)
            self._write(path, code)
            self.tree.save()
            self.log(f"  [!] {path}: failed after {self.retries + 1} attempts")

    def run_fix(self, target: Node, error: str) -> bool:
        """A fix node: fresh session with the broken file + the error + its contract slice."""
        path = target.files[0]
        fix = self.tree.add_child(self.tree.nodes[target.parent], f"fix {path.rsplit('/', 1)[-1]}",
                                  error[:200], [path], kind="leaf", fix_of=target.id)
        fix.uses = list(target.uses)
        fix.status = IN_PROGRESS
        self.tree.save()
        ctx = build_context(self.contracts, path)
        current = (self.project_dir / path).read_text(encoding="utf-8") \
            if (self.project_dir / path).exists() else ""
        user = fit_budget(ctx, prompts.FIX_USER, self.budget - estimate_tokens(current),
                          {"task": target.spec, "code": current, "error": error[:2500]})
        reply = self.llm.chat(prompts.LEAF_SYSTEM, user, max_tokens=self.max_output,
                              tag=f"fix.{target.id}").text
        code = extract_code(reply)
        problems = check_code(code, path, self.contracts, target.uses)
        fix.attempts = 1
        if problems and problems[0].startswith("SyntaxError"):
            fix.status, fix.error = FAILED, problems[0]
            self.tree.save()
            self.log(f"  fix {path}: rejected ({problems[0]})")
            return False
        self._write(path, code)
        self.contracts.record_actual(path, code)
        fix.status = COMPLETED
        fix.error = "; ".join(problems)
        self.tree.save()
        self.log(f"  fix {path}: applied")
        return True

    def _accept(self, node: Node, path: str, code: str) -> None:
        if path.endswith(".py"):
            code = stack.repair_known_mistakes(code)
        self._write(path, code)
        self.contracts.files[path]["api"] = extract_api(code)
        self.contracts.save()
        node.status = COMPLETED
        self.tree.save()

    def _write(self, path: str, content: str) -> None:
        target = self.project_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.endswith(".py"):
            content = stack.repair_known_mistakes(content)
        target.write_text(content, encoding="utf-8")
