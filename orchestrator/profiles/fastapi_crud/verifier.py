"""Verifier: real checks on the generated project, then targeted fix nodes.

Checks, cheapest first:
  1. syntax of every generated file (in-process `ast`);
  2. import of every module in a subprocess (catches wrong names between files);
  3. the generated CRUD smoke test with pytest (catches wrong behaviour).
The first failure is mapped to the file most likely at fault, and only that file is
sent to a fresh fix session. Then the checks run again.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .contracts import Contracts, module_name
from .executor import Executor
from .tree import Tree

IMPORT_SCRIPT = r"""
import importlib, json, sys, traceback
sys.path.insert(0, ".")
out = {}
for m in json.loads(sys.argv[1]):
    try:
        importlib.import_module(m)
    except BaseException:
        out[m] = traceback.format_exc(limit=8)
        for k in [k for k in sys.modules if k == m or k.startswith(m + ".")]:
            sys.modules.pop(k, None)
print("@@RESULT@@" + json.dumps(out))
"""


@dataclass
class Failure:
    stage: str          # syntax | import | test
    text: str           # error text given to the fix session
    candidates: list[str]  # files to blame, most likely first


class Verifier:
    def __init__(self, contracts: Contracts, tree: Tree, project_dir: Path,
                 python: str | None = None, log=print):
        self.contracts, self.tree, self.project_dir = contracts, tree, project_dir
        self.python = python or sys.executable
        self.log = log

    @property
    def generated(self) -> list[str]:
        return [p for p, f in self.contracts.files.items()
                if not f.get("fixed") and p.endswith(".py")]

    def check(self) -> Failure | None:
        for path in self.generated:
            src = self.project_dir / path
            if not src.exists():
                return Failure("syntax", f"{path} was never written", [path])
            try:
                ast.parse(src.read_text(encoding="utf-8"))
            except SyntaxError as e:
                return Failure("syntax", f"SyntaxError in {path} line {e.lineno}: {e.msg}", [path])

        mods = [module_name(p) for p in self.import_order()]
        r = subprocess.run([self.python, "-c", IMPORT_SCRIPT, json.dumps(mods)],
                           cwd=self.project_dir, capture_output=True, text=True, timeout=300)
        payload = r.stdout.split("@@RESULT@@")[-1].strip() if "@@RESULT@@" in r.stdout else ""
        if not payload:
            return Failure("import", (r.stderr or r.stdout)[-3000:], self.generated[:1])
        errors = json.loads(payload)
        for mod in mods:  # report the earliest module in dependency order
            if mod in errors:
                path = next(p for p in self.generated if module_name(p) == mod)
                tb = errors[mod]
                return Failure("import", f"import {mod} failed:\n{tb}",
                               self._blame_from_traceback(tb, [path]))

        r = subprocess.run([self.python, "-m", "pytest", "-x", "-q", "--tb=short",
                            "-p", "no:cacheprovider", "tests"],
                           cwd=self.project_dir, capture_output=True, text=True, timeout=600)
        if r.returncode == 0:
            return None
        out = (r.stdout + r.stderr)
        return Failure("test", _trim_pytest(out), self._blame_test(out))

    def import_order(self) -> list[str]:
        """Dependencies first, so the first failing import is the real culprit."""
        order, seen = [], set()

        def visit(p):
            if p in seen or p not in self.contracts.files:
                return
            seen.add(p)
            for u in self.contracts.files[p].get("uses", []):
                visit(u)
            if p in self.generated:
                order.append(p)
        for p in self.generated:
            visit(p)
        return order

    def _blame_from_traceback(self, text: str, default: list[str]) -> list[str]:
        frames = re.findall(r'File "([^"]+)", line \d+', text)
        hits = []
        # A module the error message itself names is the culprit, even when it is not in the
        # traceback ("...update the response model <class 'app.schemas.user.UserCreate'>",
        # raised while importing the router; seen with qwen2.5-coder:3b).
        last = next((l for l in reversed(text.strip().splitlines()) if l.strip()), "")
        for mod in re.findall(r"\bapp(?:\.\w+)+", last):
            for p in self.generated:
                if (mod == module_name(p) or mod.startswith(module_name(p) + ".")) \
                        and p not in hits:
                    hits.append(p)
        for f in reversed(frames):  # innermost frame first
            rel = _relative(f, self.project_dir)
            if rel in self.generated and rel not in hits:
                hits.append(rel)
        m = re.search(r"cannot import name '(\w+)' from '([\w.]+)'", text)
        if m:  # the importer is usually wrong, the exporter is the second suspect
            exporter = next((p for p in self.generated if module_name(p) == m.group(2)), None)
            if exporter and exporter not in hits:
                hits.append(exporter)
        return hits + [d for d in default if d not in hits]

    def _blame_test(self, out: str) -> list[str]:
        hits = self._blame_from_traceback(out, [])
        m = re.search(r"test_(\w+?)_crud", out)
        if m:
            s = m.group(1)
            for p in (f"app/routers/{s}.py", f"app/schemas/{s}.py",
                      f"app/crud/{s}.py", f"app/models/{s}.py"):
                if p in self.generated and p not in hits:
                    hits.append(p)
        if "app/main.py" not in hits:
            hits.append("app/main.py")
        return hits


def _relative(path: str, root: Path) -> str:
    p = path.replace("\\", "/")
    r = str(root.resolve()).replace("\\", "/").rstrip("/") + "/"
    if p.lower().startswith(r.lower()):
        return p[len(r):]
    m = re.search(r"(app/.+\.py)$", p)
    return m.group(1) if m else p


def _trim_pytest(out: str) -> str:
    lines = out.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith(("___", "===")) and
                  ("FAILURES" in l or "ERRORS" in l)), 0)
    body = [l for l in lines[start:] if l.strip()]
    return "\n".join(body[:60])


def verify_and_fix(verifier: Verifier, executor: Executor, max_rounds: int = 8,
                   max_fixes_per_file: int = 3, log=print) -> bool:
    fixes: dict[str, int] = {}
    last_text, last_target = None, None
    for rnd in range(1, max_rounds + 1):
        failure = verifier.check()
        if failure is None:
            log("  verify: all checks passed")
            return True
        log(f"  verify round {rnd}: {failure.stage} failure -> suspects {failure.candidates[:3]}")
        # Same error as last round: fixing that file did not help, try the next suspect.
        skip = last_target if failure.text == last_text else None
        target_path = next((c for c in failure.candidates
                            if c != skip and fixes.get(c, 0) < max_fixes_per_file), None)
        last_text, last_target = failure.text, target_path
        if target_path is None:
            log("  verify: every suspect file used its fix budget; stopping")
            return False
        owner = verifier.tree.owner_of(target_path)
        if owner is None:
            log(f"  verify: no leaf owns {target_path}; stopping")
            return False
        fixes[target_path] = fixes.get(target_path, 0) + 1
        executor.run_fix(owner, f"[{failure.stage}] {failure.text}")
    final = verifier.check()
    log("  verify: all checks passed" if final is None else "  verify: still failing")
    return final is None
