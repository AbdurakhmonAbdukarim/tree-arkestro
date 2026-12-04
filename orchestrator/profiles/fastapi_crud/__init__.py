"""Profile: a complete FastAPI + SQLAlchemy CRUD backend, built file by file.

The generic engine hands a whole node to this profile when the node is "build a CRUD
backend". The profile is stricter than the generic engine: the layout, dependencies and
required names come from the stack, and a generated smoke test checks the result.
"""
from __future__ import annotations

from pathlib import Path

from .contracts import Contracts
from .executor import Executor
from .planner import PlanConfig, analyze, expand_all
from .tree import Tree
from .verifier import Verifier, verify_and_fix

DESCRIPTION = ("builds a complete Python FastAPI + SQLAlchemy CRUD REST backend (models, "
               "schemas, CRUD functions, routers, tests) from a description of the data entities")


def run(llm, goal: str, target_dir: Path, state_dir: Path, *, num_ctx: int = 8192,
        max_output: int = 2048, python: str | None = None, log=print) -> tuple[bool, str, list[str]]:
    """Returns (ok, summary, written files relative to target_dir)."""
    contracts = Contracts(state_dir / "contracts.json")
    tree = Tree(state_dir / "tree.json")
    if (state_dir / "tree.json").exists():
        contracts, tree = Contracts.load(contracts.path), Tree.load(tree.path)
    else:
        fixed = analyze(llm, goal, contracts, tree, PlanConfig(), log)
        Executor(llm, contracts, tree, target_dir, num_ctx).write_fixed(fixed)
    expand_all(llm, contracts, tree, PlanConfig(), log)
    ex = Executor(llm, contracts, tree, target_dir, num_ctx, max_output=max_output, log=log)
    all_done = ex.run_all()
    ok = verify_and_fix(Verifier(contracts, tree, target_dir, python=python, log=log), ex,
                        log=log) and all_done
    ents = "; ".join(f"{e['name']}(" + ", ".join(f"{f['name']}: {f['type']}" for f in e["fields"])
                     + ")" for e in contracts.entities)
    routes = ", ".join(f"/{e['plural']}/" for e in contracts.entities)
    summary = (f"FastAPI CRUD backend in {target_dir.name}/ ({'tests pass' if ok else 'NOT passing'}). "
               f"Entities: {ents}. Endpoints: {routes} (POST, GET list, GET/PUT/DELETE by int id). "
               f"App object: app.main:app.")
    return ok, summary, sorted(contracts.files)
