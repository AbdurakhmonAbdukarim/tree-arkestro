"""Command line.

  python -m orchestrator crud doctor                       check Ollama, model, test deps
  python -m orchestrator crud plan  "request" -o runs/x    analyze + split into a tree, then stop
  python -m orchestrator crud build -o runs/x              write every leaf, then verify + fix
  python -m orchestrator crud run   "request" -o runs/x    plan and build in one go
  python -m orchestrator crud status -o runs/x             print the tree
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from .contracts import Contracts
from .executor import Executor
from ...llm import LLMError, LoggingBackend, OllamaBackend
from .planner import PlanConfig, analyze, expand_all
from .tree import Tree
from .verifier import Verifier, verify_and_fix


class Workspace:
    def __init__(self, out: Path):
        self.out = out
        self.workflow = out / "workflow"
        self.project = out / "project"
        self.tree_path = self.workflow / "tree.json"
        self.contracts_path = self.workflow / "contracts.json"
        self.logs = self.workflow / "logs"

    def exists(self) -> bool:
        return self.tree_path.exists() and self.contracts_path.exists()


def make_llm(args, ws: Workspace):
    backend = OllamaBackend(model=args.model, host=args.host, num_ctx=args.num_ctx,
                            temperature=args.temperature)
    return LoggingBackend(backend, ws.logs, args.num_ctx)


def cmd_plan(args, llm=None) -> int:
    ws = Workspace(Path(args.out))
    if ws.exists() and not args.force:
        print(f"{ws.out} already has a plan. Use `build` to continue or --force to start over.")
        return 1
    llm = llm or make_llm(args, ws)
    contracts, tree = Contracts(ws.contracts_path), Tree(ws.tree_path)
    cfg = PlanConfig(max_depth=args.max_depth)
    print("1/2 analyze request -> contracts")
    fixed = analyze(llm, args.request, contracts, tree, cfg)
    ents = ", ".join(f"{e['name']}({len(e['fields'])} fields)" for e in contracts.entities)
    print(f"  entities: {ents}")
    Executor(llm, contracts, tree, ws.project, args.num_ctx).write_fixed(fixed)
    print("2/2 split into tree")
    expand_all(llm, contracts, tree, cfg)
    print()
    print(tree.render())
    print(f"\n{len(tree.leaves())} leaves. Review {ws.contracts_path} and {ws.tree_path}, "
          f"then run: python -m orchestrator crud build -o {args.out}")
    return 0


def cmd_build(args, llm=None) -> int:
    ws = Workspace(Path(args.out))
    if not ws.exists():
        print(f"No plan in {ws.out}. Run `plan` first.")
        return 1
    llm = llm or make_llm(args, ws)
    contracts, tree = Contracts.load(ws.contracts_path), Tree.load(ws.tree_path)
    if tree.unexpanded():
        print("finishing the split")
        expand_all(llm, contracts, tree, PlanConfig(max_depth=args.max_depth))
    ex = Executor(llm, contracts, tree, ws.project, args.num_ctx, max_output=args.max_output)
    t0 = time.time()
    print("execute leaves (one fresh session each)")
    all_done = ex.run_all()
    print("verify")
    ok = verify_and_fix(Verifier(contracts, tree, ws.project, python=args.python), ex,
                        max_rounds=args.fix_rounds)
    print()
    print(tree.render())
    mins = (time.time() - t0) / 60
    if ok and all_done:
        print(f"\nDONE in {mins:.1f} min. Project: {ws.project}")
        print(f"Run it: cd {ws.project} ; python -m uvicorn app.main:app --reload")
        return 0
    print(f"\nNOT FINISHED after {mins:.1f} min. Logs of every LLM call: {ws.logs}")
    return 2


def cmd_run(args) -> int:
    rc = cmd_plan(args)
    return rc if rc else cmd_build(args)


def cmd_status(args) -> int:
    ws = Workspace(Path(args.out))
    if not ws.exists():
        print(f"No plan in {ws.out}.")
        return 1
    print(Tree.load(ws.tree_path).render())
    return 0


def cmd_doctor(args) -> int:
    ok = True
    try:
        models = OllamaBackend(model=args.model, host=args.host).ping()
        print(f"[ok] Ollama at {args.host}")
        if any(m == args.model or m.startswith(args.model + ":") for m in models):
            print(f"[ok] model {args.model}")
        else:
            ok = False
            print(f"[!!] model {args.model} not pulled. Run: ollama pull {args.model}")
    except LLMError as e:
        ok = False
        print(f"[!!] {e}\n     Install Ollama and start it (`ollama serve`).")
    py = args.python or sys.executable
    r = subprocess.run([py, "-c", "import fastapi, sqlalchemy, pydantic, pytest, httpx"],
                       capture_output=True, text=True)
    if r.returncode == 0:
        print(f"[ok] test deps importable with {py}")
    else:
        ok = False
        print(f"[!!] {py} cannot import fastapi/sqlalchemy/pydantic/pytest/httpx.\n"
              f"     Run: {py} -m pip install -r requirements.txt")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="orchestrator crud", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, request=False):
        if request:
            sp.add_argument("request", help="what to build, in plain English")
        sp.add_argument("-o", "--out", default="runs/demo", help="workspace folder")
        sp.add_argument("--model", default="qwen2.5-coder:3b")
        sp.add_argument("--host", default="http://localhost:11434")
        sp.add_argument("--num-ctx", type=int, default=8192, help="context per session")
        sp.add_argument("--max-output", type=int, default=2048, help="tokens a leaf may write")
        sp.add_argument("--temperature", type=float, default=0.1)
        sp.add_argument("--max-depth", type=int, default=5)
        sp.add_argument("--fix-rounds", type=int, default=8)
        sp.add_argument("--python", default=None,
                        help="python used to import/test the generated project")
        sp.add_argument("--force", action="store_true", help="overwrite an existing plan")

    for name, fn, req in (("plan", cmd_plan, True), ("build", cmd_build, False),
                          ("run", cmd_run, True), ("status", cmd_status, False),
                          ("doctor", cmd_doctor, False)):
        sp = sub.add_parser(name)
        common(sp, request=req)
        sp.set_defaults(fn=fn)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except LLMError as e:
        print(f"\nLLM error: {e}\nRun `python -m orchestrator crud doctor`.")
        return 3
    except KeyboardInterrupt:
        print("\nStopped. State is saved; `build` continues where it stopped.")
        return 130
