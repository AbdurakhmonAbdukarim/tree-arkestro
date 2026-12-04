"""Command line.

  python -m orchestrator doctor                    check Ollama and the model
  python -m orchestrator plan  "request" -o runs/x  split the request into a tree, then stop
  python -m orchestrator build -o runs/x            do the steps one by one (asks before commands)
  python -m orchestrator run   "request" -o runs/x  plan, show the tree, ask, then build
  python -m orchestrator status -o runs/x           show the tree (--goals for details)
  python -m orchestrator crud ...                   the FastAPI CRUD profile on its own
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .core.engine import Engine, Paths
from .core.settings import Settings
from .core.task_tree import TaskTree
from .llm import LLMError, LoggingBackend, OllamaBackend


# ---------------------------------------------------------------- approval

def ask_user(title: str, where: str, command: str, cwd: Path, warnings: list[str]) -> tuple[str, str]:
    """Every command is shown and needs a yes. Nothing runs without one."""
    while True:
        print("\n" + "-" * 70)
        print(f" COMMAND for step: {where}")
        print(f" in folder:        {cwd}")
        print(f"\n   $ {command}\n")
        for w in warnings:
            print(f" [!] WARNING: this command {w}")
        try:
            a = input(" Run it? [y]es / [n]o, skip / [e]dit / [q]uit: ").strip().lower()
        except EOFError:
            a = "q"
        if a in ("y", "yes"):
            return "run", command
        if a in ("n", "no", "s", "skip"):
            return "skip", command
        if a in ("q", "quit"):
            return "quit", command
        if a in ("e", "edit"):
            new = input(" New command: ").strip()
            if new:
                command = new
                from .core.actions import warnings_for
                warnings = warnings_for(command)


# ---------------------------------------------------------------- commands

def settings_from(args) -> Settings:
    return Settings(num_ctx=args.num_ctx, max_output=args.max_output, max_depth=args.max_depth,
                    python=args.python)


def make_llm(args, paths: Paths):
    return LoggingBackend(OllamaBackend(model=args.model, host=args.host, num_ctx=args.num_ctx,
                                        temperature=args.temperature), paths.logs, args.num_ctx)


def cmd_plan(args, llm=None, approver=ask_user) -> int:
    paths = Paths(Path(args.out))
    if paths.tree.exists():
        if not args.force:
            print(f"{paths.out} already has a plan. `build` continues it; --force starts over.")
            return 1
        shutil.rmtree(paths.workflow)
    eng = Engine(llm or make_llm(args, paths), paths, settings_from(args), approver)
    eng.new(args.request)
    print("planning (one fresh session per node)")
    eng.plan()
    print()
    print(eng.tree.render(show_goal=args.goals))
    print(f"\n{sum(1 for n in eng.tree.walk() if n.kind == 'leaf')} steps. "
          f"Tree: {paths.tree} (you can edit it).")
    return 0


def cmd_build(args, llm=None, approver=ask_user) -> int:
    paths = Paths(Path(args.out))
    if not paths.tree.exists():
        print(f"No plan in {paths.out}. Run `plan` first.")
        return 1
    eng = Engine(llm or make_llm(args, paths), paths, settings_from(args), approver)
    result = eng.run()
    print()
    print(eng.tree.render())
    c = eng.tree.counts()
    print(f"\nsteps: " + ", ".join(f"{v} {k}" for k, v in sorted(c.items())))
    if result == "done":
        print(f"DONE. Report: {paths.report}\nWorkspace: {paths.workspace}")
        return 0
    if result == "stopped":
        print("Stopped by you. State is saved: `build` continues from the same step.")
        return 130
    for n in eng.tree.failed():
        print(f"FAILED: {n.id}\n  {n.error[:500]}")
    print(f"Report: {paths.report}. Every model call is logged in {paths.logs}")
    return 2


def cmd_run(args, llm=None, approver=ask_user) -> int:
    rc = cmd_plan(args, llm, approver)
    if rc:
        return rc
    if not args.yes:
        try:
            a = input("\nStart executing this plan? [y/N]: ").strip().lower()
        except EOFError:
            a = ""
        if a not in ("y", "yes"):
            print(f"Not started. Edit the tree if you like, then: python -m orchestrator build -o {args.out}")
            return 0
    return cmd_build(args, llm, approver)


def cmd_status(args, **_) -> int:
    paths = Paths(Path(args.out))
    if not paths.tree.exists():
        print(f"No plan in {paths.out}.")
        return 1
    t = TaskTree.load(paths.tree)
    print(t.render(show_goal=args.goals))
    print("\nsteps: " + ", ".join(f"{v} {k}" for k, v in sorted(t.counts().items())))
    return 0


def cmd_doctor(args, **_) -> int:
    try:
        models = OllamaBackend(model=args.model, host=args.host).ping()
    except LLMError as e:
        print(f"[!!] {e}\n     Install Ollama (https://ollama.com) and start it.")
        return 1
    print(f"[ok] Ollama at {args.host}")
    if not any(m == args.model or m.startswith(args.model + ":") for m in models):
        print(f"[!!] model {args.model} is not pulled. Run: ollama pull {args.model}")
        return 1
    print(f"[ok] model {args.model}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="orchestrator", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, needs_request in (("plan", cmd_plan, True), ("build", cmd_build, False),
                                    ("run", cmd_run, True), ("status", cmd_status, False),
                                    ("doctor", cmd_doctor, False)):
        sp = sub.add_parser(name)
        if needs_request:
            sp.add_argument("request", help="what you want done, in plain words")
        sp.add_argument("-o", "--out", default="runs/demo", help="run folder")
        sp.add_argument("--model", default="qwen2.5-coder:3b")
        sp.add_argument("--host", default="http://localhost:11434")
        sp.add_argument("--num-ctx", type=int, default=8192)
        sp.add_argument("--max-output", type=int, default=2048)
        sp.add_argument("--max-depth", type=int, default=5)
        sp.add_argument("--temperature", type=float, default=0.1)
        sp.add_argument("--python", default=None, help="python for profiles' tests")
        sp.add_argument("--goals", action="store_true", help="show each node's goal")
        sp.add_argument("--force", action="store_true", help="replace an existing plan")
        sp.add_argument("--yes", action="store_true",
                        help="run: start after planning without asking (commands still ask)")
        sp.set_defaults(fn=fn)
    sub.add_parser("crud", help="FastAPI CRUD profile on its own (see `crud -h`)",
                   add_help=False)
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["crud"]:
        from .profiles.fastapi_crud.cli import main as crud_main
        return crud_main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except LLMError as e:
        print(f"\nLLM error: {e}\nRun `python -m orchestrator doctor`.")
        return 3
    except KeyboardInterrupt:
        print("\nStopped. State is saved; `build` continues where it stopped.")
        return 130
