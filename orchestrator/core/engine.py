"""Engine: walks the tree depth-first and does one thing at a time.

  expand    - an undecided node: decompose it (fresh session)
  execute   - a leaf: run its action (fresh session(s))
  integrate - a group whose children are all done: check it against `done_when`,
              compress the subtree into one summary, add missing work if needed

A failed command becomes a group of two steps: "fix" (planned like any task) and
"retry" (the same command), at most `max_fix_rounds` times. Anything else that fails
stops the run: later steps may depend on it. State is saved after every change, so
`build` continues exactly where it stopped.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..llm import LLMBackend, parse_json_reply
from . import prompts
from .actions import Actions, Approver, Outcome
from .decompose import _valid_children, decompose
from .memory import node_result, where, workspace_listing
from .settings import Settings
from .task_tree import (COMPLETED, FAILED, GROUP, IN_PROGRESS, LEAF, PENDING, SKIPPED,
                        TaskNode, TaskTree)


@dataclass
class Paths:
    out: Path

    @property
    def workflow(self) -> Path: return self.out / "workflow"
    @property
    def workspace(self) -> Path: return self.out / "workspace"
    @property
    def tree(self) -> Path: return self.workflow / "tree.json"
    @property
    def logs(self) -> Path: return self.workflow / "logs"
    @property
    def report(self) -> Path: return self.workflow / "report.md"


class Engine:
    def __init__(self, llm: LLMBackend, paths: Paths, cfg: Settings, approver: Approver,
                 log=print):
        self.llm, self.paths, self.cfg, self.log = llm, paths, cfg, log
        self.tree = TaskTree.load(paths.tree) if paths.tree.exists() else TaskTree(paths.tree)
        self.actions = Actions(llm, self.tree, paths.workspace, paths.workflow, cfg, approver, log)

    # ------------------------------------------------------------ plan
    def new(self, request: str) -> None:
        title = " ".join(request.split())[:60]
        self.tree.add_root(title, request.strip(), "Everything the request asks for is done.")
        self.paths.workspace.mkdir(parents=True, exist_ok=True)
        self.tree.save()

    def plan(self) -> None:
        """Expand every node now, so the whole tree can be reviewed before anything runs."""
        while True:
            todo = self.tree.unexpanded()
            if not todo:
                return
            decompose(self.llm, self.tree, todo[0], self.paths.workspace, self.cfg, self.log)
            self.tree.save()

    # ------------------------------------------------------------ run
    def run(self) -> str:
        """Returns 'done', 'failed', 'stopped' (user quit) or 'limit'."""
        for _ in range(self.cfg.max_steps):
            nxt = self.tree.next_action()
            if nxt is None:
                break
            kind, node = nxt
            if kind == "expand":
                decompose(self.llm, self.tree, node, self.paths.workspace, self.cfg, self.log)
            elif kind == "execute":
                if self._execute(node) == "quit":
                    self.tree.save()
                    return "stopped"
            else:
                self._integrate(node)
            self.tree.save()
        else:
            self.log("  step limit reached")
            return "limit"
        self.write_report()
        return "done" if self.tree.root.status == COMPLETED else "failed"

    def _execute(self, node: TaskNode) -> str | None:
        self.log(f"> {where(self.tree, node)}")
        node.status = IN_PROGRESS
        node.attempts += 1
        self.tree.save()
        out: Outcome = self.actions.run(node)
        if out.quit:
            node.status = PENDING
            return "quit"
        if out.ok:
            node.status = SKIPPED if out.skipped else COMPLETED
            node.summary, node.facts, node.error = out.summary, out.facts, ""
            return None
        node.error = out.error
        if node.action == "run_command" and node.fix_round < self.cfg.max_fix_rounds:
            self._turn_into_fix(node, out.error)
        else:
            node.status = FAILED
            self.log(f"  FAILED {node.id}: {out.error[:300]}")
        return None

    def _turn_into_fix(self, node: TaskNode, error: str) -> None:
        """failed step -> group [fix (to be planned), retry (same command)]."""
        command = node.command
        self.log(f"  failed, adding fix + retry (round {node.fix_round + 1})")
        node.kind, node.status, node.role = GROUP, IN_PROGRESS, "fix_group"
        goal = prompts.FIX_GOAL.format(title=node.title, goal=node.goal,
                                       what=f"It ran: {command}", error=error[-1500:])
        fix = self.tree.add_child(node, f"fix {node.title}"[:60], goal,
                                  f"`{command}` would now succeed")
        fix.role = "fix"
        retry = self.tree.add_child(node, f"retry {node.title}"[:60], node.goal, node.done_when,
                                    kind=LEAF, action="run_command", command=command)
        retry.role, retry.fix_round = "retry", node.fix_round + 1
        node.action, node.command = "", ""

    # ------------------------------------------------------------ integrate (upward)
    def _integrate(self, node: TaskNode) -> None:
        children = [self.tree.nodes[c] for c in node.children]
        if node.role == "fix_group":  # mechanical: the retry tells the story
            retry = children[-1]
            node.status, node.summary, node.facts = COMPLETED, retry.summary, retry.facts
            return
        files = workspace_listing(self.paths.workspace)
        user = prompts.INTEGRATE_USER.format(
            main_goal=self.tree.root.goal[:600], where=where(self.tree, node), goal=node.goal,
            done_when=node.done_when or "the goal is achieved",
            results="\n".join(node_result(c, 500) for c in children),
            files="\n".join(files) or "(empty)")
        reply = self.llm.chat(prompts.INTEGRATE_SYSTEM, user, schema=prompts.INTEGRATE_SCHEMA,
                              max_tokens=1000, tag=f"integrate.{node.id}").text
        try:
            d = parse_json_reply(reply)
            assert isinstance(d, dict)
        except (ValueError, AssertionError):
            d = {"done": True, "summary": " ".join(c.summary for c in children)[:600]}
        missing = _valid_children(d.get("missing"), self.cfg) or []
        if not d.get("done", True) and missing and node.integrate_round < self.cfg.max_integrate_rounds:
            node.integrate_round += 1
            for m in missing[: self.cfg.max_children]:
                c = self.tree.add_child(node, m["title"], m["goal"], m["done_when"])
                c.role = "added"
            self.log(f"  check {node.id}: not done yet, added " +
                     " | ".join(m["title"] for m in missing[: self.cfg.max_children]))
            return
        node.status = COMPLETED
        node.summary = str(d.get("summary") or "")[:800]
        if not d.get("done", True):
            node.summary = "(not fully satisfied) " + node.summary
        # The model's facts first, then the children's exact facts it may have dropped:
        # exact names must survive the compression, or later steps start guessing.
        facts = [str(f)[:200] for f in (d.get("facts") or [])]
        for c in children:
            facts += [f for f in c.facts if f not in facts]
        node.facts = facts[:20]
        self.log(f"  done  {node.id}: {node.summary[:160]}")

    # ------------------------------------------------------------ report
    def write_report(self) -> None:
        t = self.tree
        lines = [f"# {t.root.title}", "", "## Request", "", t.root.goal, "",
                 "## Result", "", t.root.summary or "(not finished)", "",
                 "## Tree", "", "```", t.render(), "```", "", "## Steps", ""]
        for n in t.walk():
            if n.kind != LEAF:
                continue
            lines.append(f"### {where(t, n)}  [{n.status}]")
            lines.append(n.summary or n.error or "")
            if n.facts:
                lines += [f"- {f}" for f in n.facts]
            ans = self.paths.workflow / "answers" / f"{n.id}.md"
            if n.action == "answer" and ans.exists():
                body = ans.read_text(encoding="utf-8").split("\n", 2)[-1].strip()
                lines += ["", body]
            lines.append("")
        self.paths.report.write_text("\n".join(lines), encoding="utf-8")
