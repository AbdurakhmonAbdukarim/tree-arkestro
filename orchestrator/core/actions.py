"""Leaf actions. Each runs in fresh sessions and returns an Outcome.

write_file  - the model writes one whole file; cheap checks by file type, retried with feedback
run_command - the model proposes one command; the USER approves, edits or skips it; then it runs
answer      - the model writes text; saved to workflow/answers/<step>.md
profile     - a whole node handed to a specialised pipeline (e.g. fastapi_crud)
After a step, its summary + facts are stored on the node for later steps.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..llm import LLMBackend, estimate_tokens, parse_json_reply
from ..profiles import PROFILES
from ..profiles.fastapi_crud.contracts import extract_api
from . import prompts
from .memory import context_block, where
from .settings import Settings
from .task_tree import TaskNode, TaskTree

FENCE = {".py": "python", ".js": "javascript", ".ts": "typescript", ".tsx": "tsx",
         ".jsx": "jsx", ".java": "java", ".go": "go", ".rs": "rust", ".cs": "csharp",
         ".json": "json", ".yml": "yaml", ".yaml": "yaml", ".md": "markdown",
         ".html": "html", ".css": "css", ".sql": "sql", ".sh": "bash", ".ps1": "powershell",
         ".toml": "toml", ".xml": "xml", ".txt": "text", ".kt": "kotlin", ".php": "php"}
BLOCK = re.compile(r"```[\w+.-]*[ \t]*\r?\n(.*?)```", re.S)

DANGEROUS = [
    (r"\brm\s+-[a-z]*r", "deletes files recursively"),
    (r"\b(del|erase)\b.*(/s|-recurse)|Remove-Item.*-Recurse", "deletes files recursively"),
    (r"\bformat\s+[a-z]:", "formats a disk"),
    (r"\bgit\s+(push|reset\s+--hard|clean)", "changes git history or a remote"),
    (r"\b(shutdown|reboot|mkfs|dd\s+if=)", "affects the whole machine"),
    (r"(curl|wget|iwr|Invoke-WebRequest).*\|\s*(sh|bash|iex|python)", "runs code from the internet"),
    (r"\bsudo\b|runas", "runs with admin rights"),
    (r"(^|\s)(\.\.|[A-Za-z]:\\|/)(?!dev/null)", "touches paths outside the workspace"),
]


@dataclass
class Outcome:
    ok: bool
    summary: str = ""
    facts: list[str] = field(default_factory=list)
    error: str = ""
    skipped: bool = False
    quit: bool = False


# approver(step_title, where, command, cwd) -> ("run", cmd) | ("skip", "") | ("quit", "")
Approver = Callable[[str, str, str, Path, list[str]], tuple[str, str]]


def warnings_for(command: str) -> list[str]:
    return sorted({why for pat, why in DANGEROUS if re.search(pat, command, re.I)})


def extract_block(reply: str) -> str:
    blocks = BLOCK.findall(reply)
    if blocks:
        return max(blocks, key=len).rstrip() + "\n"
    if "```" in reply:  # cut off before the closing fence
        return reply.split("```", 1)[1].split("\n", 1)[-1].rstrip() + "\n"
    return reply.strip() + "\n"


def check_file(path: str, content: str) -> list[str]:
    if not content.strip():
        return ["the file is empty"]
    ext = Path(path).suffix.lower()
    if ext == ".py":
        try:
            ast.parse(content)
        except SyntaxError as e:
            return [f"Python SyntaxError line {e.lineno}: {e.msg}"]
    elif ext == ".json":
        try:
            json.loads(content)
        except json.JSONDecodeError as e:
            return [f"invalid JSON: {e}"]
    return []


class Actions:
    def __init__(self, llm: LLMBackend, tree: TaskTree, workspace: Path, state_dir: Path,
                 cfg: Settings, approver: Approver, log=print):
        self.llm, self.tree, self.ws, self.state_dir = llm, tree, workspace, state_dir
        self.cfg, self.approver, self.log = cfg, approver, log

    def run(self, node: TaskNode) -> Outcome:
        fn = {"write_file": self.write_file, "run_command": self.run_command,
              "answer": self.answer, "profile": self.profile}[node.action]
        return fn(node)

    def _ctx(self, node: TaskNode) -> dict:
        return {**context_block(self.tree, node, self.ws, self.cfg.context_budget),
                "where": where(self.tree, node), "goal": node.goal,
                "done_when": node.done_when or "the goal is achieved"}

    # ---------------------------------------------------------- write_file
    def write_file(self, node: TaskNode) -> Outcome:
        target = self.ws / node.path
        ext = target.suffix.lower()
        existing = ""
        if target.exists():
            old = target.read_text(encoding="utf-8", errors="replace")
            if estimate_tokens(old) < (self.cfg.num_ctx - self.cfg.max_output) // 3:
                existing = f"\nCURRENT CONTENT OF {node.path} (rewrite it completely):\n```\n{old}\n```\n"
            else:
                existing = f"\n{node.path} exists but is too large to show; write it again completely.\n"
        system = prompts.WRITE_SYSTEM.format(fence=FENCE.get(ext, ""))
        feedback, last = "", ""
        for attempt in range(self.cfg.retries + 1):
            user = prompts.WRITE_USER.format(**self._ctx(node), path=node.path,
                                             existing=existing, feedback=feedback)
            reply = self.llm.chat(system, user, max_tokens=self.cfg.max_output,
                                  tag=f"write.{node.id}").text
            content = extract_block(reply)
            problems = check_file(node.path, content)
            last = content
            if not problems:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                return self._summarize_file(node, content)
            self.log(f"    rejected: {'; '.join(problems)}")
            feedback = ("\nYOUR PREVIOUS ATTEMPT WAS REJECTED: " + "; ".join(problems) +
                        "\nFix that.\n")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(last, encoding="utf-8")  # kept so a person can look at it
        return Outcome(False, error=f"{node.path}: {'; '.join(problems)}")

    def _summarize_file(self, node: TaskNode, content: str) -> Outcome:
        if node.path.endswith(".py"):
            try:  # exact names from the code itself, no model involved
                api = extract_api(content)
            except SyntaxError:
                api = []
            return Outcome(True, summary=f"Wrote {node.path}.",
                           facts=[f"{node.path} defines: {a}" for a in api[:15]])
        s = self._summary(node, f"File {node.path}:\n{content[:3000]}")
        return Outcome(True, summary=f"Wrote {node.path}. {s.summary}", facts=s.facts)

    # ---------------------------------------------------------- run_command
    def run_command(self, node: TaskNode) -> Outcome:
        command = node.command
        if not command:
            shell = "PowerShell (Windows)" if os.name == "nt" else "bash"
            user = prompts.COMMAND_USER.format(**self._ctx(node), shell=shell)
            reply = self.llm.chat(prompts.COMMAND_SYSTEM, user, schema=prompts.COMMAND_SCHEMA,
                                  max_tokens=300, tag=f"command.{node.id}").text
            try:
                command = str(parse_json_reply(reply).get("command") or "").strip()
            except (ValueError, AttributeError):
                command = ""
            if not command:
                return Outcome(False, error="the model did not propose a command")
        decision, command = self.approver(node.title, where(self.tree, node), command,
                                          self.ws, warnings_for(command))
        if decision == "quit":
            return Outcome(False, quit=True)
        if decision == "skip":
            return Outcome(True, skipped=True, summary=f"The user did not run `{command}`.")
        node.command = command
        self.ws.mkdir(parents=True, exist_ok=True)
        try:
            r = subprocess.run(shell_argv(command), cwd=self.ws, capture_output=True,
                               timeout=self.cfg.command_timeout, encoding="utf-8",
                               errors="replace")
            out, code = (r.stdout or "") + (r.stderr or ""), r.returncode
        except subprocess.TimeoutExpired as e:
            out, code = f"timed out after {self.cfg.command_timeout}s\n{e.stdout or ''}", -1
        tail = out.strip()[-2000:]
        self.log(f"    exit {code}" + (f": {tail[-300:]}" if code else ""))
        if code != 0:
            return Outcome(False, error=f"`{command}` exited with {code}.\n{tail}")
        return Outcome(True, summary=f"Ran `{command}` (exit 0). Output: {tail[-500:] or '(none)'}")

    # ---------------------------------------------------------- answer
    def answer(self, node: TaskNode) -> Outcome:
        user = prompts.ANSWER_USER.format(**self._ctx(node))
        text = self.llm.chat(prompts.ANSWER_SYSTEM, user, max_tokens=self.cfg.max_output,
                             tag=f"answer.{node.id}").text.strip()
        if not text:
            return Outcome(False, error="empty answer")
        out = self.state_dir / "answers" / f"{node.id}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"# {node.title}\n\n{text}\n", encoding="utf-8")
        if len(text) <= 700:
            return Outcome(True, summary=text)
        s = self._summary(node, text[:4000])
        return Outcome(True, summary=s.summary, facts=s.facts)

    # ---------------------------------------------------------- profile
    def profile(self, node: TaskNode) -> Outcome:
        mod = PROFILES[node.profile]
        target = self.ws / node.path
        ok, summary, files = mod.run(self.llm, node.goal, target,
                                     self.state_dir / "profiles" / node.id,
                                     num_ctx=self.cfg.num_ctx, max_output=self.cfg.max_output,
                                     python=self.cfg.python, log=lambda m: self.log("    " + m))
        facts = [f"files under {node.path}/: " + ", ".join(files[:20])]
        return Outcome(ok, summary=summary, facts=facts, error="" if ok else summary)

    # ---------------------------------------------------------- helpers
    def _summary(self, node: TaskNode, result: str) -> Outcome:
        reply = self.llm.chat(prompts.SUMMARIZE_SYSTEM,
                              prompts.SUMMARIZE_USER.format(goal=node.goal, result=result),
                              schema=prompts.SUMMARY_SCHEMA, max_tokens=500,
                              tag=f"summary.{node.id}").text
        try:
            d = parse_json_reply(reply)
            return Outcome(True, summary=str(d.get("summary", ""))[:500],
                           facts=[str(f)[:200] for f in (d.get("facts") or [])][:12])
        except (ValueError, AttributeError):
            return Outcome(True, summary=result[:300])


def shell_argv(command: str) -> list[str]:
    """PowerShell on Windows, bash elsewhere: the same shell the model was told about."""
    if os.name == "nt":
        return ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
    return ["bash", "-lc", command]
