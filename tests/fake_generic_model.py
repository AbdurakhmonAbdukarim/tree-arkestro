"""Scripted stand-in for Qwen for the generic engine.

Scenario "greeter": a tiny Python program built step by step, with the mistakes a small
model makes: a syntax error (retried), a wrong import that makes the run command fail
(fix + retry), and a parent check that finds missing work (a step is added).
Tags it does not know (the fastapi_crud profile's) go to the CRUD fake.
"""
from __future__ import annotations

import json
import re
import sys

from fake_crud_model import FakeQwen

PY = sys.executable
RUN = f'& "{PY}" hello.py' if sys.platform == "win32" else f'"{PY}" hello.py'

GREET_OK = 'def greet(name: str) -> str:\n    return f"Hello, {name}!"\n'
GREET_BAD = 'def greet(name: str) -> str\n    return f"Hello, {name}!"\n'
HELLO_BAD = 'from greet import greeting\n\nprint(greeting("World"))\n'
HELLO_OK = 'from greet import greet\n\nprint(greet("World"))\n'
TEST_OK = ('from greet import greet\n\n\ndef test_greet():\n'
           '    assert greet("A") == "Hello, A!"\n')


def leaf(action, **kw):
    return json.dumps({"decision": "leaf", "action": action, **kw})


def split(*children):
    return json.dumps({"decision": "split", "children": [
        {"title": t, "goal": g, "done_when": d} for t, g, d in children]})


class FakeGeneric:
    def __init__(self, scenario: str = "greeter", root_integrate_missing: bool = True):
        self.scenario = scenario
        self.crud = FakeQwen()
        self.count: dict[str, int] = {}
        self.root_integrate_missing = root_integrate_missing

    def __call__(self, tag: str, system: str, user: str) -> str:
        n = self.count[tag] = self.count.get(tag, 0) + 1
        kind, _, node = tag.partition(".")
        if kind not in ("decide", "write", "command", "answer", "summary", "integrate"):
            return self.crud(tag, system, user)
        if self.scenario == "crud":
            if kind == "decide":
                return leaf("profile", profile="fastapi_crud", path="backend")
            if kind == "integrate":
                return json.dumps({"done": True, "summary": "backend built"})
        if self.scenario == "always_split":
            if kind == "decide":  # ignores "must be one step", like a small model can
                k = sum(self.count.values())
                return split((f"part {k}a", f"part {k}a", ""), (f"part {k}b", f"part {k}b", ""))
            if kind == "answer":
                return "did it"
            if kind == "integrate":
                return json.dumps({"done": True, "summary": "ok"})
        return getattr(self, kind)(node, user, n)

    # ---------------- greeter scenario
    def decide(self, node, user, n):
        if node == "root":
            return split(
                ("code", "Write greet.py with greet(name) and hello.py that prints greet('World').", "both files exist"),
                ("explain", "Explain in two sentences how to run the program.", "text written"),
                ("run it", "Run hello.py with python.", "it prints Hello, World!"))
        if node == "code":
            return "Sure! " + split(
                ("greet module", "Write greet.py defining greet(name) -> 'Hello, <name>!'", ""),
                ("main script", "Write hello.py that imports greet and prints greet('World')", ""))
        if node == "code.greet_module":
            return leaf("write_file", path="greet.py")
        if node == "code.main_script":
            return leaf("write_file", path="./hello.py")
        if node == "explain":
            return leaf("answer")
        if node == "run_it":
            return leaf("run_command", command="")
        if node.startswith("run_it.fix"):
            return leaf("write_file", path="hello.py")
        if node == "add_a_test":
            return leaf("write_file", path="test_greet.py")
        raise AssertionError(f"unexpected decide for {node}")

    def write(self, node, user, n):
        path = re.search(r"WRITE FILE: (\S+)", user).group(1)
        if path == "greet.py":
            return f"```python\n{GREET_BAD if n == 1 else GREET_OK}```"
        if path == "hello.py":
            fixing = node.startswith("run_it.fix")
            return f"```python\n{HELLO_OK if fixing else HELLO_BAD}```"
        if path == "test_greet.py":
            return f"```python\n{TEST_OK}```"
        raise AssertionError(path)

    def command(self, node, user, n):
        return json.dumps({"command": RUN})

    def answer(self, node, user, n):
        return "Run `python hello.py`. It prints a greeting."

    def summary(self, node, user, n):
        return json.dumps({"summary": "summarized", "facts": []})

    def integrate(self, node, user, n):
        if node == "root" and n == 1 and self.root_integrate_missing:
            return json.dumps({"done": False, "summary": "no tests yet",
                               "missing": [{"title": "add a test",
                                            "goal": "Write test_greet.py testing greet()",
                                            "done_when": "test exists"}]})
        return json.dumps({"done": True, "summary": f"{node} finished",
                           "facts": [f"{node} ok"]})


