import json
import sys
from pathlib import Path

from orchestrator import cli
from orchestrator.core.engine import Paths
from orchestrator.core.actions import warnings_for
from orchestrator.core.task_tree import COMPLETED, SKIPPED, TaskTree
from orchestrator.llm import LoggingBackend, ScriptedBackend

from fake_generic_model import FakeGeneric


class Approver:
    def __init__(self, answers=None):
        self.answers = list(answers or [])
        self.seen = []

    def __call__(self, title, where, command, cwd, warnings):
        self.seen.append(command)
        a = self.answers.pop(0) if self.answers else "run"
        return a, command


def args_for(out: Path, request="Make a greeter program", **kw):
    ns = cli.build_parser().parse_args(["run", request, "-o", str(out), "--yes"])
    ns.python = sys.executable
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def make(out: Path, fake):
    backend = ScriptedBackend(fake)
    return backend, LoggingBackend(backend, Paths(out).logs, 8192)


def test_greeter_step_by_step_with_fixes(tmp_path):
    out = tmp_path / "run"
    backend, llm = make(out, FakeGeneric())
    approver = Approver()
    assert cli.cmd_run(args_for(out), llm=llm, approver=approver) == 0

    tree = TaskTree.load(Paths(out).tree)
    ws = Paths(out).workspace
    tags = [t for t, _ in backend.calls]

    # nested tree: root > code > (greet module, main script)
    assert tree.nodes["code"].children == ["code.greet_module", "code.main_script"]
    assert tree.nodes["code.main_script"].path == "hello.py"       # "./hello.py" normalised
    # syntax error was rejected and retried with the error in a fresh prompt
    writes = [u for t, u in backend.calls if t == "write.code.greet_module"]
    assert len(writes) == 2 and "SyntaxError" in writes[1]
    assert (ws / "greet.py").read_text() .startswith("def greet(name: str) -> str:")
    # later steps saw exact names from earlier ones (memory slice)
    main_prompt = next(u for t, u in backend.calls if t == "write.code.main_script")
    assert "greet.py defines: def greet(name: str) -> str" in main_prompt
    # the run failed (wrong import) -> fix + retry, retry approved and passed
    run_it = tree.nodes["run_it"]
    assert run_it.role == "fix_group" and len(run_it.children) == 2
    fix_goal = tree.nodes[run_it.children[0]].goal
    assert "cannot import name 'greeting'" in fix_goal
    assert (ws / "hello.py").read_text() == "from greet import greet\n\nprint(greet(\"World\"))\n"
    retry = tree.nodes[run_it.children[1]]
    assert retry.status == COMPLETED and "Hello, World!" in retry.summary
    assert len(approver.seen) == 2                                 # every command was asked
    # root check found missing work, a step was added and done
    assert tree.nodes["add_a_test"].role == "added"
    assert (ws / "test_greet.py").exists()
    assert tree.root.status == COMPLETED
    assert tags.count("integrate.root") == 2
    report = Paths(out).report.read_text(encoding="utf-8")
    assert "Run `python hello.py`" in report
    # every call was a fresh session: logs exist, one per call
    assert len(list(Paths(out).logs.glob("*.json"))) == len(backend.calls)


def test_skip_and_quit_then_resume(tmp_path):
    out = tmp_path / "run"
    _, llm = make(out, FakeGeneric(root_integrate_missing=False))
    a = args_for(out)
    assert cli.cmd_plan(a, llm=llm) == 0
    # user quits at the first command: nothing runs, state is saved
    assert cli.cmd_build(a, llm=llm, approver=Approver(["quit"])) == 130
    t = TaskTree.load(Paths(out).tree)
    assert t.nodes["code.greet_module"].status == COMPLETED
    assert t.nodes["run_it"].status == "pending"
    # resume: user skips the command; the run finishes without running it
    backend2, llm2 = make(out, FakeGeneric(root_integrate_missing=False))
    assert cli.cmd_build(a, llm=llm2, approver=Approver(["skip"])) == 0
    t = TaskTree.load(Paths(out).tree)
    assert t.nodes["run_it"].status == SKIPPED
    assert not any(tag.startswith("write.code") for tag, _ in backend2.calls)  # not redone


def test_dynamic_depth_is_bounded(tmp_path):
    out = tmp_path / "run"
    _, llm = make(out, FakeGeneric("always_split"))
    a = args_for(out, max_depth=3)
    assert cli.cmd_run(a, llm=llm, approver=Approver()) == 0
    t = TaskTree.load(Paths(out).tree)
    assert max(n.depth for n in t.walk()) == 3
    assert len([n for n in t.walk() if n.kind == "leaf"]) == 8      # 2 x 2 x 2


def test_profile_handles_crud_node(tmp_path):
    out = tmp_path / "run"
    _, llm = make(out, FakeGeneric("crud"))
    assert cli.cmd_run(args_for(out, request="CRUD API for users and lessons"),
                       llm=llm, approver=Approver()) == 0
    t = TaskTree.load(Paths(out).tree)
    assert t.root.action == "profile" and t.root.status == COMPLETED
    assert "tests pass" in t.root.summary
    assert (Paths(out).workspace / "backend" / "app" / "main.py").exists()


def test_children_repeating_other_steps_are_dropped(tmp_path):
    """Seen with real qwen2.5-coder:3b: every sub-task was re-split into the whole goal."""
    def replan_everything(tag, system, user):
        if tag.startswith("decide.root"):
            return json.dumps({"decision": "split", "children": [
                {"title": "Create sample grades.csv file", "goal": "create grades.csv"},
                {"title": "Write Python script to read grades.csv", "goal": "write avg.py"},
                {"title": "Run the Python script", "goal": "run avg.py"}]})
        if tag.startswith("decide.") and "TASK:\nwrite avg.py" in user:
            if "OTHER PARTS ALREADY DO THIS" in user and "Run the Python script" in user:
                return json.dumps({"decision": "split", "children": [
                    {"title": "Create grades.csv", "goal": "create grades.csv"},
                    {"title": "Write Python script", "goal": "write avg.py"},
                    {"title": "Run Python script", "goal": "run avg.py"}]})
            return json.dumps({"decision": "leaf", "action": "write_file", "path": "avg.py"})
        if tag.startswith("decide.") and "run avg.py" in user.split("Done when")[0]:
            return json.dumps({"decision": "leaf", "action": "run_command", "command": "x"})
        if tag.startswith("decide."):
            return json.dumps({"decision": "leaf", "action": "write_file", "path": "grades.csv"})
        raise AssertionError(tag)

    out = tmp_path / "run"
    llm = LoggingBackend(ScriptedBackend(replan_everything), Paths(out).logs, 8192)
    assert cli.cmd_plan(args_for(out), llm=llm) == 0
    t = TaskTree.load(Paths(out).tree)
    leaves = [n for n in t.walk() if n.kind == "leaf"]
    assert len(leaves) == 3 and max(n.depth for n in t.walk()) == 1
    assert t.nodes["write_python_script_to_read_grades_csv"[:32]].path == "avg.py"


def test_concrete_parts_become_steps_without_more_planning(tmp_path):
    """Concrete parts are steps at once; only 'subtask' parts get another planning call."""
    calls = []

    def parts_model(tag, system, user):
        calls.append(tag)
        if tag == "decide.root":
            return json.dumps({"parts": [
                {"kind": "write_file", "title": "Create grades.csv", "goal": "Sample data", "path": "grades.csv"},
                {"kind": "write_file", "title": "Write average.py", "goal": "Read grades.csv", "path": "average.py"},
                {"kind": "run_command", "title": "Run it", "goal": "Run average.py", "command": "python average.py"},
                {"kind": "subtask", "title": "Docs", "goal": "README and usage notes"}]})
        if tag == "decide.docs":
            assert "OTHER PARTS ALREADY DO THIS" in user and "Create grades.csv" in user
            return json.dumps({"parts": [
                {"kind": "write_file", "title": "README", "goal": "Usage", "path": "README.md"},
                {"kind": "answer", "title": "Usage notes", "goal": "Explain options"}]})
        raise AssertionError(tag)

    out = tmp_path / "run"
    llm = LoggingBackend(ScriptedBackend(parts_model), Paths(out).logs, 8192)
    assert cli.cmd_plan(args_for(out), llm=llm) == 0
    assert calls == ["decide.root", "decide.docs"]   # concrete parts were not re-planned
    t = TaskTree.load(Paths(out).tree)
    assert [t.nodes[c].action for c in t.root.children] == [
        "write_file", "write_file", "run_command", ""]
    assert [t.nodes[c].action for c in t.nodes["docs"].children] == ["write_file", "answer"]
    assert t.nodes["docs"].children and t.nodes[t.nodes["docs"].children[0]].path == "README.md"


def test_dangerous_command_warnings():
    assert "deletes files recursively" in warnings_for("rm -rf build")
    assert "deletes files recursively" in warnings_for("Remove-Item dist -Recurse -Force")
    assert "changes git history or a remote" in warnings_for("git push origin main")
    assert warnings_for("npm install") == []


def test_script_that_a_command_runs_gets_a_write_step(tmp_path):
    """Seen with real qwen2.5-coder:3b: 'create grades.csv | run python average_grade.py'
    with no step that writes average_grade.py, so the run could never succeed."""
    def model(tag, system, user):
        assert tag == "decide.root"
        return json.dumps({"parts": [
            {"kind": "write_file", "title": "Create grades.csv", "goal": "Sample data", "path": "grades.csv"},
            {"kind": "run_command", "title": "Run the Python script", "goal": "Print the average",
             "command": "python average_grade.py"}]})

    out = tmp_path / "run"
    llm = LoggingBackend(ScriptedBackend(model), Paths(out).logs, 8192)
    assert cli.cmd_plan(args_for(out), llm=llm) == 0
    t = TaskTree.load(Paths(out).tree)
    steps = [(t.nodes[c].action, t.nodes[c].path or t.nodes[c].command) for c in t.root.children]
    assert steps == [("write_file", "grades.csv"), ("write_file", "average_grade.py"),
                     ("run_command", "python average_grade.py")]


def test_paths_that_name_the_workspace_are_made_relative(tmp_path):
    """Seen with real qwen2.5-coder:3b: a fix step copied the workspace location from the
    error message and wrote runs/a/workspace/average_grade.py inside the workspace."""
    from orchestrator.core.decompose import safe_path, strip_workspace
    ws = tmp_path / "runs" / "a" / "workspace"
    assert strip_workspace("runs/a/workspace/average_grade.py", ws) == "average_grade.py"
    assert strip_workspace(r"runs\a\workspace\src\x.py", ws) == "src/x.py"
    # error messages show Windows paths with doubled backslashes
    assert strip_workspace(str(ws.resolve()).replace("\\", "\\\\") + r"\\avg.py", ws) == "avg.py"
    assert strip_workspace("workspace/avg.py", ws) == "avg.py"
    assert strip_workspace("src/app.py", ws) == "src/app.py"
    assert safe_path(strip_workspace(str(ws.resolve()) + "/avg.py", ws)) == "avg.py"
    # the same mistake inside commands, which run in the workspace
    from orchestrator.core.decompose import command_in_workspace
    assert command_in_workspace("python runs/a/workspace/average_grade.py", ws) == \
        "python average_grade.py"
    assert command_in_workspace(r"python runs\a\workspace\src\x.py --in data/g.csv", ws) == \
        "python src/x.py --in data/g.csv"
    assert command_in_workspace("curl https://example.com/a/b", ws) == "curl https://example.com/a/b"


def test_plain_crud_api_goes_to_the_profile_without_asking(tmp_path):
    """Seen with real qwen2.5-coder:3b: it hand-planned six loose files (no app, no routes)
    instead of choosing the fastapi_crud profile."""
    def model(tag, system, user):
        raise AssertionError("no planning call expected: " + tag)

    out = tmp_path / "run"
    llm = LoggingBackend(ScriptedBackend(model), Paths(out).logs, 8192)
    req = "CRUD REST API for User (email unique, full_name) and Lesson (title, published)"
    assert cli.cmd_plan(args_for(out, request=req), llm=llm) == 0
    t = TaskTree.load(Paths(out).tree)
    assert (t.root.action, t.root.profile) == ("profile", "fastapi_crud")


def test_parts_repeating_another_part_of_the_same_reply_are_dropped(tmp_path):
    """Seen with real qwen2.5-coder:3b: 'Project Plan | Goals | Main Features | 4-Week
    Timeline | Summary | Project Plan Document' - the last one repeats the first."""
    def model(tag, system, user):
        assert tag == "decide.root"
        return json.dumps({"parts": [
            {"kind": "write_file", "title": "Project Plan", "goal": "plan", "path": "project_plan.md"},
            {"kind": "write_file", "title": "Create User Schema", "goal": "x", "path": "user.py"},
            {"kind": "write_file", "title": "Create Lesson Schema", "goal": "x", "path": "lesson.py"},
            {"kind": "write_file", "title": "Write average_grade.py", "goal": "x", "path": "average_grade.py"},
            {"kind": "run_command", "title": "Run average_grade.py", "goal": "x",
             "command": "python average_grade.py"},
            {"kind": "write_file", "title": "Project Plan Document", "goal": "plan again",
             "path": "project_plan_document.md"}]})

    out = tmp_path / "run"
    llm = LoggingBackend(ScriptedBackend(model), Paths(out).logs, 8192)
    assert cli.cmd_plan(args_for(out), llm=llm) == 0
    t = TaskTree.load(Paths(out).tree)
    assert [t.nodes[c].title for c in t.root.children] == [
        "Project Plan", "Create User Schema", "Create Lesson Schema",
        "Write average_grade.py", "Run average_grade.py"]


def test_a_part_that_is_a_profile_job_goes_to_the_profile(tmp_path):
    """Seen with real qwen2.5-coder:3b for 'write a hello world, then a user crud service':
    the CRUD service became one placeholder file. The root itself (two jobs) must not go
    to the profile; the CRUD part must."""
    from orchestrator.profiles.fastapi_crud import matches
    assert not matches("write a hello world, then a user crud service")
    assert matches("user crud service")

    def model(tag, system, user):
        assert tag == "decide.root"
        return json.dumps({"parts": [
            {"kind": "write_file", "title": "Create a new Python file for the hello world",
             "goal": "print('Hello, World!')", "path": "src/hello_world.py"},
            {"kind": "write_file", "title": "Create a new Python file for the user CRUD service",
             "goal": "# Placeholder for user CRUD", "path": "src/user_crud.py"}]})

    out = tmp_path / "run"
    llm = LoggingBackend(ScriptedBackend(model), Paths(out).logs, 8192)
    req = "write a hello world, then a user crud service"
    assert cli.cmd_plan(args_for(out, request=req), llm=llm) == 0
    t = TaskTree.load(Paths(out).tree)
    hello, crud = (t.nodes[c] for c in t.root.children)
    assert (hello.action, hello.path) == ("write_file", "src/hello_world.py")
    assert (crud.action, crud.profile) == ("profile", "fastapi_crud")
    assert req in crud.goal
