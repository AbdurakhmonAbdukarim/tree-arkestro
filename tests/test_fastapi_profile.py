import json
import sys
from pathlib import Path

import pytest

from orchestrator.profiles.fastapi_crud import cli
from orchestrator.profiles.fastapi_crud.contracts import Contracts, extract_api, normalize_entities, required_names
from orchestrator.profiles.fastapi_crud.executor import check_code
from orchestrator.llm import LoggingBackend, ScriptedBackend, parse_json_reply
from orchestrator.profiles.fastapi_crud.planner import PlanConfig, validate_split
from orchestrator.profiles.fastapi_crud.tree import COMPLETED, Tree

from fake_crud_model import FakeQwen


def args_for(out: Path, **kw):
    ns = cli.build_parser().parse_args(["run", "build a school API", "-o", str(out)])
    ns.python = sys.executable
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def run_pipeline(out: Path, mistakes: bool):
    fake = FakeQwen(mistakes=mistakes)
    backend = ScriptedBackend(fake)
    ws = cli.Workspace(out)
    llm = LoggingBackend(backend, ws.logs, 8192)
    a = args_for(out)
    assert cli.cmd_plan(a, llm=llm) == 0
    rc = cli.cmd_build(a, llm=llm)
    return rc, backend, ws


def test_full_pipeline_clean(tmp_path):
    rc, backend, ws = run_pipeline(tmp_path / "run", mistakes=False)
    assert rc == 0
    tree = Tree.load(ws.tree_path)
    leaves = tree.leaves()
    assert all(n.status == COMPLETED for n in leaves)
    assert len(leaves) == 4  # crud + router x 2 entities; main.py is written from the entities
    # one fresh session per leaf: each leaf prompt was a separate call
    assert sum(1 for tag, _ in backend.calls if tag.startswith("leaf.")) == 4
    # the tree is nested, not flat
    assert max(n.depth for n in leaves) >= 2
    # contract normalisation: Long -> int, Lessons -> Lesson
    c = Contracts.load(ws.contracts_path)
    user = c.entity("User")
    assert {f["name"]: f["type"] for f in user["fields"]}["age"] == "int"
    assert c.entity("Lesson") is not None
    # actual API was recorded after each leaf
    assert any(a.startswith("def create_user(") for a in c.files["app/crud/user.py"]["api"])
    # a unique field gets a lookup function the router can use
    assert any(a.startswith("def get_user_by_email(") for a in c.files["app/crud/user.py"]["api"])
    # models and schemas are written from the contract, and their API is known to later leaves
    for p in ("app/models/user.py", "app/schemas/user.py"):
        assert c.files[p].get("fixed")
    assert any(a.startswith("class UserCreate") for a in c.files["app/schemas/user.py"]["api"])


def test_pipeline_recovers_from_small_model_mistakes(tmp_path):
    rc, backend, ws = run_pipeline(tmp_path / "run", mistakes=True)
    assert rc == 0
    crud_calls = [u for t, u in backend.calls
                  if t.startswith("leaf.") and "WRITE FILE: app/crud/user.py" in u]
    # wrong import `Users` was caught statically and retried in a fresh session
    assert len(crud_calls) == 2
    assert "`Users` does not exist in app.models.user" in crud_calls[1]
    assert "YOUR PREVIOUS ATTEMPT" not in crud_calls[0]
    # missing 404 on DELETE was caught by the smoke test and repaired by a fix node
    fix_calls = [u for t, u in backend.calls if t.startswith("fix.")]
    assert len(fix_calls) == 1 and "FILE TO FIX: app/routers/user.py" in fix_calls[0]
    assert "DELETE missing" in fix_calls[0]
    tree = Tree.load(ws.tree_path)
    assert any(n.fix_of for n in tree.nodes.values())


def test_resume_skips_completed_leaves(tmp_path):
    out = tmp_path / "run"
    rc, backend, ws = run_pipeline(out, mistakes=False)
    assert rc == 0
    backend2 = ScriptedBackend(FakeQwen())
    assert cli.cmd_build(args_for(out), llm=LoggingBackend(backend2, ws.logs, 8192)) == 0
    assert not any(t.startswith("leaf.") for t, _ in backend2.calls)


def test_split_validation_keeps_every_file_once():
    files = ["a.py", "b.py", "c.py", "d.py"]
    cfg = PlanConfig()
    g = validate_split({"groups": [{"title": "x", "files": ["a.py", "b.py", "zzz.py"]},
                                   {"title": "y", "files": ["b.py", "c.py"]}]}, files, cfg)
    flat = [f for grp in g for f in grp["files"]]
    assert sorted(flat) == files            # d.py rescued, b.py not duplicated, zzz dropped
    assert validate_split({"groups": [{"title": "all", "files": files}]}, files, cfg) is None


def test_entity_normalisation():
    ents, warns = normalize_entities([{"name": "Users", "fields": [
        {"name": "id", "type": "UUID"}, {"name": "createdAt", "type": "timestamp"},
        {"name": "score", "type": "weird"}]}])
    e = ents[0]
    assert e["name"] == "User" and e["plural"] == "users"
    assert [f["name"] for f in e["fields"]] == ["created_at", "score"]   # model's id dropped
    assert e["fields"][0]["type"] == "datetime" and e["fields"][1]["type"] == "str"
    assert warns


def test_required_names_and_api():
    assert required_names(["def create_user(db: Session) -> User", "class User(Base): x",
                           'router = APIRouter(prefix="/u")', 'POST "/" status_code=201',
                           "make_token"]) == ["create_user", "User", "router", "make_token"]
    api = extract_api("class A(Base):\n    __tablename__ = 'as'\n    x: int\n\n"
                      "def f(a: int, b=2) -> str:\n    return ''\n\nrouter = 1\n")
    assert api == ["class A(Base): __tablename__ = 'as'; x: int",
                   "def f(a: int, b=2) -> str", "router = 1"]


def test_check_code_rejects_cross_file_drift(tmp_path):
    c = Contracts(tmp_path / "c.json")
    c.data["files"] = {
        "app/models/user.py": {"requires": ["class User(Base)"], "uses": [],
                               "api": ["class User(Base): id = Column(Integer)"]},
        "app/crud/user.py": {"requires": ["def get_user(db, user_id: int)"],
                             "uses": ["app/models/user.py"], "api": []},
    }
    bad = "from app.models.user import UserModel\nfrom app.lessons import x\nimport requests\n"
    problems = check_code(bad, "app/crud/user.py", c, ["app/models/user.py"])
    text = "\n".join(problems)
    assert "`get_user` is required" in text
    assert "`UserModel` does not exist" in text
    assert "imports `app.lessons`" in text
    assert "unknown library `requests`" in text
    good = "from app.models.user import User\n\ndef get_user(db, user_id: int):\n    return None\n"
    assert check_code(good, "app/crud/user.py", c, ["app/models/user.py"]) == []


def test_parse_json_reply_tolerates_prose():
    assert parse_json_reply('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_reply('result: {"a": [1, 2]} done') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        parse_json_reply("no json here")


def test_emailstr_is_replaced_with_str():
    """Seen with real qwen2.5-coder:3b: EmailStr needs email-validator, so the app failed
    to import and no fix prompt could repair it."""
    from orchestrator.profiles.fastapi_crud.stack import without_emailstr
    code = ("from pydantic import BaseModel, EmailStr, ConfigDict\n\n"
            "class UserCreate(BaseModel):\n    email: EmailStr\n")
    assert without_emailstr(code) == ("from pydantic import BaseModel, ConfigDict\n\n"
                                      "class UserCreate(BaseModel):\n    email: str\n")
    assert without_emailstr("from pydantic import EmailStr\nx: EmailStr\n") == "x: str\n"


def test_typing_names_imported_from_the_wrong_module_are_moved():
    """Seen with real qwen2.5-coder:3b: `from pydantic import BaseModel, Field, Optional`,
    repeated unchanged by the fix prompt."""
    from orchestrator.profiles.fastapi_crud.stack import typing_imports_fixed
    code = "from pydantic import BaseModel, Field, Optional\n\nx: Optional[int] = None\n"
    assert typing_imports_fixed(code) == (
        "from typing import Optional\nfrom pydantic import BaseModel, Field\n\n"
        "x: Optional[int] = None\n")
    code = "from typing import List\nfrom pydantic import BaseModel, Optional\n"
    assert typing_imports_fixed(code) == "from typing import List, Optional\nfrom pydantic import BaseModel\n"
    ok = "from typing import Optional\nfrom pydantic import BaseModel\n"
    assert typing_imports_fixed(ok) == ok


def test_pydantic_v1_imports_and_shadowed_crud_names_are_repaired():
    """Both seen with real qwen2.5-coder:3b in one generated backend."""
    from orchestrator.profiles.fastapi_crud.stack import repair_known_mistakes
    assert repair_known_mistakes("from pydantic.v1 import BaseModel, Field\n") == \
        "from pydantic import BaseModel, Field\n"
    router = ("from app.crud.user import create_user, get_user\n\n"
              "@router.get('/{user_id}')\n"
              "async def get_user(user_id: int, db: Session = Depends(get_db)):\n"
              "    return get_user(db, user_id)\n\n"
              "def read_users():\n    return []\n")
    fixed = repair_known_mistakes(router)
    assert "async def get_user_endpoint(user_id" in fixed
    assert "    return get_user(db, user_id)" in fixed
    assert "def read_users():" in fixed


def test_module_named_in_the_error_message_is_the_first_suspect(tmp_path):
    """FastAPI raised while importing the router, but the message named the schema."""
    from orchestrator.profiles.fastapi_crud.verifier import Verifier
    v = Verifier.__new__(Verifier)
    v.project_dir = tmp_path
    v.contracts = type("C", (), {"files": {p: {} for p in (
        "app/routers/user.py", "app/schemas/user.py", "app/main.py")}})()
    text = (f'File "{tmp_path}/app/routers/user.py", line 9, in <module>\n'
            "    from app.schemas.user import UserCreate\n"
            "fastapi.exceptions.PydanticV1NotSupportedError: pydantic.v1 models are no longer "
            "supported by FastAPI. Please update the response model "
            "<class 'app.schemas.user.UserCreate'>.\n")
    assert v._blame_from_traceback(text, [])[:2] == ["app/schemas/user.py", "app/routers/user.py"]


def test_call_with_a_keyword_the_function_does_not_take_is_rejected():
    """Seen with real qwen2.5-coder:3b: `get_user(db, email=data.email)` where get_user takes
    (db, user_id); eight fix rounds bounced between the router and the CRUD file."""
    from orchestrator.profiles.fastapi_crud.contracts import Contracts
    from orchestrator.profiles.fastapi_crud.executor import check_code
    c = Contracts(Path("unused.json"))
    c.data["files"] = {
        "app/crud/user.py": {"api": ["def get_user(db: Session, user_id: int) -> User | None",
                                     "def get_user_by_email(db: Session, email: str) -> User | None"]},
        "app/routers/user.py": {"requires": []},
    }
    code = ("from app.crud.user import get_user, get_user_by_email\n\n"
            "def create(data, db):\n"
            "    if get_user(db, email=data.email):\n        return None\n"
            "    return get_user_by_email(db, email=data.email)\n")
    problems = check_code(code, "app/routers/user.py", c, ["app/crud/user.py"])
    assert len(problems) == 1 and "`get_user(..., email=...)`: it has no parameter `email`" in problems[0]


def test_well_known_names_used_without_import_are_imported():
    """Seen with real qwen2.5-coder:3b on every run: `Body(...)` used, never imported."""
    from orchestrator.profiles.fastapi_crud.stack import missing_imports_added
    code = ("from fastapi import APIRouter, Depends\n\n"
            "def create(data: LessonCreate = Body(...), db: Session = Depends(get_db)):\n"
            "    return data\n")
    fixed = missing_imports_added(code)
    assert fixed.startswith("from sqlalchemy.orm import Session\nfrom fastapi import APIRouter, Depends, Body\n")
    ok = "from fastapi import Body\n\nx = Body(None)\n"
    assert missing_imports_added(ok) == ok
    # a local definition of the same name is not touched
    local = "def status():\n    return 1\n\nstatus()\n"
    assert missing_imports_added(local) == local
