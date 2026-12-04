"""Stack profile: Python + FastAPI + SQLAlchemy 2 + Pydantic v2, SQLite.

The stack owns everything that should not be left to a 3B model's judgement:
the file layout, the dependency edges between files, the required names and
signatures in each file, fixed boilerplate (database.py, package __init__ files),
and a deterministic CRUD smoke test generated from the contracts.
"""
from __future__ import annotations

import ast
import re

NAME = "fastapi"

ALLOWED_IMPORT_ROOTS = {
    "fastapi", "sqlalchemy", "pydantic", "starlette", "typing", "typing_extensions",
    "datetime", "decimal", "enum", "uuid", "os", "re", "json", "math", "hashlib", "hmac",
    "secrets", "base64", "time", "logging", "dataclasses", "functools", "collections",
    "contextlib", "__future__", "jwt", "passlib", "bcrypt", "app",
}

SQLA_TYPE = {"int": "Integer", "str": "String", "bool": "Boolean", "float": "Float",
             "datetime": "DateTime", "date": "Date"}
PY_TYPE = {"int": "int", "str": "str", "bool": "bool", "float": "float",
           "datetime": "datetime", "date": "date"}

RULES = """Stack rules:
- Python 3.10+, FastAPI, SQLAlchemy 2.0, Pydantic v2. Database is SQLite.
- SQLAlchemy models: classic style, e.g. `id = Column(Integer, primary_key=True, index=True)`.
  Types: int->Integer, str->String, bool->Boolean, float->Float, datetime->DateTime, date->Date.
- Pydantic v2 only: `model_config = ConfigDict(from_attributes=True)`, `data.model_dump()`,
  `data.model_dump(exclude_unset=True)`. Never use `orm_mode`, `.dict()` or `from_orm`.
- The id of every entity is `int`. Never use UUID, str or Long for ids.
- `Optional`, `List` and other typing names come from `typing`, never from pydantic.
  Import from `pydantic`, never from `pydantic.v1`.
- Route functions get their own names (e.g. `read_user`), never the name of a CRUD
  function they call.
- Email fields are plain `str`. Never use `EmailStr` (email-validator is not installed).
- Import project code only from the modules listed under DEPENDENCIES, exactly as shown.
- Database sessions come from `from app.database import get_db` and the type is
  `from sqlalchemy.orm import Session`."""


def without_emailstr(code: str) -> str:
    """EmailStr needs the email-validator package, which is not a dependency, so the app
    fails at import time (seen with qwen2.5-coder:3b). No fix prompt can install a package:
    replace it with str."""
    if "EmailStr" not in code:
        return code
    lines = []
    for line in code.split("\n"):
        m = re.match(r"(\s*from pydantic import )(.*)$", line)
        if m and "EmailStr" in m.group(2):
            names = [n.strip() for n in m.group(2).strip("() ").split(",")]
            names = [n for n in names if n and n != "EmailStr"]
            if not names:
                continue
            line = m.group(1) + ", ".join(names)
        lines.append(line)
    return re.sub(r"\bEmailStr\b", "str", "\n".join(lines))


TYPING_NAMES = {"Optional", "List", "Dict", "Union", "Any", "Tuple", "Set", "Annotated",
                "Literal", "Sequence", "Iterable", "Callable"}


def typing_imports_fixed(code: str) -> str:
    """Small models import typing names from the wrong module ("from pydantic import
    BaseModel, Optional", seen with qwen2.5-coder:3b) and repeat it in fixes. Move them to
    `from typing import ...`."""
    moved, lines = [], []
    for line in code.split("\n"):
        m = re.match(r"(\s*)from ([\w.]+) import (.*)$", line)
        if m and m.group(2) not in ("typing", "typing_extensions", "__future__") \
                and "(" not in m.group(3):
            names = [n.strip() for n in m.group(3).split(",") if n.strip()]
            wrong = [n for n in names if n in TYPING_NAMES]
            if wrong:
                moved += [n for n in wrong if n not in moved]
                keep = [n for n in names if n not in TYPING_NAMES]
                if not keep:
                    continue
                line = f"{m.group(1)}from {m.group(2)} import {', '.join(keep)}"
        lines.append(line)
    if not moved:
        return code
    out = "\n".join(lines)
    m = re.search(r"^from typing import (.*)$", out, re.M)
    if m and "(" not in m.group(1):
        have = [n.strip() for n in m.group(1).split(",") if n.strip()]
        names = have + [n for n in moved if n not in have]
        return out[:m.start()] + "from typing import " + ", ".join(names) + out[m.end():]
    # after a leading `from __future__` line, if any, else at the top
    fut = re.search(r"^from __future__ import .*\n", out, re.M)
    at = fut.end() if fut else 0
    return out[:at] + "from typing import " + ", ".join(moved) + "\n" + out[at:]


def no_pydantic_v1(code: str) -> str:
    """`from pydantic.v1 import BaseModel`: FastAPI rejects v1 models (seen with qwen 3b)."""
    return re.sub(r"^(\s*from )pydantic\.v1( import )", r"\1pydantic\2", code, flags=re.M)


def no_shadowed_crud_names(code: str) -> str:
    """A route named like the CRUD function it calls (`async def get_user(...)` calling
    `get_user(db, user_id)`) replaces the import and calls itself. Rename the route."""
    imported = set()
    for m in re.finditer(r"^from app\.crud[\w.]* import (.+)$", code, re.M):
        imported |= {n.strip().split(" as ")[-1] for n in m.group(1).strip("() ").split(",")}
    for name in sorted(n for n in imported if n):
        code = re.sub(rf"^(\s*(?:async\s+)?def ){name}(\s*\()", rf"\g<1>{name}_endpoint\2",
                      code, flags=re.M)
    return code


KNOWN_IMPORTS = {
    **{n: "fastapi" for n in ("APIRouter", "Body", "Depends", "FastAPI", "HTTPException", "Path",
                              "Query", "Response", "status")},
    **{n: "typing" for n in ("Optional", "List", "Dict", "Any", "Union")},
    "Session": "sqlalchemy.orm",
    **{n: "pydantic" for n in ("BaseModel", "ConfigDict", "Field")},
}


def missing_imports_added(code: str) -> str:
    """Well-known names used but never imported (`Body(...)` without importing it, seen with
    qwen2.5-coder:3b on every real run): add the import."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    defined = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            defined |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    missing: dict[str, list[str]] = {}
    for name in sorted(used - defined):
        if name in KNOWN_IMPORTS:
            missing.setdefault(KNOWN_IMPORTS[name], []).append(name)
    for mod, names in missing.items():
        m = re.search(rf"^from {re.escape(mod)} import ([^()\n]+)$", code, re.M)
        if m:
            code = code[:m.end()] + ", " + ", ".join(names) + code[m.end():]
        else:
            fut = re.search(r"^from __future__ import .*\n", code, re.M)
            at = fut.end() if fut else 0
            code = code[:at] + f"from {mod} import {', '.join(names)}\n" + code[at:]
    return code


def repair_known_mistakes(code: str) -> str:
    code = no_pydantic_v1(without_emailstr(code))
    return missing_imports_added(no_shadowed_crud_names(typing_imports_fixed(code)))


# ---------------------------------------------------------------- fixed files

DATABASE_PY = '''from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

DATABASE_URL = "sqlite:///./app.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
'''

CONFTEST_PY = '''import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app

engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                       poolclass=StaticPool)
TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)


@pytest.fixture()
def client():
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
'''

REQUIREMENTS = "fastapi\nuvicorn\nsqlalchemy>=2.0\npydantic>=2.0\npytest\nhttpx\n"


# Models and schemas are pure declarations of the contract: written from it, not by the
# model. qwen2.5-coder:3b got them wrong in a new way on every real run (EmailStr,
# `from pydantic import Optional`, `pydantic.v1`, a second engine and Base in a model).

def model_py(e: dict) -> str:
    types = sorted({"Integer"} | {SQLA_TYPE[f["type"]] for f in e["fields"]})
    lines = [f"from sqlalchemy import Column, {', '.join(types)}", "",
             "from app.database import Base", "", "",
             f"class {e['name']}(Base):", f'    __tablename__ = "{e["plural"]}"', "",
             "    id = Column(Integer, primary_key=True, index=True)"]
    for f in e["fields"]:
        flags = [f"nullable={not f['required']}"] + (["unique=True", "index=True"] if f["unique"] else [])
        lines.append(f"    {f['name']} = Column({SQLA_TYPE[f['type']]}, {', '.join(flags)})")
    return "\n".join(lines) + "\n"


def main_py(entities: list[dict]) -> str:
    lines = ["from fastapi import FastAPI", "", "from app.database import Base, engine"]
    lines += [f"from app.models import {e['snake']} as _{e['snake']}_model  # noqa: F401 (registers the table)"
              for e in entities]
    lines += [f"from app.routers.{e['snake']} import router as {e['snake']}_router" for e in entities]
    lines += ["", "Base.metadata.create_all(bind=engine)", "", 'app = FastAPI(title="CRUD API")']
    lines += [f"app.include_router({e['snake']}_router)" for e in entities]
    return "\n".join(lines) + "\n"


def schema_py(e: dict) -> str:
    N, fields = e["name"], e["fields"]
    dt = sorted({f["type"] for f in fields} & {"date", "datetime"})
    head = ([f"from datetime import {', '.join(dt)}"] if dt else []) + \
        ["from typing import Optional", "", "from pydantic import BaseModel, ConfigDict", "", ""]

    def field(f, optional):
        t = PY_TYPE[f["type"]]
        return f"    {f['name']}: Optional[{t}] = None" if optional else f"    {f['name']}: {t}"

    create = [f"class {N}Create(BaseModel):"] + \
        [field(f, not f["required"]) for f in fields] + ["", ""]
    update = [f"class {N}Update(BaseModel):"] + [field(f, True) for f in fields] + ["", ""]
    read = [f"class {N}Read(BaseModel):", "    model_config = ConfigDict(from_attributes=True)",
            "", "    id: int"] + [field(f, not f["required"]) for f in fields]
    return "\n".join(head + create + update + read) + "\n"


def _sample(field: dict, n: int):
    t, name = field["type"], field["name"]
    if t == "int":
        return 10 + n
    if t == "float":
        return 1.5 + n
    if t == "bool":
        return n % 2 == 0
    if t == "datetime":
        return f"2025-01-0{n + 1}T10:00:00"
    if t == "date":
        return f"2025-01-0{n + 1}"
    if "email" in name:
        return f"user{n}@example.com"
    return f"{name}_{n}"


def smoke_test(entities: list[dict]) -> str:
    """One CRUD round-trip per entity, from the contracts alone."""
    out = ['"""Generated from contracts.json - do not edit. Checks every CRUD endpoint."""', ""]
    for e in entities:
        p, s = e["plural"], e["snake"]
        payload = {f["name"]: _sample(f, 0) for f in e["fields"]}
        second = {f["name"]: _sample(f, 1) for f in e["fields"]}
        comparable = [f["name"] for f in e["fields"] if f["type"] in ("int", "str", "bool")]
        upd = next((f for f in e["fields"] if f["type"] in ("str", "int")), None)
        upd_payload = {upd["name"]: _sample(upd, 2)} if upd else {}
        out += [
            f"def test_{s}_crud(client):",
            f"    payload = {payload!r}",
            f"    r = client.post('/{p}/', json=payload)",
            f"    assert r.status_code in (200, 201), ('POST /{p}/', r.status_code, r.text)",
            "    created = r.json()",
            "    assert isinstance(created.get('id'), int), ('id must be int', created)",
            f"    for key in {comparable!r}:",
            "        assert created[key] == payload[key], (key, created)",
            f"    r = client.post('/{p}/', json={second!r})",
            f"    assert r.status_code in (200, 201), ('second POST /{p}/', r.status_code, r.text)",
            "",
            f"    r = client.get('/{p}/')",
            f"    assert r.status_code == 200, ('GET /{p}/', r.status_code, r.text)",
            "    assert isinstance(r.json(), list) and len(r.json()) == 2, r.json()",
            "",
            f"    r = client.get(f'/{p}/{{created[\"id\"]}}')",
            f"    assert r.status_code == 200, ('GET /{p}/{{id}}', r.status_code, r.text)",
            "    assert r.json()['id'] == created['id']",
            f"    r = client.get('/{p}/999999')",
            f"    assert r.status_code == 404, ('GET missing /{p}/{{id}} must be 404', r.status_code)",
            "",
            f"    r = client.put(f'/{p}/{{created[\"id\"]}}', json={upd_payload!r})",
            f"    assert r.status_code == 200, ('PUT /{p}/{{id}}', r.status_code, r.text)",
        ]
        if upd:
            out.append(f"    assert r.json()[{upd['name']!r}] == {upd_payload[upd['name']]!r}, r.json()")
        out += [
            f"    r = client.put('/{p}/999999', json={upd_payload!r})",
            f"    assert r.status_code == 404, ('PUT missing /{p}/{{id}} must be 404', r.status_code)",
            "",
            f"    r = client.delete(f'/{p}/{{created[\"id\"]}}')",
            f"    assert r.status_code in (200, 204), ('DELETE /{p}/{{id}}', r.status_code, r.text)",
            f"    r = client.get(f'/{p}/{{created[\"id\"]}}')",
            "    assert r.status_code == 404, ('GET after DELETE must be 404', r.status_code)",
            f"    r = client.delete('/{p}/999999')",
            f"    assert r.status_code == 404, ('DELETE missing /{p}/{{id}} must be 404', r.status_code)",
            "", "",
        ]
    return "\n".join(out).rstrip() + "\n"


# ---------------------------------------------------------------- planned files

def entity_files(e: dict) -> dict[str, dict]:
    N, s, p = e["name"], e["snake"], e["plural"]
    model, schema, crud, router = (f"app/models/{s}.py", f"app/schemas/{s}.py",
                                   f"app/crud/{s}.py", f"app/routers/{s}.py")
    return {
        model: {
            "purpose": f"SQLAlchemy model for {N}, table `{p}`.",
            "requires": [f"class {N}(Base): __tablename__ = '{p}'; id = Column(Integer, primary_key=True, index=True); one Column per field"],
            "uses": ["app/database.py"], "entities": [N], "layer": "model",
        },
        schema: {
            "purpose": f"Pydantic v2 schemas for {N}.",
            "requires": [
                f"class {N}Create(BaseModel): all fields (optional fields default None)",
                f"class {N}Update(BaseModel): every field Optional, default None",
                f"class {N}Read(BaseModel): id: int + all fields; model_config = ConfigDict(from_attributes=True)",
            ],
            "uses": [], "entities": [N], "layer": "schema",
        },
        crud: {
            "purpose": f"Database functions for {N}. Plain functions, no classes.",
            "requires": [
                f"def create_{s}(db: Session, data: {N}Create) -> {N}",
                f"def get_{s}(db: Session, {s}_id: int) -> {N} | None",
                f"def list_{p}(db: Session, skip: int = 0, limit: int = 100) -> list[{N}]",
                f"def update_{s}(db: Session, {s}_id: int, data: {N}Update) -> {N} | None   # only fields that were sent",
                f"def delete_{s}(db: Session, {s}_id: int) -> bool   # False if not found",
            ] + [f"def get_{s}_by_{f['name']}(db: Session, {f['name']}: {PY_TYPE[f['type']]}) -> {N} | None"
                 for f in e["fields"] if f["unique"]],
            "uses": [model, schema], "entities": [N], "layer": "crud",
        },
        router: {
            "purpose": f"FastAPI router for {N} CRUD under /{p}.",
            "requires": [
                f'router = APIRouter(prefix="/{p}", tags=["{p}"])',
                f'POST "/" status_code=201 response_model={N}Read -> create_{s}',
                f'GET "/" response_model=list[{N}Read] -> list_{p}',
                f'GET "/{{{s}_id}}" response_model={N}Read, 404 if missing',
                f'PUT "/{{{s}_id}}" body {N}Update, response_model={N}Read, 404 if missing',
                f'DELETE "/{{{s}_id}}" status_code=204, 404 if missing',
            ] + [f'POST "/": 400 if {f["name"]} is taken - check with get_{s}_by_{f["name"]}(db, data.{f["name"]})'
                 for f in e["fields"] if f["unique"]],
            "uses": [crud, schema, "app/database.py"], "entities": [N], "layer": "router",
        },
    }


def plan_files(entities: list[dict], extras: list[dict]) -> tuple[dict[str, dict], dict[str, str]]:
    """Return (planned files the LLM will write, fixed files written verbatim)."""
    planned: dict[str, dict] = {}
    routers = [f"app/routers/{e['snake']}.py" for e in entities]

    fixed: dict[str, str] = {
        "app/__init__.py": "", "app/models/__init__.py": "", "app/schemas/__init__.py": "",
        "app/crud/__init__.py": "", "app/routers/__init__.py": "",
        "app/database.py": DATABASE_PY, "tests/__init__.py": "",
        "tests/conftest.py": CONFTEST_PY, "tests/test_crud_smoke.py": smoke_test(entities),
        "requirements.txt": REQUIREMENTS,
        # its own rootdir: otherwise pytest uses a pytest.ini found in a parent folder
        # (the orchestrator repo's own, when runs/ is inside it)
        "pytest.ini": "[pytest]\ntestpaths = tests\n",
    }
    for e in entities:
        model, schema = f"app/models/{e['snake']}.py", f"app/schemas/{e['snake']}.py"
        fixed[model], fixed[schema] = model_py(e), schema_py(e)
        planned.update({p: f for p, f in entity_files(e).items() if p not in (model, schema)})

    for x in extras:
        path = x["path"]
        if path in planned or path in fixed:
            continue
        uses = [u for u in x.get("uses", []) if u in planned or u in fixed]
        planned[path] = {"purpose": x.get("purpose", ""), "requires": x.get("requires", []),
                         "uses": uses or ["app/database.py"], "entities": [], "layer": "extra"}
        parts = path.split("/")[:-1]
        for i in range(2, len(parts) + 1):
            fixed.setdefault("/".join(parts[:i]) + "/__init__.py", "")

    if not any(planned[p]["layer"] == "extra" for p in planned):
        # nothing beyond the entity routers: main.py follows from the entities alone
        # (qwen2.5-coder:3b broke it in a real run and four fix rounds did not repair it)
        fixed["app/main.py"] = main_py(entities)
        return planned, fixed
    planned["app/main.py"] = {
        "purpose": "FastAPI application: creates `app`, creates tables, includes every router.",
        "requires": [
            "app = FastAPI(title=<project name>)",
            "Base.metadata.create_all(bind=engine) at import time",
            "app.include_router(...) for every router listed in DEPENDENCIES",
        ],
        "uses": ["app/database.py"] + routers + [f"app/models/{e['snake']}.py" for e in entities],
        "entities": [], "layer": "main",
    }
    return planned, fixed


EXTRA_PATH = re.compile(r"^app/[a-z_][a-z0-9_]*(/[a-z_][a-z0-9_]*)*\.py$")


def valid_extra_path(path: str) -> bool:
    return bool(EXTRA_PATH.match(path)) and not path.endswith("__init__.py")


def render_entities(entities: list[dict]) -> str:
    lines = []
    for e in entities:
        cols = [f"id: int (primary key)"]
        for f in e["fields"]:
            flags = ("required" if f["required"] else "optional") + (", unique" if f["unique"] else "")
            cols.append(f"{f['name']}: {f['type']} ({flags})")
        lines.append(f"{e['name']} (table {e['plural']}): " + "; ".join(cols))
    return "\n".join(lines)


def fallback_groups(files: list[str], planned: dict[str, dict]) -> list[dict]:
    """Deterministic split used when the model's split is unusable.

    Root: one group per entity (+ app wiring). Below that: one leaf per file.
    """
    by_entity: dict[str, list[str]] = {}
    for f in files:
        ents = planned.get(f, {}).get("entities") or []
        key = ents[0] if ents else "app"
        by_entity.setdefault(key, []).append(f)
    if len(by_entity) > 1:
        return [{"title": f"{k} module" if k != "app" else "app wiring",
                 "spec": f"Everything for {k}." if k != "app" else "Application wiring and extras.",
                 "files": v} for k, v in by_entity.items()]
    return [{"title": planned.get(f, {}).get("layer", "file") + " " + f.rsplit("/", 1)[-1][:-3],
             "spec": planned.get(f, {}).get("purpose", ""), "files": [f]} for f in files]
