"""A scripted stand-in for Qwen, so the whole pipeline can be tested without a GPU.

It reads the same prompts the real model reads (file path, data contract) and answers
from templates. With `mistakes=True` it makes the kind of errors a small model makes,
so the retry and fix loops are exercised:
  * first crud attempt imports a name that does not exist (`Users`) -> static check;
  * the router forgets the 404 on DELETE of a missing row      -> smoke test -> fix node.
"""
from __future__ import annotations

import json
import re

ENTITIES = [
    {"name": "User", "fields": [
        {"name": "email", "type": "String", "required": True, "unique": True},
        {"name": "full_name", "type": "string", "required": True},
        {"name": "age", "type": "Long", "required": False},
    ]},
    {"name": "Lessons", "fields": [
        {"name": "title", "type": "str", "required": True},
        {"name": "duration_minutes", "type": "integer", "required": True},
        {"name": "published", "type": "boolean", "required": False},
    ]},
]

SQLA = {"int": "Integer", "str": "String", "bool": "Boolean", "float": "Float"}


def _contract(user: str) -> list[tuple[str, str, list[tuple[str, str, bool]]]]:
    """Parse 'User (table users): id: int (primary key); email: str (required, unique)'."""
    out = []
    for line in user.splitlines():
        m = re.match(r"(\w+) \(table (\w+)\): (.*)", line)
        if not m:
            continue
        fields = []
        for part in m.group(3).split("; ")[1:]:
            fm = re.match(r"(\w+): (\w+) \((required|optional)", part)
            fields.append((fm.group(1), fm.group(2), fm.group(3) == "required"))
        out.append((m.group(1), m.group(2), fields))
    return out


def _snake(name: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def model_py(N, table, fields):
    cols = "\n".join(f"    {n} = Column({SQLA[t]}, nullable={not r}"
                     f"{', unique=True' if n == 'email' else ''})" for n, t, r in fields)
    types = sorted({SQLA[t] for _, t, _ in fields} | {"Integer"})
    return (f"from sqlalchemy import Column, {', '.join(types)}\n\n"
            f"from app.database import Base\n\n\n"
            f"class {N}(Base):\n    __tablename__ = \"{table}\"\n\n"
            f"    id = Column(Integer, primary_key=True, index=True)\n{cols}\n")


def schema_py(N, fields):
    def ann(t, r):
        return t if r else f"{t} | None = None"
    create = "\n".join(f"    {n}: {ann(t, r)}" for n, t, r in fields)
    update = "\n".join(f"    {n}: {t} | None = None" for n, t, _ in fields)
    return (f"from pydantic import BaseModel, ConfigDict\n\n\n"
            f"class {N}Create(BaseModel):\n{create}\n\n\n"
            f"class {N}Update(BaseModel):\n{update}\n\n\n"
            f"class {N}Read(BaseModel):\n    model_config = ConfigDict(from_attributes=True)\n\n"
            f"    id: int\n{create}\n")


def crud_py(N, table, broken=False):
    s = _snake(N)
    model_import = f"{N}s" if broken else N
    return f'''from sqlalchemy.orm import Session

from app.models.{s} import {model_import}
from app.schemas.{s} import {N}Create, {N}Update


def create_{s}(db: Session, data: {N}Create) -> {N}:
    obj = {N}(**data.model_dump())
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj


def get_{s}(db: Session, {s}_id: int) -> {N} | None:
    return db.get({N}, {s}_id)


def list_{table}(db: Session, skip: int = 0, limit: int = 100) -> list[{N}]:
    return db.query({N}).offset(skip).limit(limit).all()


def update_{s}(db: Session, {s}_id: int, data: {N}Update) -> {N} | None:
    obj = db.get({N}, {s}_id)
    if obj is None:
        return None
    for key, value in data.model_dump(exclude_unset=True).items():
        setattr(obj, key, value)
    db.commit()
    db.refresh(obj)
    return obj


def delete_{s}(db: Session, {s}_id: int) -> bool:
    obj = db.get({N}, {s}_id)
    if obj is None:
        return False
    db.delete(obj)
    db.commit()
    return True
'''


def router_py(N, table, broken=False):
    s = _snake(N)
    delete_body = (f"    crud.delete_{s}(db, {s}_id)\n" if broken else
                   f"    if not crud.delete_{s}(db, {s}_id):\n"
                   f"        raise HTTPException(status_code=404, detail=\"{N} not found\")\n")
    return f'''from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from app.database import get_db
from app.crud import {s} as crud
from app.schemas.{s} import {N}Create, {N}Read, {N}Update

router = APIRouter(prefix="/{table}", tags=["{table}"])


@router.post("/", response_model={N}Read, status_code=201)
def create(data: {N}Create, db: Session = Depends(get_db)):
    return crud.create_{s}(db, data)


@router.get("/", response_model=list[{N}Read])
def list_all(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    return crud.list_{table}(db, skip, limit)


@router.get("/{{{s}_id}}", response_model={N}Read)
def get_one({s}_id: int, db: Session = Depends(get_db)):
    obj = crud.get_{s}(db, {s}_id)
    if obj is None:
        raise HTTPException(status_code=404, detail="{N} not found")
    return obj


@router.put("/{{{s}_id}}", response_model={N}Read)
def update({s}_id: int, data: {N}Update, db: Session = Depends(get_db)):
    obj = crud.update_{s}(db, {s}_id, data)
    if obj is None:
        raise HTTPException(status_code=404, detail="{N} not found")
    return obj


@router.delete("/{{{s}_id}}", status_code=204)
def delete({s}_id: int, db: Session = Depends(get_db)):
{delete_body}    return Response(status_code=204)
'''


def main_py(user: str):
    routers = re.findall(r"^(app\.routers\.(\w+))\s", user, re.M)
    imports = "\n".join(f"from app.routers.{m} import router as {m}_router" for _, m in routers)
    models = re.findall(r"^(app\.models\.\w+)\s", user, re.M)
    model_imports = "\n".join(f"import {m}  # noqa: F401" for m in models)
    includes = "\n".join(f"app.include_router({m}_router)" for _, m in routers)
    return (f"from fastapi import FastAPI\n\nfrom app.database import Base, engine\n"
            f"{model_imports}\n{imports}\n\n"
            f"Base.metadata.create_all(bind=engine)\n\napp = FastAPI(title=\"demo\")\n"
            f"{includes}\n")


class FakeQwen:
    def __init__(self, mistakes: bool = False):
        self.mistakes = mistakes
        self.seen: dict[str, int] = {}

    def __call__(self, tag: str, system: str, user: str) -> str:
        if tag == "analyze":
            return json.dumps({"project_name": "School API",
                               "summary": "CRUD service for users and lessons.",
                               "entities": ENTITIES, "extras": []})
        if tag.startswith("split."):
            files = re.findall(r"^- (\S+): ", user, re.M)
            groups: dict[str, list[str]] = {}
            for f in files:
                key = f.split("/")[1] if f.count("/") > 1 else "wiring"
                groups.setdefault(key, []).append(f)
            return "Here is the split:\n" + json.dumps(
                {"groups": [{"title": k, "spec": f"{k} layer", "files": v}
                            for k, v in groups.items()]})
        m = re.search(r"(?:WRITE FILE|FILE TO FIX): (\S+)", user)
        path = m.group(1)
        n = self.seen[path] = self.seen.get(path, 0) + 1
        first = n == 1 and self.mistakes
        layer = path.split("/")[1]
        ents = _contract(user)
        if path == "app/main.py":
            code = main_py(user)
        elif layer == "models":
            code = model_py(*ents[0])
        elif layer == "schemas":
            code = schema_py(ents[0][0], ents[0][2])
        elif layer == "crud":
            code = crud_py(ents[0][0], ents[0][1], broken=first)
            for fn, field in dict(re.findall(r"def (get_\w+?_by_(\w+))\(", user)).items():
                code += (f"\n\ndef {fn}(db: Session, {field}: str) -> {ents[0][0]} | None:\n"
                         f"    return db.query({ents[0][0]}).filter_by({field}={field}).first()\n")
        elif layer == "routers":
            code = router_py(ents[0][0], ents[0][1], broken=first and "user" in path)
        else:
            code = "pass\n"
        return f"```python\n{code}```"
