"""Contract registry (workflow/contracts.json): the single source of truth.

Two kinds of facts live here:
  * planned  - decided before any code exists: entities, field types, the id type,
               file paths, and the names/signatures each file must define;
  * actual   - read back from the code after a leaf is written (Python `ast`),
               so dependents are shown what really exists, not what was hoped for.

A leaf session never sees the whole registry, only `slice_for(path)`.
"""
from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path
from typing import Any

# Abstract type vocabulary. Synonyms a small model tends to produce are mapped here, so
# "Long", "Integer" and "bigint" all become the same `int` before any code is written.
TYPE_SYNONYMS = {
    "int": "int", "integer": "int", "long": "int", "bigint": "int", "number": "int",
    "smallint": "int", "short": "int",
    "str": "str", "string": "str", "text": "str", "varchar": "str", "char": "str",
    "email": "str", "url": "str", "password": "str",
    "bool": "bool", "boolean": "bool",
    "float": "float", "double": "float", "decimal": "float", "real": "float",
    "money": "float", "price": "float",
    "datetime": "datetime", "timestamp": "datetime", "instant": "datetime",
    "date": "date",
}
TYPES = ("int", "str", "bool", "float", "datetime", "date")
ID_TYPE = "int"  # one id type for the whole project; never left to a session


def snake(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", name)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return s.strip("_").lower() or "x"


def pascal(name: str) -> str:
    return "".join(p.capitalize() for p in snake(name).split("_")) or "Item"


def plural(word: str) -> str:
    if word.endswith("y") and word[-2:-1] not in "aeiou":
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    return word + "s"


def normalize_type(t: Any) -> tuple[str, bool]:
    """Return (type, recognized)."""
    key = re.sub(r"[^a-z]", "", str(t).lower())
    if key in TYPE_SYNONYMS:
        return TYPE_SYNONYMS[key], True
    return "str", False


def normalize_entities(raw: list[dict]) -> tuple[list[dict], list[str]]:
    """Clean what the planner returned. Returns (entities, warnings)."""
    warnings: list[str] = []
    out: list[dict] = []
    seen: set[str] = set()
    for e in raw or []:
        name = pascal(str(e.get("name", "")).strip())
        if name.endswith("s") and not name.endswith("ss") and len(name) > 3:
            name = name[:-1]  # "Users" -> "User": entity names are singular
        if not name or name in seen:
            continue
        seen.add(name)
        fields, fseen = [], {"id"}
        for f in e.get("fields", []) or []:
            fname = snake(str(f.get("name", "")))
            if fname in fseen or not fname or fname[0].isdigit():
                continue  # `id` is added by us, with the project-wide id type
            fseen.add(fname)
            ftype, ok = normalize_type(f.get("type", "str"))
            if not ok:
                warnings.append(f"{name}.{fname}: unknown type {f.get('type')!r}, using str")
            fields.append({"name": fname, "type": ftype,
                           "required": bool(f.get("required", True)),
                           "unique": bool(f.get("unique", False))})
        if not fields:
            fields = [{"name": "name", "type": "str", "required": True, "unique": False}]
            warnings.append(f"{name}: no fields given, added `name: str`")
        out.append({"name": name, "snake": snake(name), "plural": plural(snake(name)),
                    "fields": fields})
    return out, warnings


# ---------------------------------------------------------------- actual API (ast)

def extract_api(source: str) -> list[str]:
    """One compact line per public top-level symbol, as dependents need to see it."""
    tree = ast.parse(source)
    lines: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                lines.append(_sig(node))
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            head = f"class {node.name}({bases})" if bases else f"class {node.name}"
            members = []
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    members.append(f"{item.target.id}: {ast.unparse(item.annotation)}")
                elif isinstance(item, ast.Assign) and len(item.targets) == 1 \
                        and isinstance(item.targets[0], ast.Name):
                    nm = item.targets[0].id
                    val = ast.unparse(item.value)
                    if nm in ("__tablename__", "model_config"):
                        members.append(f"{nm} = {val}")
                    elif not nm.startswith("_"):
                        members.append(f"{nm} = {val[:40]}")
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and not item.name.startswith("_"):
                    members.append(_sig(item))
            lines.append(head + (": " + "; ".join(members) if members else ""))
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and not t.id.startswith("_"):
                    lines.append(f"{t.id} = {ast.unparse(node.value)[:60]}")
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            lines.append(f"{node.target.id}: {ast.unparse(node.annotation)}")
    return lines


def _sig(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    return f"{prefix} {fn.name}({ast.unparse(fn.args)}){ret}"


def defined_names(source: str) -> set[str]:
    tree = ast.parse(source)
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def required_names(requires: list[str]) -> list[str]:
    """Names a file must define, read from its `requires` lines.

    'def create_user(...)' -> create_user, 'class User(Base): ...' -> User,
    'router = APIRouter(...)' -> router, 'create_access_token' -> itself.
    Descriptive lines such as 'POST "/" ...' are guidance only and are skipped."""
    names = []
    for line in requires:
        m = (re.match(r"\s*(?:async\s+def|def|class)\s+([A-Za-z_]\w*)", line)
             or re.match(r"\s*([A-Za-z_]\w*)\s*=(?!=)", line)
             or re.fullmatch(r"\s*([A-Za-z_]\w*)\s*(?:\(\))?\s*", line))
        if m and m.group(1) not in names:
            names.append(m.group(1))
    return names


# ---------------------------------------------------------------- registry

class Contracts:
    def __init__(self, path: Path, data: dict | None = None):
        self.path = path
        self.data = data or {"project": {}, "stack": "", "id_type": ID_TYPE,
                             "entities": [], "files": {}}

    @classmethod
    def load(cls, path: Path) -> "Contracts":
        return cls(path, json.loads(path.read_text(encoding="utf-8")))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    @property
    def files(self) -> dict[str, dict]:
        return self.data["files"]

    @property
    def entities(self) -> list[dict]:
        return self.data["entities"]

    def entity(self, name: str) -> dict | None:
        return next((e for e in self.entities if e["name"] == name), None)

    def record_actual(self, path: str, source: str) -> None:
        self.files[path]["api"] = extract_api(source)
        self.save()

    def summary(self) -> str:
        return self.data["project"].get("summary", "")

    # The slice one leaf session gets. Kept small on purpose.
    def slice_for(self, path: str) -> dict:
        f = self.files[path]
        deps = {}
        for u in f.get("uses", []):
            uf = self.files.get(u)
            if uf is None:
                continue
            deps[u] = {"module": module_name(u),
                       "api": uf.get("api") or uf.get("requires", [])}
        ents = [self.entity(n) for n in f.get("entities", [])]
        return {"path": path, "purpose": f.get("purpose", ""),
                "requires": f.get("requires", []), "deps": deps,
                "entities": [e for e in ents if e], "id_type": self.data["id_type"]}


def module_name(path: str) -> str:
    p = path[:-3] if path.endswith(".py") else path
    p = p.replace("\\", "/")
    if p.endswith("/__init__"):
        p = p[: -len("/__init__")]
    return p.replace("/", ".")
