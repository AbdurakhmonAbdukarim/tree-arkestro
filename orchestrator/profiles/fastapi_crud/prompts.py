"""Prompt templates. Short and literal on purpose: they are read by a 3B-7B model."""

ANALYZE_SYSTEM = "You turn a software request into a small JSON data model. Reply with JSON only."

ANALYZE_USER = """REQUEST:
{goal}

Return JSON with:
- "project_name": short snake_case name
- "summary": at most 3 short sentences describing the system
- "entities": the data entities. Each has "name" (singular, e.g. "User") and "fields".
  Each field has "name" (snake_case), "type" (one of: int, str, bool, float, datetime, date),
  "required" (true/false), "unique" (true/false). Do NOT include an "id" field.
- "extras": extra Python modules ONLY if the request asks for something beyond CRUD
  (for example authentication). Each has "path" (like "app/auth/jwt.py"),
  "purpose" (one sentence) and "requires" (list of function names). Otherwise [].
"""

ANALYZE_SCHEMA = {
    "type": "object",
    "properties": {
        "project_name": {"type": "string"},
        "summary": {"type": "string"},
        "entities": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "fields": {"type": "array", "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"}, "type": {"type": "string"},
                        "required": {"type": "boolean"}, "unique": {"type": "boolean"},
                    },
                    "required": ["name", "type"],
                }},
            },
            "required": ["name", "fields"],
        }},
        "extras": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "path": {"type": "string"}, "purpose": {"type": "string"},
                "requires": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["path", "purpose"],
        }},
    },
    "required": ["project_name", "summary", "entities"],
}

SPLIT_SYSTEM = ("You split one part of a software project into smaller groups of files. "
                "Reply with JSON only.")

SPLIT_USER = """PROJECT: {summary}

PART TO SPLIT: {title}
{spec}

FILES IN THIS PART:
{files}

Split these files into {min_groups} to {max_groups} groups of closely related files
(for example by feature or by layer). Every file must be in exactly one group.
Copy file paths exactly. Return JSON:
{{"groups": [{{"title": "short name", "spec": "one sentence", "files": ["path", ...]}}]}}
"""

SPLIT_SCHEMA = {
    "type": "object",
    "properties": {"groups": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "title": {"type": "string"}, "spec": {"type": "string"},
            "files": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["title", "files"],
    }}},
    "required": ["groups"],
}

LEAF_SYSTEM = ("You are a precise Python programmer. You write exactly one complete file. "
               "Reply with the file in one ```python code block and nothing else.")

LEAF_USER = """PROJECT: {summary}

WRITE FILE: {path}
TASK: {task}

THIS FILE MUST DEFINE (exact names):
{requires}

DEPENDENCIES (the only project modules you may import; these definitions already exist):
{deps}

DATA CONTRACT:
{entities}

{rules}
{feedback}
Write the complete file {path} now."""

FIX_USER = """PROJECT: {summary}

FILE TO FIX: {path}
TASK OF THIS FILE: {task}

THIS FILE MUST DEFINE (exact names):
{requires}

DEPENDENCIES (the only project modules you may import; these definitions already exist):
{deps}

DATA CONTRACT:
{entities}

{rules}

CURRENT CONTENT OF {path}:
```python
{code}
```

ERROR:
{error}

Fix the error. Change only what is needed. Return the complete corrected file {path}."""
