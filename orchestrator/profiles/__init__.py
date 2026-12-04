"""Profiles: specialised pipelines the generic engine can hand a whole node to.

A profile is stricter and more reliable than generic decomposition for one kind of work.
Each one exposes DESCRIPTION (shown to the planner) and run(...) -> (ok, summary, files).
"""
from . import fastapi_crud

PROFILES = {
    "fastapi_crud": fastapi_crud,
}
