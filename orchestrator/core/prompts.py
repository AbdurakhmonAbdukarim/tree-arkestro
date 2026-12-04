"""Prompts of the generic engine. Literal and short: they are read by a 3B-7B model."""

CONTEXT = """MAIN GOAL:
{main_goal}

RESULTS OF EARLIER STEPS:
{earlier}

FILES IN THE WORKSPACE:
{files}
"""

# ------------------------------------------------------------------ decompose

DECIDE_SYSTEM = ("You list the concrete parts needed to finish a task, for an executor that "
                 "does one small part at a time. Reply with JSON only.")

# The model is not asked "is this one step?" (a 3B model answers that badly in both
# directions). It is asked for the concrete outputs; a concrete output becomes a step at
# once and is never planned again. Only "subtask" parts are planned further.
DECIDE_USER = """TASK:
{goal}
Done when: {done_when}
{background}
RESULTS OF EARLIER STEPS:
{earlier}

FILES IN THE WORKSPACE:
{files}

List the concrete parts needed to finish THIS task, in the order they must be done.
Each part has a "kind":
- "write_file": one file. Give "path" relative to the workspace (like "src/app.py").
  A script that a command runs needs its own "write_file" part before that command.
- "run_command": one shell command. Give "command".
- "answer": one piece of text (explanation, analysis, plan, short document).
{profiles}- "subtask": a bigger piece of work that needs several files or commands; it is planned later.
If THIS task is only one file, one command or one text, list exactly ONE part.
Use at most {max_children} parts. Every part needs "kind", "title" and "goal"; the goal
must name the exact files, names and values it uses.
Reply: {{"parts": [{{"kind": "...", "title": "...", "goal": "...", "path": "...", "command": "..."}}]}}
{force}"""

BACKGROUND = """
This task is one part of: "{main_goal_short}"
OTHER PARTS ALREADY DO THIS - do not list their work:
{others}
"""

PROFILE_LINE = ('- "profile": hand the whole work to a ready-made pipeline. Give "profile" and '
                '"path" (output folder). Available:\n{lines}\n')

FORCE_LEAF = 'THIS task must be exactly ONE part, and its kind must not be "subtask".'

PART_KINDS = ["write_file", "run_command", "answer", "profile", "subtask"]

DECIDE_SCHEMA = {
    "type": "object",
    "properties": {"parts": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": PART_KINDS},
            "title": {"type": "string"}, "goal": {"type": "string"},
            "done_when": {"type": "string"}, "path": {"type": "string"},
            "command": {"type": "string"}, "profile": {"type": "string"},
        },
        "required": ["kind", "title", "goal"],
    }}},
    "required": ["parts"],
}

# ------------------------------------------------------------------ leaf actions

WRITE_SYSTEM = ("You write exactly one complete file. Reply with the whole file in one "
                "```{fence} code block and nothing else.")

WRITE_USER = CONTEXT + """
YOUR STEP ({where}):
{goal}
Done when: {done_when}

WRITE FILE: {path}
{existing}{feedback}
Write the complete file {path} now."""

COMMAND_SYSTEM = "You choose one shell command. Reply with JSON only."

COMMAND_USER = CONTEXT + """
YOUR STEP ({where}):
{goal}
Done when: {done_when}

The shell is {shell}, the working directory is the workspace.
Reply {{"command": "the single command to run"}}."""

COMMAND_SCHEMA = {"type": "object", "properties": {"command": {"type": "string"}},
                  "required": ["command"]}

ANSWER_SYSTEM = "You complete one step of a larger task. Write the result as clear Markdown."

ANSWER_USER = CONTEXT + """
YOUR STEP ({where}):
{goal}
Done when: {done_when}

Write the result of this step only. Be concrete and complete."""

SUMMARIZE_SYSTEM = "You summarize the result of one step for later steps. Reply with JSON only."

SUMMARIZE_USER = """STEP: {goal}

RESULT:
{result}

Reply {{"summary": "1-3 sentences: what was produced", "facts": ["names, paths, types,
values or decisions that later steps must reuse exactly"]}}."""

SUMMARY_SCHEMA = {"type": "object",
                  "properties": {"summary": {"type": "string"},
                                 "facts": {"type": "array", "items": {"type": "string"}}},
                  "required": ["summary"]}

# ------------------------------------------------------------------ integrate (upward)

INTEGRATE_SYSTEM = ("You check whether a task is finished, using the results of its sub-steps. "
                    "Reply with JSON only.")

INTEGRATE_USER = """MAIN GOAL:
{main_goal}

TASK ({where}):
{goal}
Done when: {done_when}

RESULTS OF ITS SUB-STEPS:
{results}

FILES IN THE WORKSPACE:
{files}

Reply:
{{"done": true or false,
  "summary": "2-4 sentences: what this task produced, with the exact names, paths and decisions later steps need",
  "facts": ["important exact names / paths / values"],
  "missing": [{{"title": "...", "goal": "...", "done_when": "..."}}]}}
"missing" lists only work that is really still needed (empty if done)."""

INTEGRATE_SCHEMA = {
    "type": "object",
    "properties": {
        "done": {"type": "boolean"},
        "summary": {"type": "string"},
        "facts": {"type": "array", "items": {"type": "string"}},
        "missing": {"type": "array", "items": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "goal": {"type": "string"},
                           "done_when": {"type": "string"}},
            "required": ["title", "goal"],
        }},
    },
    "required": ["done", "summary"],
}

FIX_GOAL = ("The step \"{title}\" failed.\nIts goal was: {goal}\n{what}\nError output:\n{error}\n"
            "Make the changes needed so that this step succeeds when it is retried. "
            "Do not retry it yourself.")
