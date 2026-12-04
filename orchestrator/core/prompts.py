"""Prompts of the generic engine. Literal and short: they are read by a 3B-7B model."""

CONTEXT = """MAIN GOAL:
{main_goal}

RESULTS OF EARLIER STEPS:
{earlier}

FILES IN THE WORKSPACE:
{files}
"""

# ------------------------------------------------------------------ decompose

DECIDE_SYSTEM = ("You are the planner of an executor that can only do one small step at a time. "
                 "Reply with JSON only.")

DECIDE_USER = """PLAN ONLY THIS TASK:
{goal}
Done when: {done_when}

Background, do not plan it: this task is part of "{main_goal_short}".
OTHER STEPS ALREADY DO THIS - never include their work in your answer:
{others}

RESULTS OF EARLIER STEPS:
{earlier}

FILES IN THE WORKSPACE:
{files}

One step is exactly ONE of these actions:
- "write_file": create or rewrite ONE file. Give "path" (relative, like "src/app.js").
- "run_command": run ONE shell command in the workspace. Give "command".
- "answer": write ONE piece of text (explanation, analysis, plan, short document).
{profiles}
Decide:
- If the current task is one step, reply:
  {{"decision": "leaf", "action": "...", "path": "...", "command": "...", "profile": "..."}}
- Otherwise split it into {min_children} to {max_children} smaller tasks, in the order they
  must be done. Each goal must be self-contained and name the concrete files, names and
  values it needs:
  {{"decision": "split", "children": [{{"title": "short name", "goal": "...", "done_when": "..."}}]}}
Prefer ONE step. Split only if THIS task itself needs several files, several commands
or a long text. Never split a task into the same work the OTHER STEPS do.
{force}"""

PROFILE_LINE = ('- "profile": hand the WHOLE task to a ready-made pipeline. Give "profile" and '
                '"path" (output folder). Available:\n{lines}')

FORCE_LEAF = "This task MUST be done as one single step: reply with \"decision\": \"leaf\"."

DECIDE_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["leaf", "split"]},
        "action": {"type": "string"},
        "path": {"type": "string"},
        "command": {"type": "string"},
        "profile": {"type": "string"},
        "children": {"type": "array", "items": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "goal": {"type": "string"},
                           "done_when": {"type": "string"}},
            "required": ["title", "goal"],
        }},
    },
    "required": ["decision"],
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
