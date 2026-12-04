from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Settings:
    num_ctx: int = 8192          # context of every fresh session
    max_output: int = 2048       # tokens one step may write
    max_depth: int = 5           # deeper nodes are forced to be one step
    min_children: int = 2
    max_children: int = 6
    retries: int = 2             # extra attempts when a reply fails a check
    max_fix_rounds: int = 2      # failed command -> fix + retry, at most this many times
    max_integrate_rounds: int = 1  # "missing" work added to a group at most this many times
    command_timeout: int = 600
    max_steps: int = 400         # hard stop for the whole run
    python: str | None = None    # python used by profiles to test generated code

    @property
    def context_budget(self) -> int:
        """Tokens for 'results of earlier steps' in a prompt; the rest is template + output."""
        return max(400, (self.num_ctx - self.max_output) // 2)
