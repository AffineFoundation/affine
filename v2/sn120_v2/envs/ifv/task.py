"""IfTask: the pool task type of if_verify_v1 (same fields/methods as math Task and SweTask)."""
from __future__ import annotations
from dataclasses import dataclass

IF_MANDATE = (
    "Follow every instruction in the user's request exactly. Reason step by step in plain text first if you like; "
    "your final response after the reasoning is checked automatically against each instruction, so it must satisfy all of them."
)


@dataclass(frozen=True, slots=True)
class IfTask:
    task_id: str
    slice: str          # "if_verify_v1"
    problem: str        # the user request with its constraints (the user message)
    answer: str         # canonical JSON constraint spec (graded by verifier.grade; never shown to the model)

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": IF_MANDATE}, {"role": "user", "content": self.problem}]

    def batch_prompt(self) -> str:
        return IF_MANDATE + "\n\n" + self.problem
