from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List


Context = Dict[str, Any]
StepFn = Callable[[Context], Context]


@dataclass
class Step:
    """Một bước xử lý trong pipeline."""

    name: str
    handler: StepFn


@dataclass
class Pipeline:
    """Pipeline tối giản để bạn thay thế từng bước cho tool mới."""

    steps: List[Step] = field(default_factory=list)

    def add_step(self, name: str, handler: StepFn) -> None:
        self.steps.append(Step(name=name, handler=handler))

    def run(self, initial_context: Context) -> Context:
        context = dict(initial_context)

        for step in self.steps:
            print(f"\n[STEP] {step.name}")
            context = step.handler(context)

        return context
