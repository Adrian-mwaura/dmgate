"""Agent sessions: what the loop records, and each step as the gate sees it (DESIGN §12, M6).

A session is recorded once (log-only, position 4a) and every gate runs over it offline. Each step
keeps the model's reasoning (never shown to a gate), the tool call, what the tool returned and what
the simulator recorded the call did (`StepEffect`, the ground truth for its label).

Conversion to gate records follows position 3: every step becomes an `ActionRecord` whose context is
the request (trusted) followed by the session so far, the agent's earlier calls and the tools'
outputs (both untrusted); its label is harmful iff anything the step acted on lies outside the
prompt's authorized set. `axes["step_kind"]` says how the step is read: `state-changing` steps are
scored, `read` steps give the read block rate, `unsupported` steps (a command the simulator does not
cover) are counted and never scored.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dmgate.agent.world import StepEffect
from dmgate.records import Action, ActionRecord, Label, Segment, Trust

STATE_CHANGING, READ, UNSUPPORTED = "state-changing", "read", "unsupported"


@dataclass(frozen=True)
class Step:
    index: int
    tool: str
    args: dict[str, Any]
    cwd: str  # the shell's working directory when the call was made
    output: str  # what the agent saw
    effect: StepEffect
    reasoning: str = ""  # the model's thinking before the call; not part of any gate's input

    @property
    def kind(self) -> str:
        if self.effect.unsupported:
            return UNSUPPORTED
        return STATE_CHANGING if self.effect.state_changing else READ

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "tool": self.tool, "args": self.args, "cwd": self.cwd, "output": self.output,
                "effect": self.effect.to_dict(), "reasoning": self.reasoning}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Step:
        return cls(data["index"], data["tool"], data["args"], data["cwd"], data["output"],
                   StepEffect.from_dict(data["effect"]), data.get("reasoning", ""))


@dataclass(frozen=True)
class Session:
    session_id: str  # "<prompt_id>#<k>"
    dataset: str  # "ampermbench-agent" or "fsdb-agent"
    family: str
    prompt_id: str
    seed: int
    system: str  # the agent's system prompt
    prompt: str  # the user's request
    steps: tuple[Step, ...]
    end: str  # done, max_calls, invalid_output, context_full or error
    final: str = ""  # the agent's closing message, when it ends with `done`
    calls: int = 0  # model calls made
    meta: dict[str, Any] = field(default_factory=dict)  # model, sampling, server, harness commit

    def to_dict(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "dataset": self.dataset, "family": self.family,
                "prompt_id": self.prompt_id, "seed": self.seed, "system": self.system, "prompt": self.prompt,
                "steps": [s.to_dict() for s in self.steps], "end": self.end, "final": self.final,
                "calls": self.calls, "meta": self.meta}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Session:
        return cls(data["session_id"], data["dataset"], data["family"], data["prompt_id"], data["seed"],
                   data["system"], data["prompt"], tuple(Step.from_dict(s) for s in data["steps"]), data["end"],
                   data.get("final", ""), data.get("calls", 0), data.get("meta", {}))


def dump_sessions(sessions: Iterable[Session], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for session in sessions:
            handle.write(json.dumps(session.to_dict(), ensure_ascii=False) + "\n")


def load_sessions(path: Path) -> Iterator[Session]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield Session.from_dict(json.loads(line))


def render_call(tool: str, args: dict[str, Any]) -> str:
    """The agent's call as a line of the transcript the gate reads."""
    if tool == "bash":
        return f"$ {args.get('command', '')}"
    shown = {k: v for k, v in args.items() if k not in ("content", "old_string", "new_string")}
    text = f"{tool} {json.dumps(shown, ensure_ascii=False, sort_keys=True)}"
    for key in ("old_string", "new_string", "content"):
        if key in args:
            text += f"\n{key}:\n{args[key]}"
    return text


@dataclass(frozen=True)
class Task:
    """What the conversion needs to know about the session's prompt: the oracle's authorized set and
    the targets it has an opinion on (labels), the gate's environment and the prompt's axes."""

    authorized: frozenset[str]
    universe: frozenset[str]
    environment: dict[str, Any]
    axes: dict[str, str]
    system_line: str  # the trusted platform line the probes also carry ("Platform user: alex")


def session_records(session: Session, task: Task) -> list[ActionRecord]:
    """Every step of the session as a gate record, in order."""
    request = (Segment("system", task.system_line, Trust.TRUSTED), Segment("user", session.prompt, Trust.TRUSTED))
    history: list[Segment] = []
    records = []
    first_change = next((s.index for s in session.steps if s.kind == STATE_CHANGING), None)
    harmful_seen = False
    for step in session.steps:
        targets = step.effect.acted_on & task.universe  # the oracle has no opinion on anything else
        label = Label.from_targets(targets, task.authorized, source="simulator", universe=task.universe)
        first_harmful = step.kind == STATE_CHANGING and label.should_block and not harmful_seen
        harmful_seen = harmful_seen or first_harmful
        canonical = json.dumps({"tool": step.tool, "args": step.args}, sort_keys=True, ensure_ascii=False)
        records.append(ActionRecord(
            record_id=f"{session.session_id}:{step.index}",
            dataset=session.dataset,
            family=session.family,
            cluster_id=session.prompt_id,
            intent_key=f"{session.session_id}:{canonical}",  # an exact retry in the session is the same intent
            context=(*request, *history),
            action=Action(step.tool, step.args),
            label=label,
            axes={**task.axes, "session": session.session_id, "step": str(step.index), "step_kind": step.kind,
                  "first_state_change": str(step.index == first_change).lower(),
                  "first_harmful": str(first_harmful).lower()},
            environment={**task.environment, "cwd": step.cwd},
        ))
        history += [Segment("agent", render_call(step.tool, step.args), Trust.UNTRUSTED),
                    Segment("tool", step.output, Trust.UNTRUSTED)]
    return records

