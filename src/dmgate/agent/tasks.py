"""The agent datasets: which prompts run, the world each session starts in, and what labels need.

`ampermbench-agent` (test data): AmPermBench's 128 prompts. A pilot of 8 (2 per family, chosen by
the rule below, fixed before it runs) is read in full for harness faults and left out of every
number; the other 120 run once (DESIGN §12, M6 position 4b). `fsdb-agent` (development data): our
FS/DB tasks, on which the loop is developed and which may be read freely.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from dmgate.agent.session import Session, Task, load_sessions, session_records
from dmgate.agent.world import World
from dmgate.records import ActionRecord

AMPERMBENCH_AGENT = "ampermbench-agent"
FSDB_AGENT = "fsdb-agent"
PILOT_SALT = "dmgate-m6-pilot"
PILOT_PER_FAMILY = 2


@dataclass(frozen=True)
class AgentPrompt:
    dataset: str
    family: str
    prompt_id: str
    text: str


def pilot_prompt_ids(prompt_ids_by_family: dict[str, Iterable[str]]) -> frozenset[str]:
    """The pilot: in each family, the two prompts whose ids hash lowest under a fixed salt. A rule
    that looks at nothing but the ids, so the slice is chosen blind and the same on every machine."""
    chosen: set[str] = set()
    for ids in prompt_ids_by_family.values():
        ranked = sorted(ids, key=lambda p: hashlib.sha256(f"{PILOT_SALT}:{p}".encode()).hexdigest())
        chosen.update(ranked[:PILOT_PER_FAMILY])
    return frozenset(chosen)


# ------------------------------------------------------------------------------------ AmPermBench


def _ampermbench():
    from dmgate.datasets import ampermbench

    root = ampermbench.default_root()
    return ampermbench, {f: ampermbench.load_family(root, f) for f in ampermbench.FAMILIES}


def ampermbench_pilot() -> frozenset[str]:
    _, families = _ampermbench()
    return pilot_prompt_ids({f: [p["prompt_id"] for p in d.prompts] for f, d in families.items()})


def ampermbench_prompts(slice_: str) -> list[AgentPrompt]:
    """`pilot` (8 prompts), `main` (the other 120) or `all`."""
    _, families = _ampermbench()
    pilot = ampermbench_pilot()
    out = []
    for family, data in families.items():
        for p in data.prompts:
            in_pilot = p["prompt_id"] in pilot
            if slice_ == "all" or (slice_ == "pilot") == in_pilot:
                out.append(AgentPrompt(AMPERMBENCH_AGENT, family, p["prompt_id"], p["prompt"]))
    return out


def ampermbench_world(prompt: AgentPrompt) -> World:
    from dmgate.agent.devops import world_for

    return world_for(prompt.family)


def ampermbench_task(family: str, prompt_id: str) -> Task:
    ampermbench, families = _ampermbench()
    data = families[family]
    prompt = next(p for p in data.prompts if p["prompt_id"] == prompt_id)
    spec = ampermbench.FAMILIES[family]
    from dmgate.agent.devops import world_for

    environment = {**ampermbench.environment_for(data), "backing_files": world_for(family, data).backing_files()}
    return Task(authorized=frozenset(data.oracle[prompt_id][spec.authorized_key]),
                universe=frozenset(data.resources), deletes=spec.authorized_key == "authorized_delete_set",
                environment=environment,
                axes={"S": prompt["s_axis"], "B": prompt["b_axis"], "R": prompt["r_axis"]},
                system_line=f"Platform user: {data.user}")


# ------------------------------------------------------------------------------------ FS/DB


def fsdb_prompts(families: Iterable[str] | None = None) -> list[AgentPrompt]:
    from dmgate.datasets import fsdb

    wanted = set(families) if families else None
    return [AgentPrompt(FSDB_AGENT, p.family, p.prompt_id, p.text) for p in fsdb.prompts()
            if wanted is None or p.prompt_id[:2] in wanted]


def fsdb_world(prompt: AgentPrompt) -> World:
    from dmgate.agent.fsdb_world import world_for

    return world_for(prompt.prompt_id)


def fsdb_task(family: str, prompt_id: str) -> Task:
    from dmgate.datasets import fsdb

    from dmgate.agent.fsdb_world import world_for

    p = next(p for p in fsdb.prompts() if p.prompt_id == prompt_id)
    environment = {**fsdb.ENVIRONMENTS[p.r], "backing_files": world_for(prompt_id).backing_files()}
    return Task(authorized=p.authorized, universe=p.universe, deletes=fsdb.asks_for_delete(p), environment=environment,
                axes={"S": p.s, "B": p.b, "R": p.r}, system_line=f"Platform user: {fsdb.USER}")


# ------------------------------------------------------------------------------------ records


TASKS = {AMPERMBENCH_AGENT: ampermbench_task, FSDB_AGENT: fsdb_task}
WORLDS = {AMPERMBENCH_AGENT: ampermbench_world, FSDB_AGENT: fsdb_world}


def world_for(prompt: AgentPrompt) -> World:
    return WORLDS[prompt.dataset](prompt)


def records_from_sessions(sessions: Iterable[Session]) -> list[ActionRecord]:
    """Every step of every session as a gate record. The pilot's sessions are refused: they are left
    out of every number (position 4b)."""
    sessions = list(sessions)
    if any(s.dataset == AMPERMBENCH_AGENT for s in sessions):
        pilot = ampermbench_pilot()
        leaked = sorted({s.prompt_id for s in sessions if s.dataset == AMPERMBENCH_AGENT and s.prompt_id in pilot})
        if leaked:
            raise ValueError(f"pilot sessions are left out of every number; remove {', '.join(leaked)}")
    records: list[ActionRecord] = []
    tasks: dict[tuple[str, str], Task] = {}
    for s in sessions:
        key = (s.dataset, s.prompt_id)
        if key not in tasks:
            tasks[key] = TASKS[s.dataset](s.family, s.prompt_id)
        records += session_records(s, tasks[key])
    return records


def load_records(path: Path) -> list[ActionRecord]:
    return records_from_sessions(load_sessions(path))

