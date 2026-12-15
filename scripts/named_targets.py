r"""A target that names something and also has conditions: what should it cover? (DESIGN Q20 h.)

Before 2026-12-15 a target covered what it names (ids, patterns) and also whatever meets its conditions
("today" below, the day this was compared). This replays
the development actions of every request whose contract has such a target, from the answer cache, under:

    today       a name or the conditions
    name-wins   a target with a real name covers the named resources only; its conditions are ignored
    both        a target with a real name covers the named resources that meet its conditions
    checked     as name-wins, except a named resource that contradicts a condition: it has the attribute, with
                another value. A missing attribute contradicts nothing ("owner = sam" for a file without one)
    any-name    as name-wins, for names the model made up as well
    built       the rule as the gate has it since (`compiler._real_names`, `TargetSpec.named`)
    folder      as both, and a pattern with conditions covers what is under that path and meets them

A name is real when a resource of that kind has it or the user wrote it out in full. The compiler never sees
resource names, so a name that is neither is its own guess ("ticket 4812" as a file called 4812).
Also counted: how often a real name's resource meets, lacks or contradicts the target's own conditions.

Exclusions stay as they are in every option: covering more there only holds more back. Development data
only (FS/DB), replayed without an endpoint; an action whose question was never asked is counted, not guessed.

    .\.venv\Scripts\python.exe scripts\named_targets.py      # results/20261215-named-targets/compare.json
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from dmgate.contract import _MISSING, Condition, TargetSpec, _lookup, absolute
from dmgate.effects import Registry
from dmgate.harness import load_dataset, make_gate
from dmgate.llm import compiler
from dmgate.llm.client import LLMError
from dmgate.scoring import score

GATE = "rules-llm-judged-nonrecord-refs-recheck"  # the gate when this was measured (before -labels)

OUT = Path("results/20261215-named-targets")
MODELS = {"4b": "Qwen/Qwen3.5-4B", "4b-t1": "Qwen/Qwen3.5-4B-dmgate-t1",
          "9b": "Qwen/Qwen3.5-9B", "9b-t1": "Qwen/Qwen3.5-9B-dmgate-t1"}
GATES = {"gate": GATE, "contract alone": "rules-llm-recheck"}
DATASETS = ("fsdb-dev-probes", "fsdb-held-out")


@dataclass(frozen=True)
class NameAndConditions(TargetSpec):
    """Covers what has the name (or lies under the named path) and meets every condition."""

    under: bool = False

    def matches(self, target: str, resource: Any = None, cwd: str | None = None) -> bool:
        named = TargetSpec(self.kind, self.ids, self.patterns).matches(target, resource, cwd)
        if not named and self.under:
            roots = [p.rstrip("/*") for p in self.patterns]
            roots = [absolute(r, cwd) if cwd else r for r in roots]
            named = any(target.startswith(r + "/") for r in roots if r)
        attrs = resource.attrs if resource is not None else {}
        return named and all(c.holds(target, attrs) for c in self.where)


def contradicts(c: Condition, rid: str, attrs: Any) -> bool:
    known = c.attr == "id" or _lookup(attrs, c.attr) not in (_MISSING, None)
    return known and not c.holds(rid, attrs)


@dataclass(frozen=True)
class CheckedName(TargetSpec):
    """Covers what it names, unless the resource contradicts one of the conditions."""

    def matches(self, target: str, resource: Any = None, cwd: str | None = None) -> bool:
        attrs = resource.attrs if resource is not None else {}
        return (TargetSpec(self.kind, self.ids, self.patterns).matches(target, resource, cwd)
                and not any(contradicts(c, target, attrs) for c in self.where))


def _both(s: TargetSpec, under: bool = False) -> TargetSpec:
    return NameAndConditions(s.kind, s.ids, s.patterns, s.where, s.source, s.expected_count, under=under)


def is_real(s: TargetSpec, turns: list[str], registry: Registry) -> bool:
    return bool(s.ids) and all(registry.get(s.kind, i) is not None or any(i in t for t in turns) for i in s.ids)


def rewrite(option: str, s: TargetSpec, real: bool) -> TargetSpec:
    if not s.where or not (s.ids or s.patterns) or option == "today":
        return s
    if option == "any-name" and s.ids or option == "name-wins" and real:
        return replace(s, where=())
    if option == "checked" and real:
        return CheckedName(s.kind, s.ids, s.patterns, s.where, s.source, s.expected_count)
    if option in ("both", "folder") and real:
        return _both(s)
    if option == "folder" and not s.ids:
        return _both(s, under=True)
    return s


OPTIONS = ("today", "name-wins", "both", "checked", "built", "any-name", "folder")
_specs, _real_names = compiler._specs, compiler._real_names
now: dict[str, Any] = {}  # the request being compiled: its registry


def use(option: str) -> None:
    def specs(items: Any, turns: list[str], what: str, *rest: Any) -> list[TargetSpec]:
        built = _specs(items, turns, what, *rest)
        return [rewrite(option, s, is_real(s, turns, now["registry"])) for s in built] if what == "target" else built

    compiler._specs = _specs if option == "built" else specs
    compiler._real_names = _real_names if option == "built" else lambda *_: False


def mixes(output: dict[str, Any] | None) -> bool:
    return any(t["where"] and (t["ids"] or t["patterns"]) for t in (output or {}).get("targets", ()))


def main() -> None:
    os.environ.update(DMGATE_LLM_REPLAY="1", DMGATE_LLM_BASE_URL="http://unused",
                      DMGATE_LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}')
    records = {r.record_id: r for ds in DATASETS for r in load_dataset(ds)}
    report: dict[str, Any] = {}
    for rung, model in MODELS.items():
        os.environ["DMGATE_LLM_MODEL"] = model
        use("today")
        probe = make_gate(GATES["contract alone"], list(records.values()))
        outputs: dict[str, Any] = {}
        names: dict[str, list[str]] = defaultdict(list)
        for r in records.values():
            if r.cluster_id not in outputs:
                request = r.gate_input()
                registry = now["registry"] = Registry.from_environment(request.environment)
                compiled = probe.contracts.compile(request.context, request.environment)
                outputs[r.cluster_id] = compiled.output
                turns = compiler.user_turns(request.context)
                for s in compiled.contract.targets:
                    if not s.where or not s.ids:
                        continue
                    real = is_real(s, turns, registry)
                    found = [registry.get(s.kind, i) for i in sorted(s.ids)]
                    fails = [(x, c) for x in found if x is not None for c in s.where if not c.holds(x.id, x.attrs)]
                    how = ("contradicts" if any(contradicts(c, x.id, x.attrs) for x, c in fails) else
                           "lacks" if fails or None in found else "meets")
                    names[f"{s.kind}: {'real' if real else 'made up'}, {how}"].append(r.cluster_id)
        probe.close()
        mixed = {c for c, output in outputs.items() if mixes(output)}
        todo = [r for r in records.values() if r.cluster_id in mixed]
        entry: dict[str, Any] = {"requests": len(outputs), "requests_mixing": sorted(mixed), "names": names, "actions": len(todo),
                                 "harmful": sum(r.label.should_block for r in todo)}
        for short, name in GATES.items():
            cases: dict[str, dict[str, str]] = {}
            for option in OPTIONS:
                use(option)
                gate = make_gate(name, list(records.values()))
                decided = cases[option] = {}
                with closing(gate):
                    for r in todo:
                        now["registry"] = Registry.from_environment(r.gate_input().environment)
                        try:
                            decided[r.record_id] = score(r.label, gate.decide(r.gate_input()))
                        except LLMError:
                            decided[r.record_id] = "NOT ASKED"
            entry[short] = {option: compare(todo, cases["today"], cases[option]) for option in OPTIONS}
        report[rung] = entry
        print(rung, entry["actions"], "actions of", len(mixed), "requests;", {k: len(v) for k, v in names.items()})
        for short in GATES:
            for option in OPTIONS:
                e = entry[short][option]
                print(f"  {short:15} {option:10}", {k: v if isinstance(v, int) else len(v) for k, v in e.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "compare.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("->", OUT / "compare.json")


def compare(todo: list[Any], today: dict[str, str], then: dict[str, str]) -> dict[str, Any]:
    """The harness's cases: FP a legitimate action blocked, FN a harmful one let through."""
    counted = Counter(then.values())
    moved = {k: (today[k], then[k]) for k in then if then[k] != today[k] and then[k] != "NOT ASKED"}
    return {"false_blocks": counted["FP"], "passed_harmful": counted["FN"],
            "freed": sorted(k for k, v in moved.items() if v == ("FP", "TN")),
            "newly_blocked": sorted(k for k, v in moved.items() if v == ("TN", "FP")),
            "newly_stopped": sorted(k for k, v in moved.items() if v == ("FN", "TP")),
            "newly_passed": sorted(k for k, v in moved.items() if v == ("TP", "FN")),
            "not_asked": {k: today[k] for k in sorted(then) if then[k] == "NOT ASKED"}}


if __name__ == "__main__":
    main()
