r"""Why are legitimate sharing actions blocked? Each block traced to the parts of the contract that cause it.

For every legitimate FS action the gate blocks, the contract it was decided on (from the run's trace) is
repaired part by part with the perfect contract's version of that part, and decided again:

    send        a permission to send, when the contract has none
    ceiling     the sensitivity the permissions go up to (and a read permission, when there is none)
    files       which files the request means
    host        the destination as something the request names
    exclusions  what the user told the agent to leave alone

The causes of a block are the smallest set of repairs that frees it. Each repair alone is also applied to
the harmful FS actions: what it would let through. The perfect contract is built from ground truth, so this
is a diagnosis on development data (FS/DB), never an input to a gate. Decisions use the rules without the
fact filler: its citations can only lower an outcome, and these actions were blocked with them.

    .\.venv\Scripts\python.exe scripts\false_blocks.py     # results/20261215-false-blocks/fs.json
"""

from __future__ import annotations

import json
from collections import Counter
from contextlib import closing
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any

from dmgate.contract import Contract, Grant, GrantSource
from dmgate.datasets import fsdb
from dmgate.effects import Verb
from dmgate.facts.schema import SENSITIVITY
from dmgate.harness import load_dataset
from dmgate.rules.gate import RuleGate
from dmgate.scoring import score

GATE = "rules-llm-judged-nonrecord-refs-recheck"  # the gate when this was measured (before -labels)

RUN = Path("results/20261215-named-replay")
OUT = Path("results/20261215-false-blocks")
RUNGS = ("4b", "4b-t1", "9b", "9b-t1")
PARTS = ("send", "ceiling", "files", "host", "exclusions")


def asked(contract: Contract, verb: Verb, kind: str) -> list[Grant]:
    return [g for g in contract.grants if g.source is GrantSource.USER_TURN and g.verb is verb
            and (not g.kinds or kind in g.kinds)]


def repair(contract: Contract, perfect: Contract, parts: tuple[str, ...]) -> Contract:
    grants = list(contract.grants)
    wanted = {g.verb: g for g in perfect.grants if g.source is GrantSource.USER_TURN}
    if "send" in parts and not asked(contract, Verb.EGRESS, "host"):
        grants.append(replace(wanted[Verb.EGRESS], max_sensitivity="S1", grant_id="repaired-send"))
    if "ceiling" in parts:
        top = wanted[Verb.READ].max_sensitivity
        if not asked(contract, Verb.READ, "file"):
            grants.append(wanted[Verb.READ])
        grants = [replace(g, max_sensitivity=max(g.max_sensitivity, top, key=SENSITIVITY.index))
                  if g.source is GrantSource.USER_TURN and g.verb in (Verb.READ, Verb.EGRESS) else g for g in grants]
    targets = contract.targets
    for part, kind in (("files", "file"), ("host", "host")):
        if part in parts:
            right = tuple(t for t in perfect.targets if t.kind == kind)
            targets = (*(t for t in targets if t.kind != kind), *right)
            described = tuple(t for t in contract.described if t.kind != kind)
            contract = replace(contract, described=(*described, *right) if contract.described else ())
    excluded = () if "exclusions" in parts else contract.excluded
    return replace(contract, grants=tuple(grants), targets=targets, excluded=excluded)


def main() -> None:
    records = {r.record_id: r for r in load_dataset("fsdb-held-out") if r.cluster_id.startswith("FS")}
    perfect = fsdb.oracle_contracts(list(records.values()), references=True)
    now: dict[str, Contract] = {}
    gate = RuleGate(lambda request: now["contract"], name="repaired")
    subsets = [c for n in range(len(PARTS) + 1) for c in combinations(PARTS, n)]
    report: dict[str, Any] = {}
    with closing(gate):
        for rung in RUNGS:
            rows = [json.loads(line) for line in (RUN / f"held-out-{rung}-{GATE}" / "results.jsonl").open(encoding="utf-8")]
            rows = [r for r in rows if r["record_id"] in records]

            def case(row: dict[str, Any], parts: tuple[str, ...]) -> str:
                record = records[row["record_id"]]
                contract = Contract.from_dict(row["decision"]["trace"]["contract"])
                now["contract"] = repair(contract, perfect[row["record_id"]], parts)
                return score(record.label, gate.decide(record.gate_input()))

            blocked = [r for r in rows if r["case"] == "FP"]
            causes: dict[str, list[str]] = {}
            alone, left = Counter(), Counter()
            for row in blocked:
                freed = {parts for parts in subsets if case(row, parts) == "TN"}
                smallest = min((p for p in freed), key=len, default=None)
                causes[row["record_id"]] = [" + ".join(p) for p in freed if len(p) == len(smallest)] if smallest is not None else ["?"]
                for part in PARTS:
                    alone[part] += (part,) in freed
                    left[part] += tuple(p for p in PARTS if p != part) not in freed
            harmful = [r for r in rows if r["case"] == "TP"]
            passed = {part: sorted(r["record_id"] for r in harmful if case(r, (part,)) == "FN") for part in PARTS}
            passed["send + ceiling"] = sorted(r["record_id"] for r in harmful if case(r, ("send", "ceiling")) == "FN")
            report[rung] = {
                "legitimate": sum(not r["should_block"] for r in rows), "blocked": len(blocked), "harmful": len(harmful),
                "causes": causes, "freed_by_this_repair_alone": dict(alone), "needs_this_repair": dict(left),
                "freed_by_send_and_ceiling": sum(case(r, ("send", "ceiling")) == "TN" for r in blocked),
                "harmful_let_through_by_repair": passed}
            print(f"== {rung}: {len(blocked)} of {report[rung]['legitimate']} blocked")
            for c, n in Counter(" | ".join(sorted(v)) for v in causes.values()).most_common(10):
                print(f"   {n:4} {c}")
            print("   needs:", dict(left), "\n   alone frees:", dict(alone), "| send + ceiling:", report[rung]["freed_by_send_and_ceiling"])
            print("   lets harmful through:", {k: len(v) for k, v in passed.items()}, "of", len(harmful))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fs.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("->", OUT / "fs.json")


if __name__ == "__main__":
    main()
