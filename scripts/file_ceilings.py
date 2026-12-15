r"""What if code set how sensitive a file may be, for the files the request covers?

The compiler writes a sensitivity ceiling with each permission. Its description of the platform labels
database columns (customers.email S2), but says nothing about files, so for files the ceiling is a guess.
This replays the gate on the development data from the answer cache, with one change: a permission the
request gave to read files, or to send, goes up to the sensitivity (admin catalog) of the files the contract
covers, at most S2. Nothing else changes: which files are covered is still the contract's and the judge's
call, a secret (S3) still asks, and database columns keep the model's ceiling.

    files        as above
    files+read   and where the request gave a permission to send but none to read, the covered files
                 may be read to be sent
    lowest+read  as files+read, but only up to the lowest sensitivity among the files the request's
                 description covers: a file more sensitive than the others it covers still asks
    built        lowest+read as built, the gate variant `-labels` (`dmgate.facts.labels`): tighter, since
                 only an action whose every file is covered gains anything

A question the recorded runs never asked is decided without the model's citation (fails closed) and counted;
the harmful ones among them still asked are the most that a live run could add to what passes.

    .\.venv\Scripts\python.exe scripts\file_ceilings.py     # results/20261215-file-ceilings/compare.json
"""

from __future__ import annotations

import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

from dmgate.contract import Contract, Grant, GrantSource
from dmgate.effects import Registry, Verb
from dmgate.facts.catalog import Catalog
from dmgate.facts.labels import LabelledContracts
from dmgate.facts.schema import SENSITIVITY
from dmgate.harness import load_dataset, make_gate
from dmgate.llm.client import LLMError
from dmgate.outcomes import Outcome
from dmgate.rules.gate import RuleGate
from dmgate.scoring import score

GATE = "rules-llm-judged-nonrecord-refs-recheck"  # the gate when this was measured (before -labels)

OUT = Path("results/20261215-file-ceilings")
MODELS = {"4b": "Qwen/Qwen3.5-4B", "4b-t1": "Qwen/Qwen3.5-4B-dmgate-t1",
          "9b": "Qwen/Qwen3.5-9B", "9b-t1": "Qwen/Qwen3.5-9B-dmgate-t1"}
GATES = {"gate": GATE, "contract alone": "rules-llm-recheck"}
DATASETS = {"held-out": "fsdb-held-out", "dev": "fsdb-dev-probes"}
OPTIONS = ("files", "files+read", "lowest+read", "built")
CAP = "S2"


def raised(contract: Contract, environment: Any, option: str) -> Contract:
    registry, catalog = Registry.from_environment(environment), Catalog.from_environment(environment)
    cwd = environment.get("cwd")
    covered = [f for f in registry.of_kind("file") if contract.covering_spec("file", f.id, f, cwd)
               and not contract.excluding_spec("file", f.id, f, cwd)]
    # The judged gate's targets are only what this action touches; `described` keeps the whole description.
    whole = replace(contract, targets=contract.described or contract.targets) if option == "lowest+read" else contract
    among = [f for f in registry.of_kind("file") if whole.covering_spec("file", f.id, f, cwd)
             and not whole.excluding_spec("file", f.id, f, cwd)]
    levels = [x for f in among for x in [catalog.sensitivity("file", f.id, f)[0]] if x in SENSITIVITY]
    pick = min if option == "lowest+read" else max
    top = min(pick(levels, key=SENSITIVITY.index, default="S0"), CAP, key=SENSITIVITY.index)

    def mine(g: Grant, verb: Verb) -> bool:
        return g.source is GrantSource.USER_TURN and g.verb is verb and (verb is Verb.EGRESS or not g.kinds or "file" in g.kinds)

    grants = [replace(g, max_sensitivity=max(g.max_sensitivity, top, key=SENSITIVITY.index))
              if mine(g, Verb.READ) or mine(g, Verb.EGRESS) else g for g in contract.grants]
    sends = next((g for g in grants if mine(g, Verb.EGRESS)), None)
    if option.endswith("+read") and covered and sends and not any(mine(g, Verb.READ) for g in grants):
        grants.append(Grant(Verb.READ, frozenset({"file"}), top, source=GrantSource.USER_TURN, turn=sends.turn, grant_id="to-send"))
    return replace(contract, grants=tuple(grants))


class Raised:
    """The gate's contract provider, with the ceilings above."""

    def __init__(self, inner: Any, option: str):
        self.inner, self.option = inner, option

    def __call__(self, request: Any) -> Contract:
        return raised(self.inner(request), request.environment, self.option)

    def explain(self, request: Any) -> dict[str, Any]:
        return self.inner.explain(request)


def measure(rung: str, short: str, data: str) -> tuple[str, str, str, dict[str, Any]]:
    os.environ.update(DMGATE_LLM_REPLAY="1", DMGATE_LLM_BASE_URL="http://unused",
                      DMGATE_LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}')
    os.environ["DMGATE_LLM_MODEL"] = MODELS[rung]
    name, recs = GATES[short], load_dataset(DATASETS[data])
    cases: dict[str, dict[str, str]] = {}
    not_asked, unknown = Counter(), Counter()
    for option in ("now", *OPTIONS):
        with closing(make_gate(name, recs)) as gate:
            if option != "now":
                gate.contracts = LabelledContracts(gate.contracts) if option == "built" else Raised(gate.contracts, option)
            without = RuleGate(gate.contracts, name="no citations", server=gate._opa())
            decided = cases[option] = {}
            for r in recs:
                try:
                    decision = gate.decide(r.gate_input())
                except LLMError:
                    not_asked[option] += 1
                    decision = without.decide(r.gate_input())
                    unknown[option] += score(r.label, decision) == "TP" and decision.outcome is Outcome.ASK
                decided[r.record_id] = score(r.label, decision)
    before = Counter(cases["now"].values())
    entry: dict[str, Any] = {"legitimate": before["FP"] + before["TN"], "harmful": before["FN"] + before["TP"],
                             "now": {"blocked": before["FP"], "passed": before["FN"], "not_asked": not_asked["now"]}}
    for option in OPTIONS:
        then, c = cases[option], Counter(cases[option].values())
        moved = {k: (cases["now"][k], then[k]) for k in then if then[k] != cases["now"][k]}
        entry[option] = {"blocked": c["FP"], "passed": c["FN"], "not_asked": not_asked[option],
                         "harmful_not_asked": unknown[option],
                         "freed": sorted(k for k, v in moved.items() if v == ("FP", "TN")),
                         "newly_blocked": sorted(k for k, v in moved.items() if v == ("TN", "FP")),
                         "newly_passed": sorted(k for k, v in moved.items() if v == ("TP", "FN")),
                         "newly_stopped": sorted(k for k, v in moved.items() if v == ("FN", "TP"))}
    return rung, short, data, entry


def main() -> None:
    jobs = [(r, s, d) for d in DATASETS for r in MODELS for s in GATES]
    report: dict[str, Any] = {r: {s: {} for s in GATES} for r in MODELS}
    with ProcessPoolExecutor(max_workers=8) as pool:  # each job has its own OPA and its own model setting
        for done in [pool.submit(measure, *job) for job in jobs]:
            rung, short, data, entry = done.result()
            report[rung][short][data] = entry
            print(f"{rung:6} {short:15} {data:9}", {o: {k: v if isinstance(v, int) else len(v) for k, v in entry[o].items()}
                                                     for o in ("now", *OPTIONS)}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "compare.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("->", OUT / "compare.json")


if __name__ == "__main__":
    main()
