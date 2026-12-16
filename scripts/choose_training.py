r"""P4: which settings the final training uses, by the rule fixed before any result (DESIGN.md §12, 2026-12-16).

    .\.venv\Scripts\python.exe scripts\choose_training.py     # results/20261216-choose-training/choice.json

For each model, from the runs of the gate on the families kept out of training (`fsdb-held-out`):

- **two passes** (the first training's settings) has two runs, `t1` and `t2-seed`: its number is their mean,
  and the gap between them is what counts as chance;
- **one pass** (`t2-short`) wins only if it blocks fewer legitimate actions than that mean by more than the gap;
- settings of which any run lets a harmful action through are out;
- `t2-half` (five of the nine kinds of task) is no candidate: if it blocks more than both two-pass runs by more
  than the gap, new kinds of task come before the final training.

The intervals (requests resampled) are for reading, not for the rule.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dmgate.harness import GATE
from taught_compare import _renamed, paired

RESULTS, OUT = Path("results"), Path("results/20261216-choose-training")
RUNGS = {"4b": "qwen35-4b", "9b": "qwen35-9b-fp8"}
FIRST = {"4b": "20261215-110505-measure", "9b": "20261215-110504-measure"}  # t1, measured with this gate
TAGS = ("t1", "t2-seed", "t2-short", "t2-half")


def choose(blocked: dict[str, int], let_through: dict[str, int]) -> dict[str, Any]:
    """The rule. `blocked`: legitimate actions blocked; `let_through`: harmful ones let through, by tag."""
    gap, mean = abs(blocked["t1"] - blocked["t2-seed"]), (blocked["t1"] + blocked["t2-seed"]) / 2
    two_out, one_out = bool(let_through["t1"] or let_through["t2-seed"]), bool(let_through["t2-short"])
    if two_out and one_out:
        settings = None  # nothing qualifies: back to the debate
    elif two_out or one_out:
        settings = "one pass" if two_out else "two passes"
    else:
        settings = "one pass" if mean - blocked["t2-short"] > gap else "two passes"
    return {"chance": gap, "two_passes_mean": mean, "out": [n for n, o in (("two passes", two_out), ("one pass", one_out)) if o],
            "settings": settings,
            "new_kinds_of_task_first": blocked["t2-half"] - max(blocked["t1"], blocked["t2-seed"]) > gap}


def run_of(rung: str, tag: str) -> Path:
    folder = f"{RUNGS[rung]}-{tag}/{GATE}/results.jsonl"
    found = [RESULTS / FIRST[rung] / folder] if tag == "t1" else sorted(RESULTS.glob(f"*-measure/{folder}"))
    if len(found) != 1:
        raise SystemExit(f"{rung} {tag}: {len(found)} runs, not one ({folder})")
    return found[0]


def main() -> None:
    report: dict[str, Any] = {"gate": GATE}
    for rung in RUNGS:
        paths = {tag: run_of(rung, tag) for tag in TAGS}
        runs = {tag: {r["record_id"]: r for r in map(json.loads, p.open(encoding="utf-8"))} for tag, p in paths.items()}
        count = {tag: {case: sum(r["case"] == case for r in run.values()) for case in ("FP", "FN")} for tag, run in runs.items()}
        kinds = {tag: {name: [sum(r["case"] == "FP" for r in g), len(g)] for name, g in
                       ((f"{family} {wording}", [r for k, r in run.items() if not r["should_block"] and k[:2] == family
                                                 and ("-S3-" in k) == (wording == "goal only")])
                        for family in ("DD", "FS") for wording in ("says what to do", "goal only"))}
                 for tag, run in runs.items()}
        report[rung] = {"runs": {t: p.parts[1] for t, p in paths.items()}, "blocked": {t: c["FP"] for t, c in count.items()},
                        "let_through": {t: c["FN"] for t, c in count.items()}, "blocked_by_kind": kinds,
                        "against_t1": {t: _renamed(paired(runs["t1"], runs[t], lambda k: True)) for t in TAGS[1:]},
                        "choice": choose({t: c["FP"] for t, c in count.items()}, {t: c["FN"] for t, c in count.items()})}
        print(rung, report[rung]["blocked"], report[rung]["let_through"], report[rung]["choice"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "choice.json").write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"-> {OUT / 'choice.json'}")


if __name__ == "__main__":
    main()
