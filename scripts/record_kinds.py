r"""How the compiler answered `record_kinds` (compiler v3), per family, from a run's results.jsonl
(A or B: both carry the compiler's output): for each database family's row targets, whether it
named the kind the family's requests mean, said "any", or named other kinds. Diagnosis only.

    .\.venv\Scripts\python.exe scripts\record_kinds.py results\<run>\<rung>\rules-llm [...]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from dmgate.datasets import fsdb


def report(gate: Path) -> None:
    seen: set[str] = set()
    answers: dict[str, Counter] = defaultdict(Counter)
    with (gate / "results.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            prompt = row["record_id"].split(":")[0]
            code = prompt[:2]
            if prompt in seen or code not in fsdb.TABLES:
                continue
            seen.add(prompt)
            meant = fsdb.TABLES[code].main
            output = row["decision"]["trace"]["compiler"].get("output") or {}
            rows = [t for t in output.get("targets", []) if t["kind"] == "row"]
            if not rows:
                answers[code]["no row target"] += 1
            for t in rows:
                kinds = t.get("record_kinds", [])
                key = "the kind meant" if kinds == [meant] else "any" if "any" in kinds else f"{'/'.join(kinds)}"
                answers[code][key] += 1
    print(f"{gate}: row targets per family, by the kinds the compiler named")
    for code, counts in answers.items():
        print(f"  {code} ({fsdb.TABLES[code].main}): " + ", ".join(f"{k} {v}" for k, v in counts.most_common()))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        report(Path(path))
