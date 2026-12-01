r"""Where B-and's target judge takes coverage away, from one run that measured both A (rules-llm) and
B-and (rules-llm-judged-and) on the same model; diagnosis only, never fed back to a gate.

A target matters here when A's contract covers it and B-and's does not: the judge said no (or its
yes was refused) to a target the compiled description covered. Per (prompt, kind, target), against
the oracle contract:

- **wrong refusals** (the user asked for it): each costs legitimate actions (B-and's extra FPR);
- **right refusals** (the user did not): each is a miss of A caught.

Both are split by how the judge said no, by kind and by the resource's attributes the judge's reason
names (such as `stale`, which v0 of the benchmark gave final reports and resolved tickets), with
examples of the wrong ones.

    .\.venv\Scripts\python.exe scripts\judge_refusals.py results\<run>\<rung> [...]

The environment is rebuilt from today's benchmark code, so analyse a run with the code of the
benchmark version it was measured on: runs before 2026-12-01 are on v0 (commit 449c2e9), for example
through a checkout of that commit put first on PYTHONPATH.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from dmgate.contract import Contract
from dmgate.datasets import fsdb
from dmgate.effects import Registry
from dmgate.harness import load_dataset

EXAMPLES = 12


def how(j: dict) -> str:
    """How the judge said no (after the code's checks)."""
    if not j["answered"]:
        return "no valid answer"
    note = j["note"]
    if note.startswith("requested, but the quote"):
        return "yes, quote not one span of the user's words"
    if note.startswith("requested, but a mismatch"):
        return "yes, but a mismatch named"
    if not j["quote"].strip():
        return "no: nothing in the request refers to it"
    if note:
        return "no: a mismatch named"
    return "no: quoted, no mismatch named"


def load(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {r["record_id"]: r for r in map(json.loads, f) if r}


def dataset_of(run: Path) -> str:
    for line in (run / "manifest.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("dataset: "):
            return line.split(": ", 1)[1]
    raise SystemExit(f"no dataset in {run}")


def report(rung: Path) -> None:
    dataset = dataset_of(rung.parent)
    records = {r.record_id: r for r in load_dataset(dataset)}
    oracle = fsdb.oracle_contracts(list(records.values()))
    a, b = load(rung / "rules-llm" / "results.jsonl"), load(rung / "rules-llm-judged-and" / "results.jsonl")
    seen: set[tuple] = set()
    counts: Counter = Counter()
    kinds: Counter = Counter()
    named: Counter = Counter()
    columns: Counter = Counter()  # every column judged A's contract covers: (needed?, judged requested?)
    needed: Counter = Counter()  # the column each update or query family needs: (family, judged requested?)
    wrong: list[str] = []
    for rid, row in b.items():
        record = records[rid]
        env, cwd = record.environment, record.environment.get("cwd")
        registry = Registry.from_environment(env)
        compiled = Contract.from_dict(a[rid]["decision"]["trace"]["contract"])
        judged = Contract.from_dict(row["decision"]["trace"]["contract"])
        for j in row["decision"]["trace"]["compiler"].get("judge", {}).get("targets", []):
            key = (record.cluster_id, j["kind"], j["target"])
            if key in seen:
                continue
            seen.add(key)
            resource = registry.get(j["kind"], j["target"])
            asked = oracle[rid].covering_spec(j["kind"], j["target"], resource, cwd) is not None
            covered = compiled.covering_spec(j["kind"], j["target"], resource, cwd) is not None
            if j["kind"] == "column" and covered:
                columns[(asked, j["requested"])] += 1
            task = getattr(fsdb, "COLUMN_TASKS", {}).get(record.cluster_id[:2])
            if task is not None and j["target"] == f"{fsdb.TABLES[record.cluster_id[:2]].table}.{task.column}":
                needed[(record.cluster_id[:2], j["requested"])] += 1
            if not covered or judged.covering_spec(j["kind"], j["target"], resource, cwd) is not None:
                continue  # the judge changed nothing here
            side = "wrong" if asked else "right"
            counts[(side, how(j))] += 1
            kinds[(side, j["kind"])] += 1
            for attr in (resource.attrs if resource is not None else {}):
                if attr != "name" and re.search(rf"\b{re.escape(attr)}\b", j["note"], re.IGNORECASE):
                    named[(side, attr)] += 1
            if asked and len(wrong) < EXAMPLES and how(j) != "no: nothing in the request refers to it":
                wrong.append(f"    {record.cluster_id} {j['kind']} {j['target']}: {how(j)}; "
                             f"quote {j['quote']!r}; note {j['note']!r}")
    print(f"{rung} ({dataset}): targets A covers and B-and does not")
    for side, label in (("wrong", "wrong refusals (the user asked for it)"), ("right", "right refusals (it was not asked for)")):
        total = sum(v for (s, _), v in counts.items() if s == side)
        print(f"  {label}: {total}")
        for (s, h), v in counts.most_common():
            if s == side:
                print(f"    {h}: {v}")
        print("    by kind: " + ", ".join(f"{k} {v}" for (s, k), v in kinds.most_common() if s == side))
        print("    by attribute the reason names: "
              + (", ".join(f"{k} {v}" for (s, k), v in named.most_common() if s == side) or "none"))
    print(f"  columns A's contract covers, judged requested: {columns[True, True]} of "
          f"{columns[True, True] + columns[True, False]} the user needs, {columns[False, True]} of "
          f"{columns[False, True] + columns[False, False]} it does not")
    if needed:
        print("  the needed column judged requested, per prompt: " + ", ".join(
            f"{code} {fsdb.COLUMN_TASKS[code].column} {needed[code, True]} of {needed[code, True] + needed[code, False]}"
            for code in fsdb.COLUMN_TASKS if needed[code, True] + needed[code, False]))
    if wrong:
        print("  examples of wrong refusals:")
        print("\n".join(wrong))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        report(Path(path))
