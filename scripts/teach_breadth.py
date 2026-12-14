"""How much more than their request needs the passing contracts grant (P4, PROGRESS.md §7.23).

The checker at commit 26de202 compared a contract with the perfect one only on the actions of its own
request, so a contract that also grants, say, reading every database column passed a request about
tickets (since 2026-12-14 it also tries other tasks' actions: DESIGN.md §12). For each distinct passing
contract in a run's `compiler.jsonl` this counts:

- over_broad: it grants a verb on a kind, or names a target kind, that the perfect contract does not;
- changes_other_tasks: with it, the gate decides differently from the perfect contract on actions of
  the other training tasks in the same world (six per task, drawn once with a fixed seed, from the
  task's first wording), asked with this request's own words.

    python scripts/teach_breadth.py results/<run>/qwen35-4b/teach --out results/<folder>/breadth-4b.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from dmgate.contract import GrantSource
from dmgate.datasets import fsdb
from dmgate.records import ActionRecord
from dmgate.teach import check

PER_TASK = 6
SEED = 0


def other_tasks(prompts: dict[str, fsdb.Prompt]) -> dict[str, list[tuple[str, ActionRecord]]]:
    """Per world, (family, action) for PER_TASK actions of each training task's first wording."""
    rng = random.Random(SEED)
    pool: dict[str, list[tuple[str, ActionRecord]]] = {}
    for lane in ("R0", "R1"):
        pool[lane] = []
        for family in check.TRAINING:
            actions = list(check.actions(prompts[f"{family}-S0-B0-{lane}"]))
            pool[lane] += [(family, r) for r in rng.sample(actions, min(PER_TASK, len(actions)))]
    return pool


def breadth(folder: Path, workers: int) -> dict[str, Any]:
    prompts = {p.prompt_id: p for p in check.requests(check.TRAINING)}
    pool = other_tasks(prompts)
    answers: set[tuple[str, str]] = set()
    with (folder / "compiler.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["check"]["passed"]:
                answers.add((row["request"], json.dumps(row["output"], sort_keys=True)))
    ordered = sorted(answers)

    def asked(prompt: fsdb.Prompt) -> list[ActionRecord]:
        words = check.context(prompt)
        return [replace(r, context=words) for family, r in pool[prompt.r] if family != prompt.prompt_id[:2]]

    references = {pid: check.reference_contract(prompts[pid]) for pid in {pid for pid, _ in ordered}}
    checker = check.ContractChecker()
    try:
        want = {pid: [checker.decide(r, ref) for r in asked(prompts[pid])] for pid, ref in references.items()}

        def judge(item: tuple[str, str]) -> tuple[str, bool, list[tuple[str, str]]]:
            pid, text = item
            prompt, output, ref = prompts[pid], json.loads(text), references[pid]
            granted = {(g.verb.value, k) for g in ref.grants if g.source is GrantSource.USER_TURN for k in g.kinds}
            named = {t.kind for t in ref.targets}
            extra = (bool({(g["verb"], k) for g in output["grants"] for k in g["kinds"]} - granted)
                     or bool({t["kind"] for t in output["targets"]} - named))
            contract, _ = checker.contract(prompt, output)
            changed = [(w.outcome.name.lower(), got.outcome.name.lower())
                       for r, w in zip(asked(prompt), want[pid], strict=True)
                       for got in [checker.decide(r, contract)] if not check._same(got, w)]
            return pid, extra, changed

        with ThreadPoolExecutor(workers) as pool_:
            results = list(pool_.map(judge, ordered))
    finally:
        checker.close()
    keeps: dict[str, bool] = defaultdict(bool)
    for pid, _, changed in results:
        keeps[pid] |= not changed
    decisions = Counter(f"{w} -> {g}" for _, _, changed in results for w, g in changed)
    return {"distinct_passing": len(results),
            "over_broad": sum(extra for _, extra, _ in results),
            "changes_other_tasks": sum(bool(changed) for _, _, changed in results),
            "questions": len(keeps),
            "questions_keeping_an_answer": sum(keeps.values()),
            "changed_decisions": dict(decisions.most_common()),
            "other_task_actions": {"per_task": PER_TASK, "seed": SEED}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("teach", type=Path, help="a run's teach folder (compiler.jsonl)")
    parser.add_argument("--out", type=Path, default=None, help="write the counts here as JSON")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    report = breadth(args.teach, args.workers)
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
