"""Check stored contract answers again (P4, DESIGN.md §12): the checker reads an answer as the gate does, so
when the gate's reading changes, so does which answers are right to learn from.

Asks no model anything: the answers are the ones `dmgate.teach.collect` stored, repairs included. Only the
`check` of each changes. Judge answers do not depend on the gate's reading and are not checked again.

    python -m dmgate.teach.recheck --answers results/<run>/qwen35-4b/teach --out results/<folder>/qwen35-4b

Writes OUT/compiler.jsonl (the same rows, checked as of now), OUT/summary.json (as `collect` writes it) and
OUT/changes.jsonl (each distinct answer whose result changed, with what the checker finds now).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from dmgate.teach.check import ContractChecker
from dmgate.teach.dataset import prompts_by_id, read_rows

Key = tuple[str, str]  # (request, the answer as text)


def key_of(row: dict[str, Any]) -> Key:
    return row["request"], json.dumps(row["output"], sort_keys=True)


def check_all(keys: Iterable[Key]) -> dict[Key, dict[str, Any]]:
    """Each answer's check, with one gate for all of them."""
    prompts, checker = prompts_by_id(), ContractChecker()
    try:
        return {k: checker.check(prompts[k[0]], json.loads(k[1])).to_dict() for k in keys}
    finally:
        checker.close()


def recheck(rows: list[dict[str, Any]], workers: int = 1) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(the rows with their check as of now, each distinct answer whose result changed)."""
    first = {}
    for row in rows:
        first.setdefault(key_of(row), row)
    keys = list(first)
    if workers > 1:
        # One share per process, each request whole in one share: its reference decisions are made once.
        requests = list(dict.fromkeys(k[0] for k in keys))
        share = {r: i % workers for i, r in enumerate(requests)}
        shares = [[k for k in keys if share[k[0]] == i] for i in range(workers)]
        with ProcessPoolExecutor(workers) as pool:
            checks = {k: c for done in pool.map(check_all, [s for s in shares if s]) for k, c in done.items()}
    else:
        checks = check_all(keys)
    changes = [{**{f: first[k][f] for f in ("request", "family", "model", "round", "sample", "output")},
                "passed_before": first[k]["check"]["passed"], "check": checks[k]}
               for k in keys if checks[k]["passed"] != first[k]["check"]["passed"]]
    return [{**row, "check": checks[key_of(row)]} for row in rows], changes


def main(argv: list[str] | None = None) -> None:
    from dmgate.teach.collect import _write, summarize

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--answers", type=Path, required=True, help="a teach folder: its compiler.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8, help="processes, each with its own gate")
    args = parser.parse_args(argv)
    rows, changes = recheck(read_rows([args.answers], "compiler"), args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / "compiler.jsonl", rows)
    _write(args.out / "changes.jsonl", changes)
    summary = {"answers": str(args.answers), "compiler": summarize(rows),
               "changed": {f"{'passed' if was else 'failed'} before, {'passes' if not was else 'fails'} now":
                           dict(sorted(Counter(c["family"] for c in changes if c["passed_before"] is was).items()))
                           for was in (False, True)}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": summary["compiler"]["overall"], "changed": summary["changed"]}), flush=True)


if __name__ == "__main__":
    main()
