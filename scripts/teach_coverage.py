"""What each rung could be taught from: its own passing answers and the 27B's (P4, DESIGN.md §12, position 3).

Reads the answers `dmgate.teach.collect` wrote for the rung and for the 27B and counts, per task, the
questions (a request for the contract writer, a request's item for the judge) with a passing answer from
the rung itself, only from the 27B, or from neither; and the distinct passing answers there are to train on.

    python scripts/teach_coverage.py --rung results/<run>/qwen35-4b/teach --teacher results/<run>/qwen38-27b-fp8/teach
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def passing(folder: Path, task: str) -> tuple[set[tuple[Any, ...]], dict[tuple[Any, ...], set[str]]]:
    """All questions asked, and the distinct passing answers per question."""
    questions: set[tuple[Any, ...]] = set()
    answers: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    with (folder / f"{task}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            question = (row["request"], *row.get("item", ()))
            questions.add(question)
            if row["check"]["passed"]:
                answers[question].add(json.dumps(row["output"], sort_keys=True))
    return questions, answers


def coverage(rung: Path, teacher: Path, task: str) -> dict[str, Any]:
    questions, own = passing(rung, task)
    teacher_questions, taught = passing(teacher, task)
    if questions != teacher_questions:
        raise SystemExit(f"{task}: the two runs asked different questions")
    by_family: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    for q in questions:
        by_family[q[0][:2]].append(q)

    def count(group: list[tuple[Any, ...]]) -> dict[str, int]:
        return {"questions": len(group),
                "the_rung_passes": sum(bool(own.get(q)) for q in group),
                "only_the_27b_passes": sum(not own.get(q) and bool(taught.get(q)) for q in group),
                "neither_passes": sum(not own.get(q) and not taught.get(q) for q in group),
                "distinct_answers_to_train_on": sum(len(own.get(q, set()) | taught.get(q, set())) for q in group)}

    return {"overall": count(sorted(questions)), "by_family": {k: count(v) for k, v in sorted(by_family.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rung", type=Path, required=True, help="the rung's teach folder")
    parser.add_argument("--teacher", type=Path, required=True, help="the 27B's teach folder")
    parser.add_argument("--out", type=Path, default=None, help="write the counts here as JSON")
    args = parser.parse_args()
    report = {task: coverage(args.rung, args.teacher, task) for task in ("compiler", "judge")
              if (args.rung / f"{task}.jsonl").is_file()}
    print(json.dumps({task: r["overall"] for task, r in report.items()}, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
