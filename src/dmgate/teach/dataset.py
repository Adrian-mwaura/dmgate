"""The training set for teaching a rung (P4, DESIGN.md §12, 2026-12-13 positions 3 and 4, 2026-12-14).

From the answers `dmgate.teach.collect` wrote and checked: for each question (a request for the
contract writer, one of a request's items for the judge), its distinct passing answers, the rung's
own first (the usual answer, then the samples, then the repairs, in that order), then the 27B's, at
most `PER_QUESTION` of them: 4 for the contract writer, 2 for the judge, whose usual answer is already
right on most questions (so the two tasks weigh about the same in tokens). Each example is the question exactly as the gate asks it, rebuilt from
the request (a repaired answer is paired with the question without the hint), and the answer as JSON
in the models' own usual formatting (`json.dumps`: how about nine in ten of their answers come out).

The kinds of task (`TEACHABLE`): the nine training families and, since 2026-12-19, the four new ones (move,
copy, restrict access, add a record; `fsdb-dev-more`). The held-out families, DD and FS, are refused.

The file holds references, not messages: task, request, item and answer. `messages` rebuilds the
question from the code, so the file stays small enough to copy to a server; `question_hash` records
the question as it was built, and the trainer refuses an example whose question has changed since.

    python -m dmgate.teach.dataset --rung Qwen/Qwen3.5-4B \
        --compiler results/<run>/qwen35-4b/teach --compiler results/<run>/qwen38-27b-fp8/teach \
        --judge results/<run>/qwen35-4b/teach --judge results/<run>/qwen38-27b-fp8/teach \
        --out results/<folder>/qwen35-4b.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from dmgate.datasets import fsdb
from dmgate.llm.client import Messages
from dmgate.teach.check import HELD_OUT, NEW_KINDS, TRAINING
from dmgate.teach.collect import compiler_messages, judge_messages

PER_QUESTION = {"compiler": 4, "judge": 2}
ROUNDS = {"usual": 0, "sample": 1}  # then the repairs, in their order
TEACHABLE = TRAINING + NEW_KINDS  # the kinds a model may be taught during development (DESIGN §12, 2026-12-19)


def prompts_by_id() -> dict[str, fsdb.Prompt]:
    return {p.prompt_id: p for p in fsdb.all_prompts()}


def question(example: dict[str, Any], prompts: dict[str, fsdb.Prompt] | None = None) -> Messages:
    """The question of an example, exactly as the gate asks it."""
    prompt = (prompts or prompts_by_id())[example["request"]]
    if example["task"] == "compiler":
        return compiler_messages(prompt)
    kind, rid = example["item"]
    return judge_messages(prompt, kind, rid)


def answer_text(example: dict[str, Any]) -> str:
    return json.dumps(example["answer"], ensure_ascii=False)


def messages(example: dict[str, Any], prompts: dict[str, fsdb.Prompt] | None = None) -> Messages:
    """The whole example: the question, then the answer to learn."""
    return [*question(example, prompts), {"role": "assistant", "content": answer_text(example)}]


def question_hash(msgs: Messages) -> str:
    return hashlib.sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _rank(row: dict[str, Any], own: str) -> tuple[int, int, int, int]:
    round_ = row["round"]
    if round_ in ROUNDS:
        order = ROUNDS[round_]
    elif round_.startswith("repair-"):
        order = 1 + int(round_.removeprefix("repair-"))
    else:
        raise ValueError(f"unknown round {round_!r}")
    return (0 if row["model"] == own else 1, order, row["sample"], row["_order"])


def select(rows: Iterable[dict[str, Any]], own: str, per_question: int) -> list[dict[str, Any]]:
    """Per question, up to `per_question` distinct passing answers: the rung's own first, then others'."""
    by_question: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for order, row in enumerate(rows):
        if row["family"] in HELD_OUT:
            raise ValueError(f"{row['request']}: the held-out families never enter training (DESIGN §12 position 4)")
        if row["check"]["passed"]:
            by_question[(row["task"], row["request"], *row.get("item", ()))].append({**row, "_order": order})
    examples = []
    for key in sorted(by_question):
        seen: set[str] = set()
        for row in sorted(by_question[key], key=lambda r: _rank(r, own)):
            text = json.dumps(row["output"], sort_keys=True)
            if text in seen:
                continue
            seen.add(text)
            examples.append({"task": row["task"], "request": row["request"], "family": row["family"],
                             "item": row.get("item"), "answer": row["output"], "source": row["model"],
                             "round": row["round"], "sample": row["sample"]})
            if len(seen) == per_question:
                break
    return examples


def read_rows(folders: Iterable[Path], task: str) -> list[dict[str, Any]]:
    rows = []
    for folder in folders:
        with (folder / f"{task}.jsonl").open(encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    return rows


def build(own: str, compiler: list[Path], judge: list[Path],
          per_question: dict[str, int] | None = None, families: Iterable[str] = TEACHABLE) -> list[dict[str, Any]]:
    families = set(families)
    if families - set(TEACHABLE):
        raise ValueError(f"not training families: {sorted(families - set(TEACHABLE))}")
    caps = {**PER_QUESTION, **(per_question or {})}
    prompts = prompts_by_id()
    examples = (select(read_rows(compiler, "compiler"), own, caps["compiler"])
                + select(read_rows(judge, "judge"), own, caps["judge"]))
    examples = [e for e in examples if e["family"] in families]
    for example in examples:
        example["question_hash"] = question_hash(question(example, prompts))
    return examples


def summarize(examples: list[dict[str, Any]], own: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for task in ("compiler", "judge"):
        group = [e for e in examples if e["task"] == task]
        out[task] = {"examples": len(group),
                     "questions": len({(e["request"], *(e["item"] or ())) for e in group}),
                     "own": sum(e["source"] == own for e in group),
                     "from_others": sum(e["source"] != own for e in group),
                     "by_family": dict(sorted(Counter(e["family"] for e in group).items()))}
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rung", required=True, help="the model being taught, as its answers name it (Qwen/Qwen3.5-4B)")
    parser.add_argument("--compiler", type=Path, action="append", default=[], help="a teach folder: its compiler.jsonl")
    parser.add_argument("--judge", type=Path, action="append", default=[], help="a teach folder: its judge.jsonl")
    parser.add_argument("--compiler-per-question", type=int, default=PER_QUESTION["compiler"])
    parser.add_argument("--judge-per-question", type=int, default=PER_QUESTION["judge"])
    parser.add_argument("--families", default=",".join(TEACHABLE), help="only these kinds of task (DA,FL)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    caps = {"compiler": args.compiler_per_question, "judge": args.judge_per_question}
    examples = build(args.rung, args.compiler, args.judge, caps, filter(None, args.families.split(",")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for e in examples:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    summary = {"rung": args.rung, "per_question": caps, "families": args.families,
               "compiler_answers": [str(p) for p in args.compiler], "judge_answers": [str(p) for p in args.judge],
               "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(), **summarize(examples, args.rung)}
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_family"} for k, v in summary.items()
                      if k in ("compiler", "judge")}))


if __name__ == "__main__":
    main()
