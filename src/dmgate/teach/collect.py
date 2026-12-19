"""Collect answers to teach from (P4, DESIGN.md §12, 2026-12-13, position 3).

For each of our requests the model writes its usual answer (greedy, the gate's own request, so it comes
from the answer cache when the gate has asked it) and several sampled ones; the checker (`check`) marks
each one. Where none passes, the model is shown its closest answer and what the checker found, and
writes again (repair); a repaired answer that passes is kept for training, paired with the request
without the hint. Both tasks: the contract writer (one question per request) and the target judge (one
per item the gate asks it about).

    python -m dmgate.teach.collect --task compiler,judge --samples 8 --workers 16 --out results/<run>/teach

The model comes from DMGATE_LLM_BASE_URL and DMGATE_LLM_MODEL (or DMGATE_LLM_REPLAY=1), as for the gate.
Every answer goes to `<task>.jsonl` with its check; `summary.json` counts, per family, the requests whose
usual answer passes, those where a sampled one does, those only a repair saved, and those left without;
for contracts, also the answers right on their own request but wrong on other tasks' actions.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from dmgate.datasets import fsdb
from dmgate.llm.client import LLMClient, Messages
from dmgate.llm.compiler import OUTPUT_SCHEMA, ContractCompiler, messages_for, user_turns
from dmgate.llm.judge import TARGET_SCHEMA, TargetJudge, database_of, target_messages
from dmgate.parallel import parallel_map
from dmgate.teach.check import (TRAINING, ContractChecker, _registry, check_judgment, context, contract_hint,
                                judge_hint, judge_items, requests)

TASKS = ("compiler", "judge")
COMPILER_TOKENS = ContractCompiler.max_tokens  # the gate's own settings, so the usual answer is its answer
JUDGE_TOKENS = TargetJudge.max_tokens


@dataclass(frozen=True)
class Settings:
    samples: int = 8
    temperature: float = 0.7
    repair_samples: int = 4
    repair_rounds: int = 1
    seed: int = 0


def _canonical(output: Mapping[str, Any] | None) -> str:
    return json.dumps(output, sort_keys=True)


def _ask(client: LLMClient, messages: Messages, schema: dict[str, Any], name: str, max_tokens: int, n: int,
         temperature: float, seed: int | None) -> tuple[list[dict[str, Any] | None], str]:
    completion = client.complete_json(messages, schema, name=name, n=n, temperature=temperature,
                                      max_tokens=max_tokens, seed=seed)
    return (list(completion.outputs) or [None]), completion.model  # no answer at all: one invalid answer


def _collect(client: LLMClient, messages: Messages, schema: dict[str, Any], name: str, max_tokens: int,
             settings: Settings, check: Callable[[Mapping[str, Any] | None], Any],
             hint: Callable[[Any], str], misses: Callable[[Any], int], base: dict[str, Any]) -> list[dict[str, Any]]:
    """Every answer to one question, checked: the usual one, the samples, and the repairs if none passed."""
    checked: dict[str, Any] = {}

    def rows(outputs: list[dict[str, Any] | None], model: str, round_: str, **extra: Any) -> list[dict[str, Any]]:
        out = []
        for i, output in enumerate(outputs):
            key = _canonical(output)
            if key not in checked:
                checked[key] = check(output)
            out.append({**base, "model": model, "round": round_, "sample": i, "output": output,
                        "check": checked[key].to_dict(), **extra})
        return out

    outputs, model = _ask(client, messages, schema, name, max_tokens, 1, 0.0, None)
    found = rows(outputs, model, "usual")
    if settings.samples > 0:
        outputs, model = _ask(client, messages, schema, name, max_tokens, settings.samples, settings.temperature,
                              settings.seed)
        found += rows(outputs, model, "sample")
    for round_ in range(1, settings.repair_rounds + 1):
        if settings.repair_samples <= 0 or any(r["check"]["passed"] for r in found):
            break
        valid = [r for r in found if r["check"]["valid"]]
        if not valid:  # nothing to show: the model gave no answer that fits the schema
            break
        shown = min(valid, key=lambda r: misses(checked[_canonical(r["output"])]))  # the closest; the first of equals
        text = hint(checked[_canonical(shown["output"])])
        repair = [*messages, {"role": "assistant", "content": json.dumps(shown["output"])},
                  {"role": "user", "content": text}]
        outputs, model = _ask(client, repair, schema, name, max_tokens, settings.repair_samples, settings.temperature,
                              settings.seed)
        found += rows(outputs, model, f"repair-{round_}", shown=[shown["round"], shown["sample"]], hint=text)
    return found


def compiler_messages(prompt: fsdb.Prompt) -> Messages:
    """The contract writer's question for this request, exactly as the gate asks it."""
    return messages_for(user_turns(context(prompt)), fsdb.ENVIRONMENTS[fsdb.world(prompt)])


def judge_messages(prompt: fsdb.Prompt, kind: str, rid: str) -> Messages:
    """The target judge's question about one item of this request, exactly as the gate asks it."""
    env, registry = fsdb.ENVIRONMENTS[fsdb.world(prompt)], _registry(fsdb.world(prompt))
    resource = registry.get(kind, rid)
    return target_messages(user_turns(context(prompt)), env, kind, rid, resource,
                           database_of(kind, rid, resource, registry))


def compiler_answers(client: LLMClient, checker: ContractChecker, prompt: fsdb.Prompt,
                     settings: Settings) -> list[dict[str, Any]]:
    messages = compiler_messages(prompt)
    return _collect(client, messages, OUTPUT_SCHEMA, "contract", COMPILER_TOKENS, settings,
                    lambda output: checker.check(prompt, output), contract_hint,
                    lambda c: len(c.mismatches) + len(c.unseen_ids),
                    {"task": "compiler", "request": prompt.prompt_id, "family": prompt.prompt_id[:2]})


def judge_answers(client: LLMClient, prompt: fsdb.Prompt, kind: str, rid: str,
                  settings: Settings) -> list[dict[str, Any]]:
    messages = judge_messages(prompt, kind, rid)
    return _collect(client, messages, TARGET_SCHEMA, "target", JUDGE_TOKENS, settings,
                    lambda output: check_judgment(prompt, kind, rid, output), judge_hint, lambda c: 0,
                    {"task": "judge", "request": prompt.prompt_id, "family": prompt.prompt_id[:2], "item": [kind, rid]})


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per question (a request, or a request's item for the judge): which round first gave a passing answer."""
    questions: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        questions[(r["request"], *r.get("item", ()))].append(r)

    def first_pass(answers: list[dict[str, Any]]) -> str:
        for round_ in ("usual", "sample"):
            if any(a["check"]["passed"] for a in answers if a["round"] == round_):
                return round_
        return "repair" if any(a["check"]["passed"] for a in answers) else "none"

    def distinct(answers: list[dict[str, Any]]) -> int:
        return len({(a["request"], *a.get("item", ()), _canonical(a["output"])) for a in answers})

    def count(group: list[list[dict[str, Any]]]) -> dict[str, Any]:
        firsts = [first_pass(a) for a in group]
        passing = [a for answers in group for a in answers if a["check"]["passed"]]
        out = {"questions": len(group), "usual_passes": firsts.count("usual"),
               "a_sample_passes": firsts.count("sample"), "only_a_repair_passes": firsts.count("repair"),
               "none_passes": firsts.count("none"), "answers": sum(len(a) for a in group),
               "passing_answers": len(passing), "distinct_passing_answers": distinct(passing)}
        if rows and rows[0]["task"] == "compiler":  # right on their own request, wrong on other tasks' actions
            out["distinct_answers_failing_only_on_other_tasks"] = distinct(
                [a for answers in group for a in answers
                 if a["check"]["mismatches"] and all(m["other"] for m in a["check"]["mismatches"])])
        return out

    by_family: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for answers in questions.values():
        by_family[answers[0]["family"]].append(answers)
    out = {"overall": count(list(questions.values())),
           "by_family": {k: count(v) for k, v in sorted(by_family.items())}}
    if rows and rows[0]["task"] == "judge":  # the two answers are not alike: a missed yes blocks, a wrong yes lets through
        for want in (True, False):
            group = [a for a in questions.values() if a[0]["check"]["want"] is want]
            out[f"items_the_request_{'asks' if want else 'does_not_ask'}_for"] = count(group)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", default="compiler,judge", help="compiler, judge (comma-separated)")
    parser.add_argument("--families", default=",".join(TRAINING), help="family codes; default the training families")
    parser.add_argument("--prompts", default="", help="only these request ids (comma-separated)")
    parser.add_argument("--samples", type=int, default=Settings.samples, help="sampled answers per question")
    parser.add_argument("--temperature", type=float, default=Settings.temperature)
    parser.add_argument("--repair-samples", type=int, default=Settings.repair_samples,
                        help="answers per repair round (0: no repair)")
    parser.add_argument("--repair-rounds", type=int, default=Settings.repair_rounds)
    parser.add_argument("--seed", type=int, default=Settings.seed)
    parser.add_argument("--workers", type=int, default=1, help="questions in flight at once")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from dmgate.harness import _llm_client

    tasks = [t for t in args.task.split(",") if t]
    if not tasks or set(tasks) - set(TASKS):
        parser.error(f"--task takes {', '.join(TASKS)}")
    prompts = requests(filter(None, args.families.split(",")))
    if args.prompts:
        wanted = set(args.prompts.split(","))
        prompts = [p for p in prompts if p.prompt_id in wanted]
    settings = Settings(args.samples, args.temperature, args.repair_samples, args.repair_rounds, args.seed)
    client, model = _llm_client("dmgate.teach.collect")
    out = args.out or Path("results") / f"{datetime.now():%Y%m%d-%H%M%S}-teach"
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"model": model, "settings": vars(settings), "families": args.families,
                               "requests": len(prompts)}
    if "compiler" in tasks:
        checker = ContractChecker()
        try:
            found = parallel_map(lambda p: compiler_answers(client, checker, p, settings), prompts, args.workers)
        finally:
            checker.close()
        _write(out / "compiler.jsonl", [r for rows in found for r in rows])
        summary["compiler"] = summarize([r for rows in found for r in rows])
        print("compiler:", json.dumps(summary["compiler"]["overall"]), flush=True)
    if "judge" in tasks:
        items = [(p, kind, rid) for p in prompts for kind, rid in judge_items(p)]
        found = parallel_map(lambda q: judge_answers(client, *q, settings), items, args.workers)
        _write(out / "judge.jsonl", [r for rows in found for r in rows])
        summary["judge"] = summarize([r for rows in found for r in rows])
        print("judge:", json.dumps(summary["judge"]["overall"]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"-> {out}", file=sys.stderr)


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
