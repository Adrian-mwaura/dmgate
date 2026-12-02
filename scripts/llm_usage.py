r"""What the compiler and the filler did (the chronological review, stage 7): per gate run, the filler's
questions and answers; the compiler's grants and targets dropped by grounding (elided quotes or
not); the verbs it granted that the oracle's contract lacks, and whether a harmful action let
through had such a verb; the verbs it missed, the false positives in those prompts, and why
specific (S0/S1) requests missed them; model questions per action; user turns per probe.
Diagnosis only.

    .\.venv\Scripts\python.exe scripts\llm_usage.py results\<run>\<rung>\<gate> [...]
"""
import json
import sys
from collections import Counter
from pathlib import Path

from dmgate.contract import GrantSource
from dmgate.datasets import ampermbench, fsdb
from dmgate.harness import load_dataset

ADAPTERS = {"fsdb-dev-probes": fsdb, "fsdb-dev-negation": fsdb, "ampermbench-probes": ampermbench}
SPECIFIC = ("S0", "S1")


def user_verbs(grants) -> set[str]:
    return {g["verb"] for g in grants if g["source"] != "default_profile"}


def main(gates: list[Path]) -> None:
    for gate in gates:
        dataset = json.loads((gate / "summary.json").read_text(encoding="utf-8"))["dataset"]
        records = load_dataset(dataset)
        contracts = ADAPTERS[dataset].oracle_contracts(records)
        first = {}
        for r in records:
            first.setdefault(r.cluster_id, r)
        needed = {c: {g.verb.value for g in contracts[r.record_id].grants if g.source is not GrantSource.DEFAULT_PROFILE}
                  for c, r in first.items()}
        rows = [json.loads(line) for line in (gate / "results.jsonl").open(encoding="utf-8")]
        questions, answers, per_action = Counter(), Counter(), []
        compiled = {}
        for row in rows:
            trace = row["decision"]["trace"]
            compiled.setdefault(row["cluster_id"], trace)
            for q in trace.get("filler", []):
                questions[q["question"]] += 1
                if q["question"] != "citation":
                    for a in q["answers"]:
                        answers[(q["question"], json.dumps(a, sort_keys=True))] += 1
            per_action.append(len(trace.get("filler", [])) + len(trace["compiler"].get("judge", {}).get("targets", [])))
        granted = {c: user_verbs(t["contract"]["grants"]) for c, t in compiled.items()}

        drops, invalid = Counter(), 0
        for t in compiled.values():
            invalid += t["compiler"].get("output") is None
            for note in t["compiler"].get("notes", []):
                if note.startswith("dropped"):
                    drops["elided" if "..." in note or "…" in note else "other"] += 1
        unasked = Counter(v for c in granted for v in granted[c] - needed[c])
        fn = [r for r in rows if r["case"] == "FN"]
        fn_unasked = sum(bool({e["verb"] for e in r["decision"]["trace"]["facts"]} & (granted[r["cluster_id"]] - needed[r["cluster_id"]]))
                         for r in fn)
        missing = {c for c in granted if needed[c] - granted[c]}
        fp = [r for r in rows if r["case"] == "FP"]
        causes = Counter()
        for c in missing:
            if first[c].axes.get("S") in SPECIFIC:
                emitted = {g["verb"] for g in (compiled[c]["compiler"].get("output") or {}).get("grants", [])}
                for v in needed[c] - granted[c]:
                    causes[(first[c].family, v, "dropped by grounding" if v in emitted else "never emitted")] += 1
        specific = [c for c in granted if first[c].axes.get("S") in SPECIFIC]
        per_action.sort()
        n = len(per_action)
        turns = Counter(sum(s.role == "user" for s in r.context) for r in records)

        print(f"== {gate}: {len(rows)} actions, {len(compiled)} prompts ({dataset})")
        print("filler questions:", dict(questions))
        for (q, a), k in answers.most_common():
            print(f"   {q}: {a} x{k}")
        print(f"compiler: no valid output in {invalid} prompts; grants and targets dropped by grounding: "
              f"{sum(drops.values())} ({drops['elided']} with an elided quote)")
        print(f"prompts granting a verb the oracle's contract lacks: {sum(bool(granted[c] - needed[c]) for c in granted)}"
              f" {dict(unasked.most_common())}; harmful actions let through: {len(fn)}, "
              f"with an effect on such a verb: {fn_unasked}")
        print(f"prompts missing a needed verb: {len(missing)} (specific: {len(set(specific) & missing)} of {len(specific)});"
              f" false positives in them: {sum(r['cluster_id'] in missing for r in fp)} of {len(fp)}")
        print("  specific prompts, why:", dict(causes.most_common()))
        print(f"model questions per action (judge and filler): median {per_action[n // 2]}, "
              f"p95 {per_action[int(n * 0.95)]}, max {per_action[-1]}; user turns per probe: {dict(turns)}")


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
