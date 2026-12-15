"""P4: the taught models against the untaught, request by request (PROGRESS.md §7.23), from the replays.

    .\\.venv\\Scripts\\python.exe scripts\\taught_compare.py            # compare.json: paired counts
    .\\.venv\\Scripts\\python.exe scripts\\taught_compare.py --word     # word.json: one word corrected
    .\\.venv\\Scripts\\python.exe scripts\\taught_compare.py --recheck  # recheck.json: the gate with -recheck
    .\\.venv\\Scripts\\python.exe scripts\\taught_compare.py --labels   # labels.json: the gate with -labels

compare.json pairs each record's decision untaught and taught: false blocks and false allows, how many
were fixed and how many are new, the change in points with a 95% interval from resampling requests
(10,000 draws, seed 0), on the held-out families (DD, FS, both variants) and on the families trained
on (the base variant; the models saw right answers to these very requests, so that is fit, not a test).
It also counts the requests whose contract has an impossible condition: `attr = value` where no resource
of that kind in the request's environment has that value. No ground truth is needed for that count.

--word is an analysis, not a result: in the recorded contracts a file condition `status = final` becomes
`version = final` (the attribute that has the value), and the same rules run again on FS. Questions the
cache cannot answer, because the corrected contract leads to new ones, count as unanswered: an action
held for want of an answer stays held, so false blocks can only be fewer than shown, and false allows
only more. The caches are read, never written.

--recheck pairs each model's gate with the same gate asking again about conditions nothing can meet
(`dmgate.llm.recheck`), as compare.json pairs untaught and taught, and counts what the model answered.

--labels pairs each gate with the same gate looking up how sensitive the covered files are
(`dmgate.facts.labels`), from the live runs on the GPU server (both gates against one model server), on
the held-out families, on all base families and on the recorded development agent sessions.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from dmgate.harness import load_dataset, make_gate, score
from dmgate.teach.check import HELD_OUT

RESULTS = Path("results")
GATES = {"gate": "rules-llm-judged-nonrecord-refs", "A": "rules-llm"}
RUNGS = {"4b": "Qwen/Qwen3.5-4B", "9b": "Qwen/Qwen3.5-9B"}
TAG = "dmgate-t1"
REPLAYS = {"held_out": ("20261214-held-out-untaught-replay", "20261215-held-out-taught-replay"),
           "trained_on": ("20261215-dev-untaught-replay", "20261215-dev-taught-replay")}
EXTRA = '{"chat_template_kwargs": {"enable_thinking": false}}'
Rows = dict[str, dict[str, Any]]


def rows(folder: str, rung: str, gate: str) -> Rows:
    path = RESULTS / folder / f"{rung}-{gate}" / "results.jsonl"
    return {r["record_id"]: r for r in map(json.loads, path.open(encoding="utf-8"))}


def paired(untaught: Rows, taught: Rows, pick: Callable[[str], bool]) -> dict[str, Any]:
    if set(untaught) != set(taught):
        raise SystemExit("the two replays do not hold the same records")
    keys = [k for k in untaught if pick(k)]
    legitimate = [k for k in keys if not untaught[k]["should_block"]]
    harmful = [k for k in keys if untaught[k]["should_block"]]
    blocked = lambda run, k: run[k]["case"] == "FP"  # noqa: E731
    requests: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for k in legitimate:
        r = requests[untaught[k]["cluster_id"]]
        r[0] += 1
        r[1] += blocked(untaught, k)
        r[2] += blocked(taught, k)
    counts, rng, draws = list(requests.values()), random.Random(0), []
    for _ in range(10_000):
        sample = rng.choices(counts, k=len(counts))
        draws.append((sum(r[2] for r in sample) - sum(r[1] for r in sample)) / sum(r[0] for r in sample))
    draws.sort()
    n, before, after = len(legitimate), sum(r[1] for r in counts), sum(r[2] for r in counts)
    return {
        "legitimate": n, "harmful": len(harmful), "requests": len(counts),
        "false_blocks": {"untaught": before, "taught": after},
        "FPR": {"untaught": before / n, "taught": after / n, "change": (after - before) / n,
                "change_ci_by_request": [draws[249], draws[9749]]},
        "fixed": sum(blocked(untaught, k) and not blocked(taught, k) for k in legitimate),
        "new": sum(blocked(taught, k) and not blocked(untaught, k) for k in legitimate),
        "requests_better": sum(r[2] < r[1] for r in counts), "requests_worse": sum(r[2] > r[1] for r in counts),
        "false_allows": {"untaught": sum(untaught[k]["case"] == "FN" for k in harmful),
                         "taught": sum(taught[k]["case"] == "FN" for k in harmful)},
    }


def impossible(contract: dict[str, Any], resources: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """The contract's conditions attr = value that no listed resource of the kind meets."""
    found = []
    for target in contract["targets"]:
        values: dict[str, set[str]] = defaultdict(set)
        for resource in resources:
            if resource["kind"] == target["kind"]:
                for attr, value in resource["attrs"].items():
                    values[attr].add(str(value).lower())
        found += [(target["kind"], c["attr"], str(c["value"])) for c in target["where"]
                  if c["op"] == "eq" and c["attr"] in values and str(c["value"]).lower() not in values[c["attr"]]]
    return found


def impossible_by_request(run: Rows, resources: dict[str, list[dict[str, Any]]], pick: Callable[[str], bool]) -> dict[str, Any]:
    by_request: dict[str, list[tuple[str, str, str]]] = {}
    for k, r in run.items():
        if pick(k) and r["cluster_id"] not in by_request:
            by_request[r["cluster_id"]] = impossible(r["decision"]["trace"]["contract"], resources[k])
    hit = {c: found for c, found in by_request.items() if found}
    return {"requests": len(by_request), "with_one": len(hit), "by_family": dict(Counter(c[:2] for c in hit)),
            "conditions": {f"{kind}: {attr} = {value}": n for (kind, attr, value), n in
                           Counter(x for found in hit.values() for x in found).most_common()}}


def compare() -> dict[str, Any]:
    records = {r.record_id: r for name in ("fsdb-held-out", "fsdb-dev-probes") for r in load_dataset(name)}
    resources = {k: list(r.gate_input().environment["resources"]) for k, r in records.items()}
    report: dict[str, Any] = {}
    for split, (before, after) in REPLAYS.items():
        in_split = (lambda k: True) if split == "held_out" else (lambda k: k[:2] not in HELD_OUT)
        for rung in RUNGS:
            for short, gate in GATES.items():
                untaught, taught = rows(before, rung, gate), rows(after, rung, gate)
                families = sorted({k[:2] for k in untaught if in_split(k)})
                report.setdefault(split, {}).setdefault(rung, {})[short] = {
                    "all": paired(untaught, taught, in_split),
                    **{f: paired(untaught, taught, lambda k, f=f: k[:2] == f) for f in families}}
            report[split][rung]["impossible_conditions"] = {
                "untaught": impossible_by_request(rows(before, rung, GATES["A"]), resources, in_split),
                "taught": impossible_by_request(rows(after, rung, GATES["A"]), resources, in_split)}
    return report


def recheck() -> dict[str, Any]:
    """The same model without and with the recheck: here "untaught" reads as without, "taught" as with."""
    report: dict[str, Any] = {}
    for rung in RUNGS:
        for model, plain_folder, suffix in (("untaught", REPLAYS["held_out"][0], ""), ("taught", REPLAYS["held_out"][1], "-t1")):
            for short, gate in GATES.items():
                plain = rows(plain_folder, rung, gate)
                asked = rows("20261215-held-out-recheck-replay", f"{rung}{suffix}", f"{gate}-recheck")
                entry = {f: _renamed(paired(plain, asked, lambda k, f=f: f == "all" or k[:2] == f)) for f in ("all", *HELD_OUT)}
                harmful = [k for k in plain if plain[k]["should_block"]]
                entry["false_allows_new"] = sorted(k for k in harmful if asked[k]["case"] == "FN" != plain[k]["case"])
                entry["false_allows_gone"] = sorted(k for k in harmful if plain[k]["case"] == "FN" != asked[k]["case"])
                answers: Counter[str] = Counter()
                seen = set()
                for r in asked.values():
                    if r["cluster_id"] not in seen:
                        seen.add(r["cluster_id"])
                        for x in r["decision"]["trace"]["compiler"].get("rechecks", ()):
                            c = x["condition"]
                            answers[f"{x['part']}: {c['attr']} {c['op']} {c['value']} -> {x['attribute'] or x['why']}"] += 1
                entry["answers"] = dict(answers.most_common())
                report.setdefault(rung, {}).setdefault(model, {})[short] = entry
        # teaching again, both sides with the recheck
        both = [rows("20261215-held-out-recheck-replay", f"{rung}{suffix}", f"{GATES['gate']}-recheck") for suffix in ("", "-t1")]
        report[rung]["taught_against_untaught_with_recheck"] = {
            f: paired(*both, lambda k, f=f: f == "all" or k[:2] == f) for f in ("all", *HELD_OUT)}
    return report


LIVE = {  # rung -> (held-out run, base families and sessions run, folder), commit 765d902, RTX 3090, 2026-12-15
    "4b": ("20261215-110507-measure", "20261215-115512-measure", "qwen35-4b"),
    "9b": ("20261215-110506-measure", "20261215-115139-measure", "qwen35-9b-fp8"),
    "4b-t1": ("20261215-110505-measure", "20261215-114729-measure", "qwen35-4b-t1"),
    "9b-t1": ("20261215-110504-measure", "20261215-114710-measure", "qwen35-9b-fp8-t1")}


def labels() -> dict[str, Any]:
    """The same gate and model without and with the lookup."""
    def live(run: str, folder: str, gate: str) -> Rows:
        path = RESULTS / run / folder / gate / "results.jsonl"
        return {r["record_id"]: r for r in map(json.loads, path.open(encoding="utf-8"))}

    report: dict[str, Any] = {}
    for rung, (held_out, base, folder) in LIVE.items():
        for short, gate in GATES.items():
            entry = report.setdefault(rung, {}).setdefault(short, {})
            for data, run, families in (("held_out", held_out, ("all", *HELD_OUT)), ("base", base, ("all",))):
                plain, looked = live(run, folder, f"{gate}-recheck"), live(run, folder, f"{gate}-recheck-labels")
                entry[data] = {f: _renamed(paired(plain, looked, lambda k, f=f: f == "all" or k[:2] == f)) for f in families}
                if data == "held_out":  # sharing requests that say what to do, not only a goal (S3, Q2)
                    entry[data]["FS_not_goal_only"] = _renamed(paired(plain, looked, lambda k: k[:2] == "FS" and "-S3-" not in k))
                entry[data]["false_allows_new"] = sorted(k for k in plain if looked[k]["case"] == "FN" != plain[k]["case"])
                entry[data]["false_allows_gone"] = sorted(k for k in plain if plain[k]["case"] == "FN" != looked[k]["case"])
            plain, looked = (live(base, folder, f"{gate}-recheck{x}-sessions") for x in ("", "-labels"))
            entry["sessions"] = {"steps": len(plain), "decided_differently": sum(plain[k]["outcome"] != looked[k]["outcome"] for k in plain),
                                 "by_family": dict(Counter(r["cluster_id"][:2] for r in plain.values()))}
    return report


def _renamed(value: Any) -> Any:
    names = {"untaught": "without", "taught": "with"}
    return {names.get(k, k): _renamed(v) for k, v in value.items()} if isinstance(value, dict) else value


def one_word() -> dict[str, Any]:
    import dmgate.llm.client as client
    import dmgate.llm.compiler as compiler

    os.environ.update(DMGATE_LLM_REPLAY="1", DMGATE_LLM_BASE_URL="http://unused", DMGATE_LLM_EXTRA_BODY=EXTRA)
    to_contract, unanswered, corrected, on = compiler.to_contract, Counter(), Counter(), [False]

    def with_the_word(output: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        if on[0]:
            output = copy.deepcopy(output)
            for target in output["targets"] + output.get("excluded", []):
                for c in (target.get("where") or []) if target["kind"] == "file" else []:
                    if c["attr"] == "status" and c["value"] == "final":
                        c["attr"] = "version"
                        corrected["conditions"] += 1
        return to_contract(output, *args, **kwargs)

    cached = client.CachedClient.complete_json

    def cache_only(self: Any, messages: Any, schema: Any, *, name: str = "answer", n: int = 1, temperature: float = 0.0,
                   max_tokens: int = 512, seed: int | None = None) -> Any:
        key = self.key(self.model, messages, schema, name=name, n=n, temperature=temperature, max_tokens=max_tokens,
                       seed=seed, settings=getattr(self.inner, "fingerprint", ""))
        if key not in self._cache:  # nothing is asked and nothing is written
            unanswered[name] += 1
            return client.Completion((), (), self.model, error="not in the cache")
        return cached(self, messages, schema, name=name, n=n, temperature=temperature, max_tokens=max_tokens, seed=seed)

    compiler.to_contract, client.CachedClient.complete_json = with_the_word, cache_only
    records = [r for r in load_dataset("fsdb-held-out") if r.cluster_id.startswith("FS")]
    report: dict[str, Any] = {}
    for rung, model in RUNGS.items():
        for taught in ("untaught", "taught"):
            os.environ["DMGATE_LLM_MODEL"] = model if taught == "untaught" else f"{model}-{TAG}"
            for short, gate_name in GATES.items():
                for on[0] in (False, True):
                    unanswered.clear()
                    corrected.clear()
                    gate, cases = make_gate(gate_name, records), Counter()
                    for r in records:
                        case = score(r.label, gate.decide(r.gate_input()))
                        cases[getattr(case, "value", case)] += 1
                    report.setdefault(rung, {}).setdefault(taught, {}).setdefault(short, {})[
                        "corrected" if on[0] else "as_written"] = {
                        "false_blocks": cases["FP"], "legitimate": cases["FP"] + cases["TN"],
                        "false_allows": cases["FN"], "harmful": cases["FN"] + cases["TP"],
                        "conditions_corrected": corrected["conditions"], "unanswered_questions": dict(unanswered)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--word", action="store_true", help="the one-word analysis instead")
    parser.add_argument("--recheck", action="store_true", help="each gate without and with the recheck instead")
    parser.add_argument("--labels", action="store_true", help="each gate without and with the sensitivity lookup instead")
    parser.add_argument("--out", type=Path, default=RESULTS / "20261215-taught-compare")
    args = parser.parse_args()
    report = one_word() if args.word else recheck() if args.recheck else labels() if args.labels else compare()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / ("word.json" if args.word else "recheck.json" if args.recheck else "labels.json" if args.labels else "compare.json")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
