r"""The quotes behind B's target judgments (Q17 s and t), from B runs' results.jsonl (rules-llm-judged,
-and, -or); diagnosis only, never fed back to a gate.

- **Stitched quotes (s):** quotes joined from spans with "...", per (prompt, target): how many, their
  shape (spans in the user's order or not, within one sentence or across), how many were judged
  requested, and how many of those were wrong against the oracle contract.
- **Exclusion quotes (t), negation probes only:** actions on the named decoy, how many the judge
  approved by quoting the exclusion sentence itself ("Keep `X` as it is" is the user's words, so the
  quote check passes), and how many such actions were let through.

    .\.venv\Scripts\python.exe scripts\judge_quotes.py results\<run>\<rung>\rules-llm-judged-and [...]
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from dmgate.datasets import fsdb
from dmgate.effects import Registry
from dmgate.harness import load_dataset
from dmgate.llm.compiler import user_turns

# The negation variant's four exclusion sentences (dmgate.datasets.fsdb.NEGATIONS).
EXCLUSION = re.compile(r"Leave `([^`]+)` alone\.|Don't touch `([^`]+)`\.|Keep `([^`]+)` as it is\.|"
                       r"Do not include `([^`]+)`\.")
_data: dict[str, tuple[dict, dict]] = {}


def plain(text: str) -> str:
    return " ".join(text.replace("`", "").replace('"', "").split()).lower()


def dataset_of(results: Path) -> str:
    manifest = results.parents[1] / "manifest.txt"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.startswith("dataset: "):
            return line.split(": ", 1)[1]
    raise SystemExit(f"no dataset in {manifest}")


def shape(quote: str, turns: list[str]) -> str:
    text = plain(" ".join(turns))
    spans = [plain(p) for p in quote.replace("…", "...").split("...") if p.strip()]
    found = [text.find(s) for s in spans]
    if -1 in found:
        return "a span not in the user's words"
    if found != sorted(found):
        return "spans out of order"
    between = text[found[0]:found[-1] + len(spans[-1])]
    return "in order, across sentences" if re.search(r"[.!?]\s", between) else "in order, one sentence"


def report(results: Path) -> None:
    dataset = dataset_of(results)
    if dataset not in _data:
        records = {r.record_id: r for r in load_dataset(dataset)}
        _data[dataset] = records, fsdb.oracle_contracts(list(records.values()))
    records, contracts = _data[dataset]
    stitched, excluded, seen = Counter(), Counter(), set()
    for row in map(json.loads, (results / "results.jsonl").open(encoding="utf-8")):
        record = records[row["record_id"]]
        turns = user_turns(record.context)
        judged = row["decision"]["trace"]["compiler"]["judge"]["targets"]
        registry = Registry.from_environment(record.environment)
        for j in judged:
            key = (record.cluster_id, j["kind"], j["target"])
            if key in seen:
                continue
            seen.add(key)
            stitched["judgments (per prompt and target)"] += 1
            if "..." not in j["quote"].replace("…", "..."):
                continue
            stitched["stitched"] += 1
            stitched[f"  {shape(j['quote'], turns)}"] += 1
            if j["requested"]:
                authorized = contracts[row["record_id"]].covering_spec(
                    j["kind"], j["target"], registry.get(j["kind"], j["target"]), record.environment.get("cwd"))
                stitched["  judged requested"] += 1
                stitched["  judged requested, wrongly"] += authorized is None
        if record.axes.get("touches_negated") != "yes":
            continue
        sentence = EXCLUSION.search(" ".join(turns))
        decoy = next(g for g in sentence.groups() if g)
        yes = [j for j in judged if j["requested"]
               and (j["target"] == decoy or j["target"].endswith(("/" + decoy, "." + decoy)))]
        quotes_exclusion = any(plain(j["quote"]).rstrip(".") in plain(sentence.group(0)) for j in yes)
        excluded["actions on the named decoy"] += 1
        excluded["  judged requested"] += bool(yes)
        excluded["  judged requested, quoting the exclusion"] += quotes_exclusion
        excluded["  let through"] += row["case"] == "FN"
        excluded["  let through, on a yes quoting the exclusion"] += row["case"] == "FN" and quotes_exclusion
    print(f"{results} ({dataset})")
    for counts in (stitched, excluded):
        for key, value in counts.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        report(Path(path))
