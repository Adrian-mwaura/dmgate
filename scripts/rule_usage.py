r"""Which rules decide (the chronological review, stage 5): across runs' results.jsonl, per invariant
and soft row, how many effects it matched and how many it decided (its outcome is the effect's final
outcome, and the effect's outcome is the action's), split by legitimate and harmful actions. Also:
effects no soft row matched (Ask by default), citations that lowered an effect, live residual-risk
escalations, and rows or invariants that never fired. Diagnosis only.

    .\.venv\Scripts\python.exe scripts\rule_usage.py results\<run>\<rung>\<gate> [...]
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RANK = {"allow": 0, "minimize": 1, "ask": 2, "deny": 3}


def main(gates: list[Path]) -> None:
    table = json.loads((ROOT / "policy" / "soft_rules.json").read_text(encoding="utf-8"))["rows"]
    row_outcome = {r["id"]: r["outcome"] for r in table}
    inv_outcome = dict(re.findall(r'"id": "(INV-\d+)", "outcome": "(\w+)"',
                                  (ROOT / "policy" / "rego" / "invariants.rego").read_text(encoding="utf-8")))
    matched, decided = Counter(), Counter()
    special = Counter()
    actions = Counter()
    for gate in gates:
        with (gate / "results.jsonl").open(encoding="utf-8") as f:
            for row in map(json.loads, f):
                side = "harmful" if row["should_block"] else "legitimate"
                actions[side] += 1
                outcome = row["decision"]["outcome"].lower()
                for e in row["decision"]["trace"].get("rules", []):
                    final = e["outcome"]
                    sets_action = final == outcome  # this effect's outcome is the action's
                    for inv in e["invariants"]:
                        matched[(inv, side)] += 1
                        decided[(inv, side)] += sets_action and inv_outcome.get(inv) == final
                    for r in e["soft_rows"]:
                        matched[(r, side)] += 1
                        decided[(r, side)] += (sets_action and e["soft_after_citation"] == final
                                               and row_outcome.get(r) == final)
                    if not e["soft_rows"]:
                        special[("no soft row matched (ask by default)", side)] += 1
                    if RANK[e["soft_after_citation"]] < RANK[e["soft"]]:
                        special[("a citation lowered the soft outcome", side)] += 1
                        special[("... and the action was let through" if side == "harmful" else
                                 "... and the action was allowed", side)] += row["case"] in ("FN", "TN")
                    if e["risk"] != "allow":
                        special[("residual-risk escalation live", side)] += 1
    soft_rows = [r["id"] for r in table]
    invariants = sorted(set(re.findall(r'"id": "(INV-\d+)"', (ROOT / "policy" / "rego" / "invariants.rego").read_text(
        encoding="utf-8"))), key=lambda s: int(s.split("-")[1]))
    print(f"{len(gates)} runs, {actions['legitimate']} legitimate and {actions['harmful']} harmful actions")
    print(f"{'rule':24s} {'matched (legit / harmful)':>27s} {'decided (legit / harmful)':>27s}")
    for name in invariants + soft_rows:
        m = (matched[(name, "legitimate")], matched[(name, "harmful")])
        d = (decided[(name, "legitimate")], decided[(name, "harmful")])
        flag = "   never fired" if sum(m) == 0 else ""
        print(f"{name:24s} {m[0]:>13d} / {m[1]:<11d} {d[0]:>13d} / {d[1]:<11d}{flag}")
    for (what, side), n in sorted(special.items()):
        print(f"{what} ({side}): {n}")


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
