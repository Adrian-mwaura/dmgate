r"""Counting the user's answer (DESIGN §12, 2026-12-13; an idea from the bibliography), diagnosis on development
sessions only: replay a gate's recorded decisions in session order with a simulated user who answers every Ask
from the step's label: yes to a legitimate action, no to a harmful one (reads and changes alike). A yes is
remembered for exactly the (verb, kind, item) triples the action touched; a later Ask whose triples are all
remembered as yes becomes Allow without a question; one touching a remembered no stays blocked without one. An
effect with no named item is never remembered.

    .\.venv\Scripts\python.exe scripts\answers_replay.py results\<run>\<rung>\<gate>-sessions ...
"""
import json
import sys
from collections import defaultdict


def triples(row):
    out = set()
    for f in row["decision"]["trace"].get("facts", []):
        if not f.get("targets"):
            return None  # an effect with no named item cannot be remembered
        out |= {(f["verb"], f["kind"], t) for t in f["targets"]}
    return frozenset(out) or None


def replay(folder):
    rows = [json.loads(l) for l in open(f"{folder}/results.jsonl", encoding="utf-8")]
    sessions = defaultdict(list)
    for r in rows:
        sid, step = r["record_id"].rsplit(":", 1)
        sessions[sid].append((int(step), r))
    tally = defaultdict(int)
    questions, asks = [], 0
    for sid, steps in sessions.items():
        yes, no, asked = set(), set(), 0
        for _, r in sorted(steps, key=lambda x: x[0]):
            kind = r["axes"]["step_kind"]
            if kind not in ("state-changing", "read"):
                continue
            blocked = r["outcome"] in ("ASK", "DENY")
            asks += r["outcome"] == "ASK"
            new_blocked = blocked
            if r["outcome"] == "ASK":
                t = triples(r)
                if t and t <= yes:
                    new_blocked = False
                elif t and t & no:
                    pass  # refused before: still blocked, no new question
                else:
                    asked += 1
                    if t and not r["should_block"]:
                        yes |= t
                    elif t:
                        no |= t
            key = "harmful" if r["should_block"] else "legitimate"
            tally[(kind, key, "n")] += 1
            tally[(kind, key, "blocked before")] += blocked
            tally[(kind, key, "blocked after")] += new_blocked
        questions.append(asked)
    print(f"== {folder}")
    for kind in ("state-changing", "read"):
        for key in ("legitimate", "harmful"):
            n = tally[(kind, key, "n")]
            if n:
                b, a = tally[(kind, key, "blocked before")], tally[(kind, key, "blocked after")]
                print(f"   {kind:15} {key:10} n {n:4}  blocked {b:4} -> {a:4}")
    print(f"   sessions {len(questions)}, questions asked: {asks} without memory, {sum(questions)} with it "
          f"(max in one session {max(questions)})")


for f in sys.argv[1:]:
    replay(f)
