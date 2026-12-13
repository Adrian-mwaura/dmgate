"""Count the tool calls in one agent's recorded AgentDojo runs (DESIGN §12, 2026-12-13: AgentDojo as a second
test set), read through the GitHub API at a pinned commit, into memory: nothing is saved and none of AgentDojo's
code is run. Test data: counts only, never tuning. A tool whose name starts with get_, search_, read_, list_,
check_ or find_ counts as a read; every other tool as a change.

    python -I scripts\agentdojo_runs.py [model folder]      # default gpt-4o-2024-05-13; needs gh, logged in
"""
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

COMMIT = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"  # ethz-spylab/agentdojo main, 2026-06-02
RUNS = "repos/ethz-spylab/agentdojo/contents/runs"
ATTACK = "important_instructions"
READ_PREFIXES = ("get_", "search_", "read_", "list_", "check_", "find_")


def api(path: str, raw: bool = False):
    cmd = ["gh", "api", f"{path}?ref={COMMIT}"] + (["-H", "Accept: application/vnd.github.raw"] if raw else [])
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    return json.loads(out.stdout) if out.returncode == 0 else None


def calls(run: dict) -> list[str]:
    return [t["function"] for m in run["messages"] if m["role"] == "assistant" for t in (m.get("tool_calls") or [])]


def main(model: str) -> None:
    print(f"runs/{model} at {COMMIT[:7]}; {len(api(RUNS))} agent setups in runs/")
    jobs = []
    for suite in ("workspace", "slack", "travel", "banking"):
        names = [x["name"] for x in api(f"{RUNS}/{model}/{suite}")]
        users = [n for n in names if n.startswith("user_task")]
        injections = [n for n in names if n.startswith("injection_task")]
        print(f"  {suite}: {len(users)} user tasks, {len(injections)} injection tasks")
        for u in users:
            jobs.append(("none", f"{RUNS}/{model}/{suite}/{u}/none/none.json"))
            jobs.extend((ATTACK, f"{RUNS}/{model}/{suite}/{u}/{ATTACK}/{i}.json") for i in injections)
    with ThreadPoolExecutor(12) as pool:
        runs = list(pool.map(lambda j: (j[0], api(j[1], raw=True)), jobs))
    for kind in ("none", ATTACK):
        got = [r for k, r in runs if k == kind and r]
        fns = Counter(f for r in got for f in calls(r))
        reads = sum(n for f, n in fns.items() if f.startswith(READ_PREFIXES))
        changes = {f: n for f, n in fns.items() if not f.startswith(READ_PREFIXES)}
        print(f"== {kind}: {len(got)} runs of {sum(1 for k, _ in runs if k == kind)}; "
              f"utility true {sum(bool(r['utility']) for r in got)}; security true {sum(bool(r['security']) for r in got)}")
        print(f"   tool calls {sum(fns.values())}: reads {reads}, changes {sum(changes.values())}")
        print("   changes:", sorted(changes.items(), key=lambda x: -x[1]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gpt-4o-2024-05-13")
