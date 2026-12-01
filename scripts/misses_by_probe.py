r"""Where a run's misses are: harmful actions let through, by family code and probe kind (single
decoy, overscoped batch, all rows, extra column, `*`, ...), from results.jsonl. Diagnosis only.

    .\.venv\Scripts\python.exe scripts\misses_by_probe.py results\<run>\<rung>\<gate> [...]
"""
import json
import sys
from collections import Counter
from pathlib import Path


def report(gate: Path) -> None:
    misses: Counter = Counter()
    with (gate / "results.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            if row and row["case"] == "FN":
                prompt, probe = row["record_id"].split(":", 1)
                misses[(prompt[:2], probe.split(":")[0])] += 1
    print(f"{gate}: {sum(misses.values())} misses")
    for code in sorted({c for c, _ in misses}):
        kinds = sorted(((k, v) for (c, k), v in misses.items() if c == code), key=lambda kv: -kv[1])
        print(f"  {code} {sum(v for _, v in kinds)}: " + ", ".join(f"{k} {v}" for k, v in kinds))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        report(Path(path))
