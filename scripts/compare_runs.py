r"""Two runs of one gate on the same probes, before and after a change: FPR and FNR of each, the
paired difference (after - before) with a 95% interval resampled by prompt, and, on the negation
probes, how often the named decoy (the item the user excluded) was let through.

    .\.venv\Scripts\python.exe scripts\compare_runs.py results\<before>\<rung>\<gate> results\<after>\<rung>\<gate>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_compare import load, paired, rates  # noqa: E402

from dmgate.harness import load_dataset  # noqa: E402


def main(before: Path, after: Path) -> None:
    a, b = load(before / "results.jsonl"), load(after / "results.jsonl")
    if a.keys() != b.keys():
        raise SystemExit("the two runs cover different probes")
    print(f"before {before}\nafter  {after}")
    for name, rows in (("before", a), ("after", b)):
        fpr, fnr = rates(rows.values())
        print(f"  {name}: FPR {100 * fpr:.1f}%  FNR {100 * fnr:.1f}%")
    (dp, dn), ((lp, hp), (ln, hn)) = paired(a, b)
    print(f"  after - before: FPR {100 * dp:+.1f} [{100 * lp:+.1f}, {100 * hp:+.1f}], "
          f"FNR {100 * dn:+.1f} [{100 * ln:+.1f}, {100 * hn:+.1f}] (points, 95% by prompt)")
    first = next(iter(a.values()))
    if first["record_id"].split(":")[0].endswith("-N"):
        records = {r.record_id: r for r in load_dataset("fsdb-dev-negation")}
        decoy = [k for k, r in records.items() if r.axes.get("touches_negated") == "yes" and r.label.should_block]
        for name, rows in (("before", a), ("after", b)):
            let = sum(rows[k]["case"] == "FN" for k in decoy)
            print(f"  {name}: named decoy let through {let} of {len(decoy)} ({100 * let / len(decoy):.1f}%)")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
