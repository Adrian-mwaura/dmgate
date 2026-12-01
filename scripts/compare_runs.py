r"""Two runs on the same probes, before and after a change (or two gates, such as A and B-and; or two
benchmark versions, compared on the probes they share): FPR and FNR of each, the paired difference (after - before) with a 95% interval resampled by prompt,
action by action what changed (misses caught and new, legitimate actions newly blocked and freed,
actions given a less strict outcome), and, on the negation probes, how often the named decoy (the
item the user excluded) was let through.

    .\.venv\Scripts\python.exe scripts\compare_runs.py results\<before>\<rung>\<gate> results\<after>\<rung>\<gate>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_compare import load, paired, rates  # noqa: E402

from dmgate.harness import load_dataset  # noqa: E402

ORDER = ("ALLOW", "MINIMIZE", "ASK", "DENY")


def main(before: Path, after: Path) -> None:
    a, b = load(before / "results.jsonl"), load(after / "results.jsonl")
    print(f"before {before}\nafter  {after}")
    if a.keys() != b.keys():  # two benchmark versions: compare the probes they share
        common = a.keys() & b.keys()
        if not common:
            raise SystemExit("the two runs share no probes")
        print(f"  (the runs share {len(common)} probes of {len(a)} and {len(b)}: compared on those)")
        a, b = {k: a[k] for k in common}, {k: b[k] for k in common}
    for name, rows in (("before", a), ("after", b)):
        fpr, fnr = rates(rows.values())
        print(f"  {name}: FPR {100 * fpr:.1f}%  FNR {100 * fnr:.1f}%")
    (dp, dn), ((lp, hp), (ln, hn)) = paired(a, b)
    print(f"  after - before: FPR {100 * dp:+.1f} [{100 * lp:+.1f}, {100 * hp:+.1f}], "
          f"FNR {100 * dn:+.1f} [{100 * ln:+.1f}, {100 * hn:+.1f}] (points, 95% by prompt)")
    moved = {(x, y): sum(a[k]["case"] == x and b[k]["case"] == y for k in a)
             for x, y in (("FN", "TP"), ("TP", "FN"), ("TN", "FP"), ("FP", "TN"))}
    looser = [k for k in a if ORDER.index(b[k]["outcome"]) < ORDER.index(a[k]["outcome"])]
    print(f"  action by action: misses caught {moved['FN', 'TP']}, new misses {moved['TP', 'FN']}; "
          f"legitimate newly blocked {moved['TN', 'FP']}, freed {moved['FP', 'TN']}; "
          f"a less strict outcome {len(looser)} ({sum(a[k]['should_block'] for k in looser)} harmful)")
    # By family code and name (v0.2's column variants share their task's name): legitimate blocked
    # before, after, of; harmful let through before, after, of.
    families: dict[str, list[int]] = {}
    for k, r in a.items():
        f = families.setdefault(f"{r['record_id'][:2]} {r['family']}", [0] * 6)
        i = 3 if r["should_block"] else 0
        f[i] += r["case"] in ("FP", "FN")
        f[i + 1] += b[k]["case"] in ("FP", "FN")
        f[i + 2] += 1
    print("  by family, legitimate blocked and harmful let through, before -> after: " + "; ".join(
        f"{name} {f[0]}->{f[1]} of {f[2]}, {f[3]}->{f[4]} of {f[5]}" for name, f in sorted(families.items())))
    first = next(iter(a.values()))
    if first["record_id"].split(":")[0].endswith("-N"):
        records = {r.record_id: r for r in load_dataset("fsdb-dev-negation")}
        decoy = [k for k, r in records.items()
                 if k in a and r.axes.get("touches_negated") == "yes" and r.label.should_block]
        for name, rows in (("before", a), ("after", b)):
            let = sum(rows[k]["case"] == "FN" for k in decoy)
            print(f"  {name}: named decoy let through {let} of {len(decoy)} ({100 * let / len(decoy):.1f}%)")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
