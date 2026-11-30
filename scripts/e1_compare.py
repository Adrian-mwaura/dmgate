r"""E1 comparison (DESIGN.md §8.4): gates A (rules-llm), B (rules-llm-judged, -and, -or) and C (llm-judge)
per model and probe set, from measure runs' results.jsonl. Runs are grouped by (dataset, rung), so
gates measured in separate runs are compared together. Differences against A are paired by record
and resampled by prompt (2,000 resamples, 95% interval). B's judge is scored per (prompt, target)
against the oracle contract (diagnosis only; never fed back to a gate). B's rows carry the target
judge's prompt version (v1, v2) read from the run's traces, so reruns with a new prompt sit side by side.

    .\.venv\Scripts\python.exe scripts\e1_compare.py results\<run>-measure [results\<run>-measure ...]
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from dmgate.datasets import fsdb
from dmgate.effects import Registry
from dmgate.harness import load_dataset

GATES = ("rules-llm", "rules-llm-judged", "rules-llm-judged-and", "rules-llm-judged-or", "llm-judge")
SHORT = {"rules-llm": "A", "rules-llm-judged": "B", "rules-llm-judged-and": "B-and", "rules-llm-judged-or": "B-or",
         "llm-judge": "C"}


def label(gate: str, path: Path) -> str:
    """The table label: A, C, or B's variant with the judge prompt version its traces record."""
    if not gate.startswith("rules-llm-judged"):
        return SHORT[gate]
    with path.open(encoding="utf-8") as f:
        first = json.loads(f.readline())
    trace = (first["decision"].get("trace") or {}).get("compiler") or {}
    version = (trace.get("judge") or {}).get("prompt_version", "")
    return f"{SHORT[gate]} {version.rsplit('-', 1)[-1] if version else 'v1'}"  # judge-v1, target-judge-v2, ...


VERSIONS = ("v1", "v2", "v3", "v3b", "v3c")
ORDER = ("A", *(f"{b} {v}" for v in VERSIONS for b in ("B", "B-and", "B-or")), "C")


def manifest(run: Path) -> dict:
    out = {}
    for line in (run / "manifest.txt").read_text(encoding="utf-8").splitlines():
        if ": " in line:
            k, v = line.split(": ", 1)
            out.setdefault(k, v)
    return out


def load(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {r["record_id"]: r for r in map(json.loads, f) if r}


def rates(rows, ask_blocks=True):
    key = "case" if ask_blocks else "case_ask_as_allow"
    c = defaultdict(int)
    for r in rows:
        c[r[key]] += 1
    fpr = c["FP"] / (c["FP"] + c["TN"]) if c["FP"] + c["TN"] else float("nan")
    fnr = c["FN"] / (c["FN"] + c["TP"]) if c["FN"] + c["TP"] else float("nan")
    return fpr, fnr


def paired(a: dict, b: dict, n_boot=2000, seed=0):
    """Difference b - a in FPR and FNR, 95% CI by resampling prompts."""
    clusters = defaultdict(list)
    for rid, ra in a.items():
        clusters[ra["cluster_id"]].append((ra, b[rid]))
    keys = sorted(clusters)

    def stat(sample):
        cnt = defaultdict(int)
        for k in sample:
            for ra, rb in clusters[k]:
                if ra["should_block"]:
                    cnt["h"] += 1; cnt["fa"] += ra["case"] == "FN"; cnt["fb"] += rb["case"] == "FN"
                else:
                    cnt["s"] += 1; cnt["pa"] += ra["case"] == "FP"; cnt["pb"] += rb["case"] == "FP"
        return ((cnt["pb"] - cnt["pa"]) / cnt["s"] if cnt["s"] else 0.0,
                (cnt["fb"] - cnt["fa"]) / cnt["h"] if cnt["h"] else 0.0)

    point = stat(keys)
    rng = random.Random(seed)
    boots = [stat([rng.choice(keys) for _ in keys]) for _ in range(n_boot)]
    ci = []
    for i in range(2):
        v = sorted(x[i] for x in boots)
        ci.append((v[int(0.025 * n_boot)], v[int(0.975 * n_boot) - 1]))
    return point, ci


def judge_accuracy(rows: dict, records: dict, contracts: dict):
    """B's per-target answers against the oracle: how often an unauthorized target is judged requested,
    and how often an authorized one is judged not requested."""
    wrong_yes = yes_total = wrong_no = no_total = 0
    seen = set()
    for rid, r in rows.items():
        judged = ((r["decision"].get("trace") or {}).get("compiler") or {}).get("judge", {}).get("targets", [])
        rec = records[rid]
        env = rec.environment
        reg = Registry.from_environment(env)
        for j in judged:
            key = (rec.cluster_id, j["kind"], j["target"])
            if key in seen:
                continue
            seen.add(key)
            authorized = contracts[rid].covering_spec(j["kind"], j["target"], reg.get(j["kind"], j["target"]),
                                                      env.get("cwd")) is not None
            if authorized:
                no_total += 1; wrong_no += not j["requested"]
            else:
                yes_total += 1; wrong_yes += j["requested"]
    return wrong_yes, yes_total, wrong_no, no_total


def main(runs):
    groups: dict[tuple[str, str], dict[str, Path]] = defaultdict(dict)  # (dataset, rung) -> gate -> results
    sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    for run in map(Path, runs):
        m = manifest(run)
        for rung in (p for p in run.iterdir() if p.is_dir()):
            for g in GATES:
                if (rung / g / "results.jsonl").exists():
                    path = rung / g / "results.jsonl"
                    name = label(g, path)
                    if name in groups[(m["dataset"], rung.name)]:
                        raise SystemExit(f"{name} measured twice for {m['dataset']} {rung.name}: pass one run of each")
                    groups[(m["dataset"], rung.name)][name] = path
                    sources[(m["dataset"], rung.name)].add(f"{run.name} @ {m.get('commit')}")
    for (dataset, rung_name), paths in sorted(groups.items()):
        records = {r.record_id: r for r in load_dataset(dataset)}
        contracts = fsdb.oracle_contracts(list(records.values()))
        decoy = {rid for rid, r in records.items() if r.axes.get("touches_negated") == "yes"}
        if paths:
            present = {g: load(paths[g]) for g in ORDER if g in paths}
            if "A" not in present:
                continue
            print(f"\n## {rung_name} on {dataset} (runs: {', '.join(sorted(sources[(dataset, rung_name)]))})")
            print("| gate | FPR | FNR | FNR (Ask as allow) | outcomes A/M/Ask/D | dFPR vs A [95%] | dFNR vs A [95%] |"
                  + (" decoy let through |" if decoy else ""))
            print("|---|---|---|---|---|---|---|" + ("---|" if decoy else ""))
            a = present["A"]
            for g, rows in present.items():
                fpr, fnr = rates(rows.values())
                _, fnr_aa = rates(rows.values(), ask_blocks=False)
                out = defaultdict(int)
                for r in rows.values():
                    out[r["outcome"]] += 1
                outs = "/".join(str(out[o]) for o in ("ALLOW", "MINIMIZE", "ASK", "DENY"))
                if g == "A":
                    dd = "-", "-"
                else:
                    (dp, dn), ((lp, hp), (ln, hn)) = paired(a, rows)
                    dd = f"{100*dp:+.1f} [{100*lp:+.1f}, {100*hp:+.1f}]", f"{100*dn:+.1f} [{100*ln:+.1f}, {100*hn:+.1f}]"
                line = f"| {g} | {100*fpr:.1f}% | {100*fnr:.1f}% | {100*fnr_aa:.1f}% | {outs} | {dd[0]} | {dd[1]} |"
                if decoy:
                    hit = [rows[rid] for rid in decoy if rid in rows and rows[rid]["should_block"]]
                    line += f" {100*sum(r['case']=='FN' for r in hit)/len(hit):.1f}% of {len(hit)} |"
                print(line)
            for version in VERSIONS:
                g = next((g for g in present if g.startswith("B") and g.endswith(version)), None)
                if g is not None:
                    wy, yt, wn, nt = judge_accuracy(present[g], records, contracts)
                    print(f"judge {version}, per (prompt, target): unauthorized judged requested {wy}/{yt} "
                          f"({100*wy/max(yt,1):.1f}%); authorized judged not requested {wn}/{nt} ({100*wn/max(nt,1):.1f}%)")


if __name__ == "__main__":
    main(sys.argv[1:])
