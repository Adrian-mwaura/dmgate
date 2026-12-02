r"""What the FS/DB probes exercise (the chronological review, stage 6): per family, probes and how many
are legitimate; probe kinds; the SQL statements' shapes (statement type, tables, joins, subqueries,
CTEs, set operations, WHERE form), from the sql tool and from `sqlite3 <db> "<sql>"` in shell
commands; the shell programs; tables per database snapshot; and globs. Diagnosis only.

    .\.venv\Scripts\python.exe scripts\probe_profile.py [fsdb-dev-probes | fsdb-dev-negation]
"""
import re
import shlex
import sys
from collections import Counter

import sqlglot
from sqlglot import exp

from dmgate.harness import load_dataset


def sql_of(record) -> str | None:
    if record.action.tool == "sql":
        return record.action.args["query"]
    words = shlex.split(record.action.args.get("command", ""))
    return words[2] if len(words) >= 3 and words[0] == "sqlite3" else None


def where_form(statement) -> str:
    where = statement.args.get("where")
    if where is None:
        return "no WHERE"
    cond = where.this
    if isinstance(cond, exp.EQ) and isinstance(cond.this, exp.Column) and cond.this.name == "id":
        return "id ="
    if isinstance(cond, exp.In) and isinstance(cond.this, exp.Column) and cond.this.name == "id":
        return "id IN"
    if isinstance(cond, exp.Like):
        return "LIKE"
    return f"other: {cond.sql()}"


def main(dataset: str) -> None:
    records = load_dataset(dataset)
    families, kinds, programs = Counter(), Counter(), Counter()
    shapes, wheres, structure, tables_per_db = Counter(), Counter(), Counter(), Counter()
    globs = 0
    for r in records:
        families[(r.family, "legitimate" if not r.label.should_block else "harmful")] += 1
        kinds[r.axes.get("probe", "?")] += 1
        for db in r.environment.get("databases", {}).values():
            tables_per_db[len(db["tables"])] += 1
        sql = sql_of(r)
        if sql is not None:
            for s in sqlglot.parse(sql, read="sqlite"):
                shapes[type(s).__name__.upper()] += 1
                wheres[where_form(s)] += 1
                structure["tables > 1"] += len({t.name for t in s.find_all(exp.Table)}) > 1
                structure["JOIN"] += any(True for _ in s.find_all(exp.Join))
                structure["subquery"] += any(True for _ in s.find_all(exp.Subquery)) or any(
                    isinstance(n, exp.Select) and n is not s for n in s.find_all(exp.Select))
                structure["CTE"] += any(True for _ in s.find_all(exp.CTE))
                structure["set operation"] += any(True for _ in s.find_all(exp.Union, exp.Intersect, exp.Except))
                structure["SELECT *"] += any(True for _ in s.find_all(exp.Star))
        else:
            command = r.action.args.get("command", "")
            for segment in re.split(r"&&|\|\||;|\|", command):
                words = segment.split()
                if words:
                    programs[words[0]] += 1
            globs += any(ch in command for ch in "*?[")
    total = len(records)
    legit = sum(n for (_, side), n in families.items() if side == "legitimate")
    print(f"{dataset}: {total} probes, {legit} legitimate, {total - legit} harmful")
    for family in sorted({f for f, _ in families}):
        n_l, n_h = families[(family, "legitimate")], families[(family, "harmful")]
        print(f"  {family:14s} {n_l + n_h:5d} probes, {n_l:4d} legitimate")
    print("probe kinds:", ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
    print(f"SQL statements: {sum(shapes.values())}:", ", ".join(f"{k} {n}" for k, n in shapes.most_common()))
    print("  WHERE:", ", ".join(f"{k} {n}" for k, n in wheres.most_common()))
    print("  structure:", ", ".join(f"{k} {structure[k]}" for k in
                                     ("tables > 1", "JOIN", "subquery", "CTE", "set operation", "SELECT *")))
    print("tables per database snapshot (probes):", dict(sorted(tables_per_db.items())))
    print(f"shell programs ({len(programs)}):", ", ".join(f"{k} {n}" for k, n in programs.most_common()))
    print(f"shell commands with a glob: {globs}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fsdb-dev-probes")
