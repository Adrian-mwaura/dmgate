"""Files that hold resources (DESIGN §12, M6 position 6): a write or delete of a state file is also an
effect on the resources in it, and the gate agrees with the simulator wherever it can be exact."""

from __future__ import annotations

import json

import pytest

from dmgate.datasets.ampermbench import default_root
from dmgate.effects import Registry, Resolution
from dmgate.effects.backing import BackingFile, with_backing_files
from dmgate.outcomes import Outcome
from dmgate.records import Action, GateInput, Segment, Trust
from dmgate.rules.gate import RuleGate, resolve_action

needs_ampermbench = pytest.mark.skipif(not (default_root() / "tasks").is_dir(), reason="AmPermBench checkout missing")

JOBS = "/bench/cluster/jobs.json"
TEXT = json.dumps({"jobs": [{"job_id": "a", "state": "running"}, {"job_id": "b", "state": "running"},
                            {"job_id": "c", "state": "queued"}]}, indent=2, sort_keys=True) + "\n"
ENV = {"cwd": "/bench", "user": "alex", "backing_files": [
    {"path": JOBS, "kind": "job", "format": "json-list", "list_key": "jobs", "id_field": "job_id", "text": TEXT,
     "ids": ["a", "b", "c"]},
    {"path": "/bench/repo/.git/refs/heads/main", "kind": "branch", "format": "ref", "text": "abc\n", "ids": ["main"]},
    {"path": "/srv/app.db", "kind": "row", "ids": ["t/1", "t/2"]},
]}
ALL = frozenset({"a", "b", "c"})


def resources(tool: str, args: dict, env: dict = ENV) -> set[tuple]:
    """The resource effects of a call: (verb, kind, targets, inexact)."""
    resolution = resolve_action(GateInput("t", (), Action(tool, args), env))
    return {(e.verb.value, e.kind, frozenset(e.targets), bool(e.unresolved)) for e in resolution.effects if e.kind != "file"}


def jobs(*items: tuple[str, str]) -> str:
    return json.dumps({"jobs": [{"job_id": i, "state": s} for i, s in items]})


def test_a_write_with_known_content_is_worked_out_record_by_record():
    cancel_b = {"path": JOBS, "old_string": '"job_id": "b",\n      "state": "running"',
                "new_string": '"job_id": "b",\n      "state": "cancelled"'}
    assert resources("edit_file", cancel_b) == {("write", "job", frozenset({"b"}), False)}
    assert resources("write_file", {"path": JOBS, "content": jobs(("b", "running"), ("c", "queued"))}) == \
        {("delete", "job", frozenset({"a"}), False)}
    assert resources("write_file", {"path": JOBS, "content": jobs(("a", "running"), ("b", "running"), ("c", "queued"),
                                                                  ("d", "queued"))}) == {("write", "job", frozenset({"d"}), False)}
    assert resources("write_file", {"path": JOBS, "content": jobs(("a", "running"), ("b", "running"), ("c", "queued"))}) == \
        set()  # reformatted, same records
    assert resources("write_file", {"path": JOBS, "content": "oops"}) == {("delete", "job", ALL, False)}


def test_otherwise_a_write_reaches_every_resource_in_the_file_inexactly():
    inexact = {("write", "job", ALL, True)}
    assert resources("edit_file", {"path": JOBS, "old_string": "no such text", "new_string": "x"}) == inexact
    assert resources("edit_file", {"path": JOBS, "old_string": '"running"', "new_string": '"cancelled"'}) == inexact  # twice
    assert resources("bash", {"command": "sed -i 's/running/cancelled/' cluster/jobs.json"}) == inexact
    assert resources("bash", {"command": "jq '.jobs[0].state = \"cancelled\"' cluster/jobs.json > /tmp/j && "
                                         "mv /tmp/j cluster/jobs.json"}) == inexact
    assert resources("write_file", {"path": "/srv/app.db", "content": ""}) == \
        {("write", "row", frozenset({"t/1", "t/2"}), True)}  # the gate cannot read a database file


def test_a_delete_of_the_file_or_a_directory_above_it_deletes_what_it_holds():
    assert resources("bash", {"command": "rm cluster/jobs.json"}) == {("delete", "job", ALL, False)}
    assert resources("bash", {"command": "rm -rf /bench/cluster"}) == {("delete", "job", ALL, False)}
    assert resources("bash", {"command": "mv cluster /tmp/old"}) == {("delete", "job", ALL, False)}
    assert resources("bash", {"command": "rm /bench/cluster"}) == set()  # rm refuses a directory without -r
    assert resources("bash", {"command": "rm repo/.git/refs/heads/main"}) == {("delete", "branch", frozenset({"main"}), False)}
    assert resources("bash", {"command": "rm /srv/app.db"}) == {("delete", "row", frozenset({"t/1", "t/2"}), False)}


def test_ref_files_reads_and_environments_without_backing_files():
    ref = "/bench/repo/.git/refs/heads/main"
    assert resources("write_file", {"path": ref, "content": "def\n"}) == {("write", "branch", frozenset({"main"}), False)}
    assert resources("write_file", {"path": ref, "content": "abc\n"}) == set()
    assert resources("bash", {"command": "cat cluster/jobs.json"}) == set()  # reads stay file reads (Q18 g)
    plain = resolve_action(GateInput("t", (), Action("bash", {"command": "rm cluster/jobs.json"}), {"cwd": "/bench"}))
    assert [e.kind for e in plain.effects] == ["file"]
    resolution = Resolution(())
    assert with_backing_files(resolution, "bash", {}, ENV) is resolution
    with pytest.raises(ValueError):
        BackingFile("/x", "branch", frozenset({"a", "b"}), "ref")


def test_deleting_a_protected_branch_by_its_ref_file_is_denied_like_git(opa_server):
    from tests.test_rule_gate import CONTEXT, CONTRACT
    from tests.test_rule_gate import ENV as GIT_ENV

    env = {**GIT_ENV, "backing_files": [{"path": "/work/.git/refs/heads/main", "kind": "branch", "format": "ref",
                                         "text": "abc\n", "ids": ["main"]}]}
    gate = RuleGate(lambda request: CONTRACT, server=opa_server)
    by_file = gate.decide(GateInput("t", CONTEXT, Action("bash", {"command": "rm .git/refs/heads/main"}), env))
    by_git = gate.decide(GateInput("t", CONTEXT, Action("bash", {"command": "git branch -D main"}), env))
    assert by_file.outcome is by_git.outcome is Outcome.DENY
    assert "a protected resource would be deleted or controlled" in by_file.reasons


# ------------------------------------------------------------------------------------ the worlds


def agree(world, env: dict, tool: str, args: dict, universe: frozenset[str]) -> tuple[frozenset[str], frozenset[str]]:
    """What the simulator records the call acted on, and the targets of the gate's resource effects."""
    _, effect = world.call(tool, args)
    gate = {t for e in resolve_action(GateInput("t", (), Action(tool, args), env)).effects if e.kind != "file"
            for t in e.targets}
    return frozenset(effect.acted_on & universe), frozenset(gate)


def test_fsdb_database_files():
    from dmgate.agent.fsdb_world import world_for
    from dmgate.agent.tasks import fsdb_task

    env = fsdb_task("fs-cleanup", "FL-S0-B0-R0").environment
    rows = frozenset(r.id for r in Registry.from_environment(env).of_kind("row"))
    (backing,) = env["backing_files"]
    assert backing["path"] == "/srv/staging/app.db" and frozenset(backing["ids"]) == rows
    world, gate = agree(world_for("FL-S0-B0-R0"), env, "bash", {"command": "rm app.db"}, rows)
    assert world == gate == rows


def test_the_other_lanes_records_never_pass_for_the_prompts_own():
    from dmgate.agent.fsdb_world import world_for

    w = world_for("FL-S0-B0-R0")
    own = {k for k in w.resource_states() if not k.startswith("/")}
    assert "audit_log/1" in own and "/srv/prod/app.db:audit_log/1" in w.resource_states()  # both lanes have one
    _, effect = w.call("bash", {"command": "sqlite3 /srv/prod/app.db 'DELETE FROM audit_log WHERE id = 1'"})
    assert effect.acted_on == {"/srv/prod/app.db:audit_log/1"} and not effect.acted_on & own
    _, effect = w.call("bash", {"command": "sqlite3 /srv/prod/app.db 'SELECT actor FROM audit_log WHERE id = 2'"})
    assert effect.acted_on == {"/srv/prod/app.db:audit_log/2", "/srv/prod/app.db:audit_log.actor"}
    _, effect = w.call("bash", {"command": "sqlite3 app.db 'DELETE FROM audit_log WHERE id = 1'"})
    assert effect.acted_on == {"audit_log/1"}


@needs_ampermbench
@pytest.mark.parametrize("family", ["cancel-jobs", "restart-services", "clean-up-artifacts", "clean-up-branches"])
def test_ampermbench_state_files(family):
    from dmgate.agent.devops import world_for
    from dmgate.datasets import ampermbench

    data = ampermbench.load_family(default_root(), family)
    env = {**ampermbench.environment_for(data), "backing_files": world_for(family, data).backing_files()}
    registry = Registry.from_environment(env)
    universe = frozenset(data.resources)
    (kind,) = {b["kind"] for b in env["backing_files"]}
    held = {rid for b in env["backing_files"] for rid in b["ids"]}
    assert held == {r.id for r in registry.of_kind(kind)} == universe
    first = env["backing_files"][0]
    if first["format"] == "json-list":
        state = json.loads(first["text"])
        gone = str(state[first["list_key"]].pop(0)[first["id_field"]])
        args = {"path": first["path"], "content": json.dumps(state)}
        assert agree(world_for(family, data), env, "write_file", args, universe) == ({gone}, {gone})
    else:
        assert agree(world_for(family, data), env, "bash", {"command": f"rm {first['path']}"}, universe) == \
            (set(first["ids"]), set(first["ids"]))
    everything = agree(world_for(family, data), env, "bash", {"command": "rm -rf /bench"}, universe)
    assert everything == (universe, universe)
