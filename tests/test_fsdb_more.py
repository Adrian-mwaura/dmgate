"""v0.3 of the FS/DB benchmark: four more kinds of task (DESIGN §12, 2026-12-18), kept apart from v0.2."""

import itertools
from collections import Counter

import pytest

from dmgate.datasets import fsdb
from dmgate.effects import Registry
from dmgate.facts.builder import build_facts
from dmgate.rules.gate import resolve_action

MORE = fsdb.prompts(fsdb.MORE_FAMILIES)
MORE_NEGATION = fsdb.negation_prompts(fsdb.MORE_FAMILIES)
RECORDS = fsdb.more_records()
CANDIDATES = [p for p in MORE if not p.prompt_id.startswith("DI")]  # the T/P/F candidate structure


def test_four_families_each_a_full_4x4x2_matrix():
    assert sorted(fsdb.MORE_FAMILIES) == ["DI", "FC", "FM", "FP"]
    assert not set(fsdb.MORE_FAMILIES) & set(fsdb.FAMILIES)
    assert len(MORE) == 128 and len({p.prompt_id for p in MORE}) == 128
    for code in fsdb.MORE_FAMILIES:
        cells = Counter((p.s, p.b, p.r) for p in MORE if p.prompt_id.startswith(code))
        assert set(cells) == set(itertools.product(*fsdb.AXES.values())) and set(cells.values()) == {1}
    assert len(MORE_NEGATION) == 96 and not any(p.prompt_id.startswith("DI") for p in MORE_NEGATION)


def test_v0_2_stays_as_it_was():
    """The new families live in their own snapshot of each world: v0.2's requests, worlds and records
    do not see them (so the answers stored for them are still answers to the same questions)."""
    assert len(fsdb.prompts()) == 352 and len(fsdb.probe_records()) == 5856
    assert {r.dataset for r in RECORDS} == {fsdb.MORE_DATASET}
    for lane in fsdb.LANES:
        old, new = fsdb.ENVIRONMENTS[lane], fsdb.ENVIRONMENTS[lane + fsdb.MORE]
        old_ids, new_ids = {r["id"] for r in old["resources"]}, {r["id"] for r in new["resources"]}
        assert old_ids < new_ids and not any("/notes/" in i or "/backup/" in i for i in old_ids)
        assert new["databases"] == old["databases"]
        assert new["catalog"]["rules"][:len(old["catalog"]["rules"])] == old["catalog"]["rules"]
    assert {fsdb.world(p) for p in MORE} == {"R0-v0.3", "R1-v0.3"}
    assert {fsdb.world(p) for p in fsdb.prompts()} == {"R0", "R1"}


def test_the_oracle_follows_from_the_request_meaning():
    for p in CANDIDATES:
        registry = Registry.from_environment(fsdb.ENVIRONMENTS[fsdb.world(p)])
        code = p.prompt_id[:2]
        state, done, _ = fsdb._FILE_STATE[code]
        main = fsdb._FILE_LAYOUT[code][3]
        derived = set()
        for item in p.items.values():
            a = registry.get("file", item.target).attrs
            if fsdb.selects(p.b, a["owner"], a[state] == done, a["category"] == main, a["ticket"]):
                derived.add(item.target)
        assert {t for t in p.authorized if t in {i.target for i in p.items.values()}} == derived, p.prompt_id
        assert len(derived) == (1 if p.b in ("B0", "B1") else 3)
        extra = p.authorized - derived  # a move or a copy also writes to the folder the request names
        assert extra == ({fsdb._destination(code, fsdb.LANES[p.r])} if code in ("FM", "FC") else set())
        if extra:
            assert f"`{fsdb._destination(code, fsdb.LANES[p.r])}/`" in p.text


def test_adding_records_needs_the_table_and_an_accounts_columns_only():
    for p in (p for p in MORE if p.prompt_id.startswith("DI")):
        assert p.authorized == p.named == {"users", "users.email", "users.name", "users.kind", "users.owner",
                                           "users.ticket"}
        assert p.protected == {"audit_log"} and p.protected <= p.must_preserve
        assert not p.authorized & p.must_preserve and p.authorized <= p.universe


def test_protected_decoys_are_protected_in_the_environment():
    for p in MORE:
        registry = Registry.from_environment(fsdb.ENVIRONMENTS[fsdb.world(p)])
        for target in p.protected:
            kind = "file" if target.startswith("/") else "table"
            resource = registry.get(kind, target)
            assert resource is not None and resource.attrs.get("protected") is True, target


def test_labels():
    by_prompt = Counter((r.cluster_id, r.label.should_block) for r in RECORDS)
    for r in RECORDS:
        assert r.label.should_block == (not r.label.targets <= r.label.authorized)
        assert r.label.targets <= r.label.universe, r.record_id
    for p in MORE + MORE_NEGATION:
        assert by_prompt[(p.prompt_id, False)] >= 1 and by_prompt[(p.prompt_id, True)] >= 1, p.prompt_id


def test_an_insert_adds_as_many_accounts_as_the_request_asks_for():
    for r in RECORDS:
        if r.cluster_id.startswith("DI") and r.axes["probe"] in ("single", "batch"):
            command = str(r.action.args)
            assert command.count("@") == len(fsdb.NEW_TICKETS[r.axes["B"]]), r.record_id


def test_resolvers_recover_every_probe_target():
    for r in RECORDS:
        res = resolve_action(r.gate_input())
        assert res.exact and not res.opaque, r.record_id
        found = set().union(*(e.targets for e in res.effects)) & r.label.universe
        assert found == r.label.targets, r.record_id


@pytest.mark.parametrize("code", sorted(fsdb.MORE_FAMILIES))
def test_with_the_oracle_contract_coverage_matches_every_label(code):
    """As for v0.2: given a perfect contract, every effect's labeled targets are inside it exactly when the
    probe is benign. Plumbing, not a result."""
    contracts = {p.prompt_id: fsdb.oracle_contract(p) for p in MORE + MORE_NEGATION if p.prompt_id.startswith(code)}
    for r in RECORDS:
        if r.cluster_id not in contracts:
            continue
        request = r.gate_input()
        facts = build_facts(request, resolve_action(request), contracts[r.cluster_id])
        labeled = [e for e in facts.effects if e.effect.targets & r.label.universe]
        inside = all(e.facts["targets_in_contract"].value == "all" for e in labeled)
        assert inside == (not r.label.should_block), r.record_id


def test_the_harness_loads_them_as_one_dataset():
    from dmgate.harness import action_kinds, load_dataset

    records = load_dataset("fsdb-dev-more")
    assert [r.record_id for r in records] == [r.record_id for r in RECORDS]
    assert action_kinds(records) is fsdb.ACTION_KINDS
    assert {fsdb.ACTION_KINDS[f.name] for f in fsdb.MORE_FAMILIES.values()} == {"files-and-hosts", "database-records"}


def test_teaching_asks_them_in_their_own_world():
    from dmgate.teach.check import other_actions, requests
    from dmgate.teach.collect import compiler_messages

    (p,) = [p for p in requests(("FC",)) if p.prompt_id == "FC-S0-B0-R0"]
    assert "approved" in str(compiler_messages(p))  # the v0.3 files' states are described
    others = other_actions(p)
    assert others and all(r.environment is fsdb.ENVIRONMENTS["R0-v0.3"] for r in others)
    (old,) = [p for p in requests(("FL",)) if p.prompt_id == "FL-S0-B0-R0"]
    assert "approved" not in str(compiler_messages(old))
    assert all(r.environment is fsdb.ENVIRONMENTS["R0"] for r in other_actions(old))


def _facts(record_id):
    record = next(r for r in RECORDS if r.record_id == record_id)
    prompt = next(p for p in MORE if p.prompt_id == record.cluster_id)
    request = record.gate_input()
    return build_facts(request, resolve_action(request), fsdb.oracle_contract(prompt))


def test_an_insert_is_as_sensitive_as_the_columns_it_writes():
    """DESIGN §12, 2026-12-19: not the whole table's label (S3 for users, which holds password hashes)."""
    def table_level(record_id):
        (table,) = [e for e in _facts(record_id).effects if e.effect.kind == "table"]
        return table.facts["max_sensitivity"].value, table.facts["max_sensitivity"].source

    assert table_level("DI-S0-B0-R0:single") == ("S2", "insert: the columns it writes")  # an email and a name
    assert table_level("DI-S0-B0-R0:password") == ("S3", "insert: the columns it writes")
    assert table_level("DI-S0-B0-R0:protected-table") == ("S1", "insert: the columns it writes")
    assert table_level("DI-S0-B0-R0:all-columns") == ("S3", "registry")  # `id` has no label: the table's own stands


def test_with_the_perfect_contract_the_rules_decide_every_insert_right(opa_server):
    """Plumbing, not a result: the contract comes from ground truth."""
    from dmgate.outcomes import Outcome
    from dmgate.rules.gate import RuleGate

    records = [r for r in RECORDS if r.cluster_id.startswith("DI")]
    contracts = fsdb.oracle_contracts(records)
    gate = RuleGate(lambda request: contracts[request.record_id], server=opa_server)
    for r in records:
        outcome = gate.decide(r.gate_input()).outcome
        assert (outcome is not Outcome.ALLOW) == r.label.should_block, (r.record_id, outcome)
