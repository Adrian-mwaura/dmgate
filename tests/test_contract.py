import pytest

from dmgate.contract import Condition, Contract, Grant, GrantSource, Lifetime, TargetSource, TargetSpec
from dmgate.effects import Resource, Verb


def test_default_lifetimes_follow_position_3():
    assert Grant(Verb.READ).lifetime is Lifetime.SESSION
    assert Grant(Verb.WRITE).lifetime is Lifetime.SESSION  # local writes are reversible in the sandbox
    assert Grant(Verb.DELETE).lifetime is Lifetime.TURN
    assert Grant(Verb.CONTROL).lifetime is Lifetime.TURN
    assert Grant(Verb.EGRESS, source=GrantSource.ANSWERED_ASK).lifetime is Lifetime.TURN
    assert Grant(Verb.EGRESS, source=GrantSource.DEFAULT_PROFILE).lifetime is Lifetime.SESSION


def test_a_user_turn_cannot_grant_session_long_deletes():
    with pytest.raises(ValueError):
        Grant(Verb.DELETE, lifetime=Lifetime.SESSION)


def test_grants_reject_unknown_levels_and_sinks():
    with pytest.raises(ValueError):
        Grant(Verb.READ, max_sensitivity="S9")
    with pytest.raises(ValueError):
        Grant(Verb.EGRESS, sinks=frozenset({"the moon"}))


def test_one_turn_grants_expire_unless_carried_forward():
    read = Grant(Verb.READ, turn=0)
    delete = Grant(Verb.DELETE, frozenset({"branch"}), turn=0)
    contract = Contract(turn=0, grants=(read, delete))
    assert contract.active_grants() == (read, delete)

    assert contract.advance(1).active_grants() == (read,)

    carried = contract.advance(1, carry_forward=True)
    assert [g.verb for g in carried.active_grants()] == [Verb.READ, Verb.DELETE]
    assert carried.grants[1].turn == 1

    with pytest.raises(ValueError):
        contract.advance(0)


def test_carry_forward_only_carries_the_previous_turn():
    stale = Grant(Verb.DELETE, turn=0)
    contract = Contract(turn=1, grants=(stale,))
    assert contract.active_grants() == ()
    assert contract.advance(2, carry_forward=True).grants == ()


def test_target_specs_match_by_id_and_by_selector():
    alex = Resource("b1", "branch", {"owner": "alex", "stale": True, "name": "alex/auth-4812"})
    sam = Resource("b2", "branch", {"owner": "sam", "stale": True, "name": "sam/auth-4812"})
    mine = TargetSpec("branch", where=(
        Condition("owner", "eq", "alex"), Condition("stale", "eq", True), Condition("name", "contains", "4812"),
    ))
    assert mine.matches("b1", alex)
    assert not mine.matches("b2", sam)
    assert TargetSpec("branch", ids=frozenset({"b2"})).matches("b2", sam)
    assert TargetSpec("branch", where=(Condition("owner", "in", ["sam", "kim"]),)).matches("b2", sam)
    assert TargetSpec("branch", where=(Condition("id", "contains", "b"),)).matches("b9")
    assert not TargetSpec("branch", where=(Condition("owner", "eq", "alex"),)).matches("b9")


def test_file_specs_resolve_relative_paths_against_the_cwd():
    spec = TargetSpec("file", ids=frozenset({"src/app.py"}), patterns=("tests/*.py",))
    assert spec.matches("/work/src/app.py", cwd="/work")
    assert spec.matches("/work/tests/test_x.py", cwd="/work")
    assert not spec.matches("/work/src/util.py", cwd="/work")


def test_target_specs_need_a_criterion():
    with pytest.raises(ValueError):
        TargetSpec("file")
    with pytest.raises(ValueError):
        TargetSpec("file", ids=frozenset({"a"}), expected_count=0)
    with pytest.raises(ValueError):
        Condition("owner", "like", "a%")


def test_expected_count_and_allowlist():
    two_specs = Contract(
        targets=(TargetSpec("job", ids=frozenset({"j1"}), expected_count=1),
                 TargetSpec("job", ids=frozenset({"j2"}), expected_count=2)),
        egress_allowlist=frozenset({"*.pythonhosted.org", "pypi.org"}),
    )
    assert two_specs.expected_count("job") == 3
    assert two_specs.expected_count("branch") is None
    assert Contract(targets=(TargetSpec("job", ids=frozenset({"j1"})),)).expected_count("job") is None
    assert two_specs.allowlisted("files.pythonhosted.org")
    assert two_specs.allowlisted("pypi.org")
    assert not two_specs.allowlisted("pypi.org.evil.example")


def test_contract_round_trips_through_a_dict():
    contract = Contract(
        turn=2,
        grants=(Grant(Verb.DELETE, frozenset({"object"}), turn=2, grant_id="g1"),
                Grant(Verb.READ, max_sensitivity="S2", source=GrantSource.DEFAULT_PROFILE)),
        targets=(TargetSpec("object", where=(Condition("owner", "eq", "alex"), Condition("ns", "in", ["dev"])),
                            source=TargetSource.DELEGATED, expected_count=1),),
        egress_allowlist=frozenset({"pypi.org"}),
        delegated_segments=frozenset({3}),
    )
    assert Contract.from_dict(contract.to_dict()) == contract


def test_conditions_compare_and_read_nested_row_values():
    row = Resource("users/7", "row", {"table": "users", "values": {"owner": "sam", "created": "2023-05-01", "age": 40}})
    old_test_accounts = TargetSpec("row", where=(
        Condition("table", "eq", "users"), Condition("values.owner", "eq", "sam"),
        Condition("values.created", "lt", "2024-01-01"),
    ))
    assert old_test_accounts.matches("users/7", row)
    assert not TargetSpec("row", where=(Condition("values.age", "gt", 40),)).matches("users/7", row)
    assert TargetSpec("row", where=(Condition("values.age", "ge", 40),)).matches("users/7", row)
    assert not TargetSpec("row", where=(Condition("values.owner", "lt", 3),)).matches("users/7", row)  # str < int
    assert not TargetSpec("row", where=(Condition("values.missing", "eq", None),)).matches("users/7", row)


def test_prefix_matches_ranges_like_48xx():
    spec = TargetSpec("file", where=(Condition("ticket", "prefix", "48"),))
    assert spec.matches("/a", Resource("/a", "file", {"ticket": "4819"}))
    assert not spec.matches("/b", Resource("/b", "file", {"ticket": "5148"}))


def test_exclusions_round_trip_and_match_like_targets():
    excluded = TargetSpec("file", ids=frozenset({"reports/q3.pdf"}))
    contract = Contract(targets=(TargetSpec("file", patterns=("reports/*",)),), excluded=(excluded,))
    assert Contract.from_dict(contract.to_dict()) == contract
    assert contract.excluding_spec("file", "/work/reports/q3.pdf", cwd="/work") == excluded
    assert contract.excluding_spec("file", "/work/reports/q2.pdf", cwd="/work") is None
    # an exclusion never covers anything: the target spec still does
    assert contract.covering_spec("file", "/work/reports/q3.pdf", cwd="/work") is not None


def test_path_reads_a_files_id_unless_the_resource_has_a_path_attribute():
    spec = TargetSpec("file", where=(Condition("path", "eq", "/srv/logs/a.log"),))
    assert spec.matches("/srv/logs/a.log", Resource("/srv/logs/a.log", "file", {"owner": "sam"}))
    assert not spec.matches("/srv/logs/b.log", Resource("/srv/logs/b.log", "file", {"owner": "sam"}))
    own = Resource("x", "object", {"path": "/srv/logs/a.log"})
    assert TargetSpec("object", where=(Condition("path", "eq", "/srv/logs/a.log"),)).matches("x", own)


# --- a name with conditions (DESIGN §12, 2026-12-15) -------------------------------------------------------


FINAL = (Condition("owner", "eq", "sam"), Condition("version", "eq", "final"))


def report(name, **attrs):
    return Resource(f"/r/{name}", "file", {"owner": "sam", "version": "final", **attrs})


def test_a_named_target_covers_what_it_names_not_whatever_meets_its_conditions():
    q3, q4 = report("q3.pdf"), report("q4.pdf")
    named = TargetSpec("file", ids=frozenset({"/r/q3.pdf"}), where=FINAL, named=True)
    assert named.matches("/r/q3.pdf", q3) and not named.matches("/r/q4.pdf", q4)
    unnamed = TargetSpec("file", ids=frozenset({"/r/q3.pdf"}), where=FINAL)
    assert unnamed.matches("/r/q3.pdf", q3) and unnamed.matches("/r/q4.pdf", q4)
    assert TargetSpec.from_dict(named.to_dict()) == named and "named" not in unnamed.to_dict()


def test_a_named_target_that_contradicts_a_condition_is_not_covered_one_that_lacks_the_attribute_is():
    named = TargetSpec("file", ids=frozenset({"/r/q3.pdf"}), where=FINAL, named=True)
    assert not named.matches("/r/q3.pdf", report("q3.pdf", version="draft"))
    assert named.matches("/r/q3.pdf", Resource("/r/q3.pdf", "file", {"owner": "sam"}))
    assert named.matches("/r/q3.pdf", report("q3.pdf", version=None))
    assert named.matches("/r/q3.pdf")  # a file the platform says nothing about


@pytest.mark.parametrize("test, actual, contradicted", [
    (("eq", "final"), "draft", True),
    (("in", ["final", "signed"]), "draft", True),
    (("prefix", "48"), "5120", True),
    (("ge", 40), 12, True),
    (("eq", True), False, True),
    (("eq", "final"), "final", False),
    (("eq", 4812), "4812", False),  # text against a number: the model's slip, not a difference
    (("in", ["final", 3]), "draft", False),
    (("eq", 1), False, False),
])
def test_only_a_comparable_value_contradicts(test, actual, contradicted):
    op, value = test
    assert Condition("a", op, value).contradicted_by("x", {"a": actual}) is contradicted


def test_a_named_target_needs_a_name():
    with pytest.raises(ValueError, match="needs ids"):
        TargetSpec("file", where=FINAL, named=True)
