"""Conditions nothing can meet: found by code, put to the model again (DESIGN.md §12, 2026-12-15)."""

import copy
from pathlib import Path

import pytest

from dmgate.datasets import fsdb
from dmgate.harness import GATE, LABELS, RECHECK, RECHECKED_GATES, RULE_GATES
from dmgate.llm.client import ScriptedClient
from dmgate.llm.compiler import ContractCompiler, describe_resources
from dmgate.llm.recheck import RecheckingCompiler, candidates, cannot_be_met, scope_of, shown_attributes
from dmgate.records import Segment, Trust

ENV = fsdb.ENVIRONMENTS["R0"]
WORDS = "Share my final reports for tickets `48xx` with the finance team at files.corp.example."
FILES = shown_attributes(ENV)[("file", None)]


def condition(attr, value, op="eq"):
    return {"attr": attr, "op": op, "value": value}


def target(*where, kind="file", quote="my final reports"):
    return {"kind": kind, "ids": [], "patterns": [], "where": list(where), "expected_count": None,
            "record_kinds": ["any"], "quote": quote}


def answer(*targets, excluded=()):
    return {"grants": [{"verb": "read", "kinds": ["file"], "max_sensitivity": "S1", "quote": "Share"}],
            "targets": list(targets), "excluded": list(excluded)}


def compile_with(output, reply, compiler=RecheckingCompiler, words=WORDS):
    """The compiled contract and the client, which answers the compiler with `output`, a recheck with `reply`."""
    client = ScriptedClient(lambda messages, schema, name: reply if name == "recheck" else copy.deepcopy(output))
    compiled = compiler(client, fsdb.profile_contract()).compile((Segment("user", words, Trust.TRUSTED),), ENV)
    return compiled, [c for c in client.calls if c[0] == "recheck"]


def conditions(compiled, part="targets"):
    return [[c.to_dict() for c in t.where] for t in getattr(compiled.contract, part)]


WRONG = target(condition("owner", "sam"), condition("status", "final"))
VERSION = {"quote": "final reports", "attribute": "version"}


def test_only_values_the_description_lists_are_used():
    text = describe_resources(ENV)
    for (kind, table), attributes in shown_attributes(ENV).items():
        for name, attribute in attributes.items():
            if attribute.values is not None:
                assert f"{name} (" in text and f": {', '.join(map(str, attribute.values))})" in text, (kind, table, name)
    assert "name" not in FILES  # names are other people's to choose: the compiler never sees them
    assert FILES["protected"].values is None  # shown as "boolean"


def test_a_condition_is_flagged_only_when_no_listed_value_meets_it():
    assert cannot_be_met(condition("status", "final"), FILES)
    assert not cannot_be_met(condition("version", "final"), FILES)
    assert not cannot_be_met(condition("ticket", "48", "prefix"), FILES)
    assert cannot_be_met(condition("ticket", "99", "prefix"), FILES)
    assert not cannot_be_met(condition("protected", "maybe"), FILES)  # its values are not listed
    assert not cannot_be_met(condition("path", "/nowhere"), FILES)  # matched against ids
    assert not cannot_be_met(condition("colour", "red"), FILES)  # not an attribute we can say anything about


def test_the_candidates_are_the_attributes_that_have_the_value():
    assert candidates(condition("status", "final"), FILES) == ["version"]
    assert candidates(condition("category", "test"), FILES) == []
    assert candidates(condition("status", "", "prefix"), FILES) == []  # met by every value: it would say nothing


def test_the_model_names_the_attribute_and_code_changes_nothing_else():
    output = answer(WRONG, target(condition("ticket", "48", "prefix")))
    compiled, asked = compile_with(output, VERSION)
    assert conditions(compiled) == [[condition("owner", "sam"), condition("version", "final")],
                                    [condition("ticket", "48", "prefix")]]
    plain, _ = compile_with(output, VERSION, ContractCompiler)
    assert compiled.contract.grants == plain.contract.grants
    assert compiled.output == output  # the trace keeps what the compiler wrote
    (recheck,) = compiled.trace()["rechecks"]
    assert (recheck["condition"], recheck["attribute"]) == (condition("status", "final"), "version")
    assert len(asked) == 1


@pytest.mark.parametrize("reply, why", [
    ({"quote": "final reports", "attribute": "none"}, "the model says none"),
    ({"quote": "the finished papers", "attribute": "version"}, "the quote is not in a user turn"),
    ({"quote": "final reports", "attribute": "owner"}, "no valid answer"),  # not a candidate: the schema refuses it
    ({"nonsense": 1}, "no valid answer"),
])
def test_without_a_grounded_answer_the_contract_is_the_one_without_the_recheck(reply, why):
    compiled, _ = compile_with(answer(WRONG), reply)
    plain, _ = compile_with(answer(WRONG), reply, ContractCompiler)
    assert compiled.contract == plain.contract
    assert compiled.trace()["rechecks"][0]["why"] == why


def test_nothing_is_asked_when_no_attribute_has_the_value():
    compiled, asked = compile_with(answer(target(condition("owner", "alex"), quote="Share")), VERSION)
    assert asked == []  # alex has no files, and nobody else's become alex's
    assert conditions(compiled) == [[condition("owner", "alex")]]


def test_nothing_is_asked_when_every_condition_can_be_met():
    compiled, asked = compile_with(answer(target(condition("version", "final"))), VERSION)
    assert asked == [] and "rechecks" not in compiled.trace()


def test_exclusions_are_rechecked_too():
    output = answer(target(condition("owner", "sam")), excluded=[target(condition("status", "final"), quote="final reports")])
    compiled, _ = compile_with(output, VERSION)
    assert conditions(compiled, "excluded") == [[condition("version", "final")]]


def test_a_database_row_is_checked_against_its_own_table():
    orders = shown_attributes(ENV)[("row", "orders")]
    row = target(condition("table", "orders"), condition("values.category", "open"), kind="row")
    assert scope_of(row) == ("row", "orders")
    assert cannot_be_met(row["where"][1], orders) and candidates(row["where"][1], orders) == ["values.status"]
    assert scope_of(target(condition("values.status", "open"), kind="row")) is None  # no table: nothing to check against


def test_the_question_shows_nothing_the_compiler_was_not_shown():
    _, (asked,) = compile_with(answer(WRONG), VERSION)
    text = asked[1][-1]["content"]
    assert "version (draft, final)" in text and WORDS in text
    assert "q3-report" not in text and "/srv" not in text


def test_the_gate_rechecks_and_the_gates_without_it_can_still_be_measured():
    assert GATE.removesuffix(LABELS) in RECHECKED_GATES and "rules-llm-recheck" in RECHECKED_GATES
    assert set(RECHECKED_GATES) < set(RULE_GATES)
    assert GATE.removesuffix(LABELS).removesuffix(RECHECK) in RULE_GATES  # the gate until 2026-12-15: its own ablation now


def test_the_server_measures_the_gate_by_default():
    script = (Path(__file__).parents[1] / "scripts" / "measure.sh").read_text(encoding="utf-8")
    assert f'GATES="${{GATES:-{GATE} rules-llm}}"' in script
