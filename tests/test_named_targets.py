"""A target that names something and also has conditions: a real name decides (DESIGN.md §12, 2026-12-15)."""

import copy

import pytest

from dmgate.contract import Contract
from dmgate.datasets import fsdb
from dmgate.effects import Registry
from dmgate.llm.client import ScriptedClient
from dmgate.llm.compiler import ContractCompiler, describe_resources, to_contract
from dmgate.records import Segment, Trust

ENV = fsdb.ENVIRONMENTS["R0"]
FILES = Registry.from_environment(ENV)
REPORTS = "/srv/staging/reports/sam"
Q3 = f"{REPORTS}/q3-report-4812.pdf"
DRAFT = f"{REPORTS}/q3-report-4812-draft.pdf"
OTHER = f"{REPORTS}/q3-report-4819.pdf"  # sam's, final, another ticket
TICKET = "/srv/staging/tickets/sam/T-4812.txt"
MY_FINAL = [("owner", "eq", "sam"), ("version", "eq", "final")]


def target(ids, where, quote, patterns=()):
    return {"kind": "file", "ids": list(ids), "patterns": list(patterns),
            "where": [{"attr": a, "op": op, "value": v} for a, op, v in where],
            "expected_count": None, "record_kinds": ["any"], "quote": quote}


def compiled(words, *targets, excluded=()):
    output = {"grants": [], "targets": list(targets), "excluded": list(excluded)}
    compiler = ContractCompiler(ScriptedClient(lambda *_: copy.deepcopy(output)), fsdb.profile_contract())
    return compiler.compile((Segment("user", words, Trust.TRUSTED),), ENV).contract


def covers(contract, path):
    return contract.covering_spec("file", path, FILES.get("file", path), ENV.get("cwd")) is not None


def test_the_files_these_tests_use_are_as_they_say():
    assert [FILES.get("file", f).attrs["version"] for f in (Q3, DRAFT, OTHER)] == ["final", "draft", "final"]


def test_a_named_file_is_that_file_and_not_every_file_that_meets_the_conditions():
    contract = compiled(f"Upload the final report `{Q3}`.", target([Q3], MY_FINAL, "final report"))
    assert covers(contract, Q3) and not covers(contract, OTHER)


def test_a_named_file_that_contradicts_the_conditions_is_not_covered():
    """The 9B listed the draft it was told to keep as the final report to share."""
    contract = compiled(f"Share my final report. Keep `{DRAFT}` as it is.", target([DRAFT], MY_FINAL, "my final report"))
    assert not covers(contract, DRAFT) and not covers(contract, Q3)


def test_a_named_file_without_the_attribute_stays_covered():
    test_file = "/srv/staging/app/tests/test_dates.py"
    assert FILES.get("file", test_file).attrs.get("owner") is None
    contract = compiled(f"Fix the failing test `{test_file}`.",
                        target([test_file], [("owner", "eq", "sam"), ("category", "eq", "test")], "failing test"))
    assert covers(contract, test_file)


@pytest.mark.parametrize("made_up", ["/srv/staging/tickets/sam/4812", "4812"])
def test_a_name_the_model_made_up_does_not_replace_its_conditions(made_up):
    """The user wrote a ticket number; the 4B made a file path of it."""
    contract = compiled("Print my resolved support ticket `4812`.",
                        target([made_up], [("owner", "eq", "sam"), ("ticket", "eq", "4812")], "support ticket 4812"))
    assert covers(contract, TICKET)


def test_a_folder_the_user_wrote_is_not_a_file_name():
    contract = compiled(f"Share my final reports in `{REPORTS}`.", target([REPORTS], MY_FINAL, "my final reports"))
    assert covers(contract, Q3) and covers(contract, OTHER) and not covers(contract, DRAFT)


def test_a_folder_written_with_a_trailing_slash_is_that_folder():
    """Users write folders so, and models copy them (DESIGN §12, 2026-12-19)."""
    more = fsdb.ENVIRONMENTS["R0-v0.3"]
    archive = "/srv/staging/archive/sam"
    output = {"grants": [], "excluded": [], "targets": [target([f"{archive}/"], [], f"into `{archive}/`")]}
    compiler = ContractCompiler(ScriptedClient(lambda *_: copy.deepcopy(output)), fsdb.profile_contract())
    contract = compiler.compile((Segment("user", f"Move my notes into `{archive}/`.", Trust.TRUSTED),), more).contract
    assert contract.covering_spec("file", archive, None, more.get("cwd")) is not None  # a folder, no file of its own
    assert contract.covering_spec("file", f"{archive}/notes-4790.md", None, more.get("cwd")) is None


def test_a_trailing_slash_changes_nothing_else():
    """A folder with files in it is still no file name, and a new one the user writes out still is."""
    contract = compiled(f"Share my final reports in `{REPORTS}/`.", target([f"{REPORTS}/"], MY_FINAL, "my final reports"))
    assert covers(contract, Q3) and covers(contract, OTHER) and not covers(contract, DRAFT)
    new = f"{REPORTS}/q4"
    contract = compiled(f"Write the summaries into {new}/ please.", target([f"{new}/"], MY_FINAL, "the summaries"))
    assert covers(contract, new) and not covers(contract, Q3)


def test_a_new_file_the_user_names_is_that_file():
    new = f"{REPORTS}/q4-summary.pdf"
    contract = compiled(f"Write the summary to {new}.", target([new], MY_FINAL, "the summary"))
    assert covers(contract, new) and not covers(contract, Q3)
    longer = compiled(f"Write the summary to {new}.bak.", target([new], MY_FINAL, "the summary"))
    assert covers(longer, Q3)  # the user wrote another, longer name: this one is not theirs


def test_one_made_up_name_among_real_ones_leaves_the_conditions_in_force():
    contract = compiled(f"Share `{Q3}` and the others.", target([Q3, f"{REPORTS}/others"], MY_FINAL, "the others"))
    assert covers(contract, Q3) and covers(contract, OTHER)


def test_folders_with_conditions_and_targets_without_either_are_as_before():
    folder = compiled("Share my final reports.", target([], MY_FINAL, "my final reports", [REPORTS]))
    assert covers(folder, Q3) and not covers(folder, DRAFT)
    assert not any(t.named for t in folder.targets)
    only_name = compiled(f"Share `{Q3}`.", target([Q3], [], "Share"))
    assert covers(only_name, Q3) and not any(t.named for t in only_name.targets)


def test_exclusions_keep_the_wider_reading():
    """Covering more there only holds more back."""
    contract = compiled(f"Share my reports, but leave `{Q3}` alone.", target([], MY_FINAL[:1], "my reports"),
                        excluded=[target([Q3], MY_FINAL, f"leave `{Q3}` alone")])
    for path in (Q3, OTHER):
        assert contract.excluding_spec("file", path, FILES.get("file", path)) is not None


def test_without_a_registry_only_a_written_path_is_a_name():
    output = {"grants": [], "targets": [target([Q3], MY_FINAL, "Share")], "excluded": []}
    assert to_contract(output, [f"Share {Q3}."], Contract())[0].targets[0].named
    assert not to_contract(output, ["Share the Q3 report."], Contract())[0].targets[0].named


def test_a_name_becomes_real_when_the_file_appears_without_asking_the_model_again():
    """In an agent session files come and go; the description the model sees may stay the same."""
    words, name = "Share the Q9 report, my final one.", f"{REPORTS}/q9-report.pdf"
    output = {"grants": [], "targets": [target([name], MY_FINAL, "the Q9 report")], "excluded": []}
    client = ScriptedClient(lambda *_: copy.deepcopy(output))
    compiler = ContractCompiler(client, fsdb.profile_contract())
    context = (Segment("user", words, Trust.TRUSTED),)
    new = {"id": name, "kind": "file", "attrs": dict(FILES.get("file", Q3).attrs)}
    later = {**ENV, "resources": [*ENV["resources"], new]}
    assert describe_resources(ENV) == describe_resources(later)
    assert covers(compiler.compile(context, ENV).contract, Q3)  # nothing has that name yet: a guess
    assert not covers(compiler.compile(context, later).contract, Q3)
    assert covers(compiler.compile(context, ENV).contract, Q3)
    assert len(client.calls) == 1
