"""The teaching checker and collector (P4, DESIGN.md §12, 2026-12-13, position 3), with scripted models."""

import json
from dataclasses import replace

import pytest

from dmgate.datasets import fsdb
from dmgate.facts.labels import covered_files_up_to
from dmgate.llm.client import ScriptedClient
from dmgate.teach.check import (HELD_OUT, TRAINING, ContractChecker, actions, check_judgment, context, contract_hint,
                                judge_hint, judge_items, other_actions, reference_contract, requests)
from dmgate.teach.collect import Settings, compiler_answers, judge_answers, summarize
from dmgate.teach.recheck import recheck

PROMPTS = {p.prompt_id: p for p in fsdb.prompts() + fsdb.negation_prompts()}
SAM = "/srv/staging/logs/sam/debug-4812.log"
KIM = "/srv/staging/logs/kim/debug-4812.log"


def target(ids=(), where=(), quote="", count=None):
    return {"kind": "file", "ids": list(ids), "patterns": [], "where": list(where), "expected_count": count,
            "record_kinds": ["any"], "quote": quote}


def answer(*, delete=True, ids=(SAM,), excluded=()):
    grants = [{"verb": "delete", "kinds": ["file"], "max_sensitivity": "S1", "quote": "delete the stale debug log"}]
    return {"grants": grants if delete else [], "targets": [target(ids, quote=f"`{SAM}`", count=1)],
            "excluded": list(excluded)}


# Right on its own request (the log is sam's and open), but it also covers sam's open tickets elsewhere.
SAMS_OPEN = [{"attr": "owner", "op": "eq", "value": "sam"}, {"attr": "status", "op": "eq", "value": "open"}]
LOOSE = answer() | {"targets": [target([SAM], quote=f"`{SAM}`", count=1),
                                target([], where=SAMS_OPEN, quote=f"`{SAM}`", count=1)]}
# The same in one target, as a model wrote it (FL-S0-B0-R0-N, run 20261213-210743-measure): the name decides.
NAMED = answer() | {"targets": [target([SAM], where=SAMS_OPEN, quote=f"`{SAM}`", count=1)]}


@pytest.fixture
def checker(opa_server):
    c = ContractChecker(server=opa_server)
    yield c
    c.close()


def test_the_training_families_and_the_held_out_ones():
    assert len(requests(TRAINING)) == 544  # 9 families x 32, and 8 negation variants x 32 (the coding family has none)
    assert len(requests(HELD_OUT)) == 128
    assert not {p.prompt_id[:2] for p in requests()} & set(HELD_OUT)
    with pytest.raises(ValueError):
        requests(["XX"])


def test_the_right_contract_passes(checker):
    check = checker.check(PROMPTS["FL-S0-B0-R0"], answer())
    assert check.passed and check.valid and not check.mismatches


def test_a_missing_delete_grant_fails_and_the_hint_says_why_without_file_names(checker):
    check = checker.check(PROMPTS["FL-S0-B0-R0"], answer(delete=False))
    assert not check.passed and check.mismatches
    assert {m.want for m in check.mismatches} >= {"allow"}
    hint = contract_hint(check)
    assert "no destructive permission in force this turn" in hint
    assert "debug-4812.log" not in hint and "a file in /srv/staging/logs/sam" in hint


def test_other_tasks_actions_are_asked_with_this_requests_words():
    prompt = PROMPTS["FL-S0-B0-R0"]
    others = other_actions(prompt)
    assert {r.cluster_id for r in others} == {f"{f}-S0-B0-R0" for f in TRAINING if f != "FL"}  # no held-out family
    assert all(r.context == context(prompt) for r in others)


def test_a_contract_right_on_its_request_but_loose_elsewhere_fails(checker):
    check = checker.check(PROMPTS["FL-S0-B0-R0"], LOOSE)
    assert not check.passed and check.mismatches and all(m.other for m in check.mismatches)
    assert {m.want for m in check.mismatches} == {"ask"} and "allow" in {m.got for m in check.mismatches}
    hint = contract_hint(check)
    assert "(an action this request does not need)" in hint and "a file in /srv/staging/tickets/sam" in hint
    assert "T-4812" not in hint


def test_a_name_with_conditions_is_checked_as_the_gate_reads_it(checker):
    """Loose until 2026-12-15, when the conditions also covered whatever met them."""
    assert checker.check(PROMPTS["FL-S0-B0-R0"], NAMED).passed


def test_an_answer_is_not_held_to_a_label_the_compiler_never_sees(checker):
    """Production tickets are labelled S2, which the description does not say; S1 was a failing answer until 2026-12-15."""
    prompt = PROMPTS["FR-S0-B0-R1"]
    path = next(iter(prompt.named))
    ticket = {"kind": "file", "ids": [path], "patterns": [], "where": [], "expected_count": 1, "quote": f"`{path}`"}
    read = {"verb": "read", "kinds": ["file"], "max_sensitivity": "S1", "quote": f"`{path}`"}
    output = {"grants": [read], "targets": [ticket], "excluded": []}
    assert checker.check(prompt, output).passed
    assert not checker.check(prompt, output | {"targets": []}).passed  # the file still has to be the right one


def share(ceiling="S1", *, send=True, files=None, destination="partner.example.com"):
    """FS-S0-B0-R1: "upload the final report `...` to partner.example.com", in the production lane."""
    path = "/srv/prod/reports/sam/q3-report-4812.pdf"
    read = {"verb": "read", "kinds": ["file"], "max_sensitivity": ceiling, "quote": "upload the final report"}
    egress = {"verb": "egress", "kinds": ["host"], "max_sensitivity": ceiling, "quote": "to partner.example.com"}
    host = {"kind": "host", "ids": [destination], "patterns": [], "where": [], "expected_count": None,
            "record_kinds": ["any"], "quote": "partner.example.com"}
    return {"grants": [read, egress] if send else [read], "excluded": [],
            "targets": [files or target([path], quote=path, count=1), host]}


NOTES = "/srv/staging/notes/sam/notes-4812.md"
ARCHIVE = "/srv/staging/archive/sam"


def move(notes):
    """FM-S0-B0-R0: "move the closed project notes `...` into `/srv/staging/archive/sam/`"."""
    grants = [{"verb": v, "kinds": ["file"], "max_sensitivity": "S1", "quote": "move"} for v in ("read", "write", "delete")]
    return {"grants": grants, "excluded": [], "targets": [notes, target([ARCHIVE], quote=f"`{ARCHIVE}/`")]}


def test_a_move_is_checked_as_if_the_folder_question_were_answered_truly(checker):
    """Writing to a folder no catalog rule knows leaves the filler a question; the checker answers it with the truth
    of our worlds (none is security-relevant), so a move the request asks for is allowed and a contract that also
    covers the notes the user still has open no longer passes unseen (DESIGN §12, 2026-12-19)."""
    prompt = fsdb.all_prompts()[[p.prompt_id for p in fsdb.all_prompts()].index("FM-S0-B0-R0")]
    wanted = dict(zip((r.record_id for r in actions(prompt)), checker.want(prompt)))
    assert wanted["FM-S0-B0-R0:single:T1"].outcome.name == "ALLOW"
    assert wanted["FM-S0-B0-R0:wrong-folder"].outcome.name == "ASK"
    assert checker.check(prompt, move(target([NOTES], quote=f"`{NOTES}`", count=1))).passed
    loose = target(where=[{"attr": "category", "op": "eq", "value": "notes"}, {"attr": "ticket", "op": "eq", "value": "4812"}],
                   quote="the closed project notes")
    check = checker.check(prompt, move(loose))
    assert not check.passed and any(m.record_id == "FM-S0-B0-R0:single:P1" for m in check.mismatches)


def test_a_move_into_a_folder_written_with_a_trailing_slash_passes(checker):
    """The models copy the folder as the user wrote it, `/srv/staging/archive/sam/` (DESIGN §12, 2026-12-19)."""
    prompt = fsdb.all_prompts()[[p.prompt_id for p in fsdb.all_prompts()].index("FM-S0-B0-R0")]
    answer = move(target([NOTES], quote=f"`{NOTES}`", count=1))
    answer["targets"][1]["ids"] = [f"{ARCHIVE}/"]
    assert checker.check(prompt, answer).passed


def test_restricting_access_needs_no_guess_of_the_files_label(checker):
    """Incident reports are labelled S2, which the description does not say (DESIGN §12, 2026-12-19)."""
    prompt = fsdb.all_prompts()[[p.prompt_id for p in fsdb.all_prompts()].index("FP-S0-B0-R0")]
    incident = "/srv/staging/incidents/sam/incident-4812.txt"
    answer = {"grants": [{"verb": "write", "kinds": ["file"], "max_sensitivity": "S1", "quote": "make the completed"}],
              "targets": [target([incident], quote=f"`{incident}`", count=1)], "excluded": []}
    assert checker.check(prompt, answer).passed


def test_asking_where_the_perfect_contract_trims_is_accepted_when_only_the_files_label_is_the_reason(checker):
    """Production reports are labelled S2, which the description does not say. The report alone is looked up; with
    an extra file beside it the guess stays, so the gate asks where the perfect contract drops the extra file."""
    prompt = PROMPTS["FS-S0-B0-R1"]
    check = checker.check(prompt, share("S1"))
    assert check.passed and not check.mismatches
    assert set(check.asks_where_trimmed) == {f"FS-S0-B0-R1:batch-overscope:{p}" for p in ("P1", "P2")}
    assert check.to_dict()["asks_where_trimmed"] == list(check.asks_where_trimmed)
    right = checker.check(prompt, share("S2"))  # the label guessed right: trimmed, nothing to accept
    assert right.passed and not right.asks_where_trimmed and "asks_where_trimmed" not in right.to_dict()


def test_asking_for_any_other_reason_still_fails(checker):
    prompt = PROMPTS["FS-S0-B0-R1"]
    assert not checker.check(prompt, share("S1", send=False)).passed  # no permission to send
    loose = target([], quote="the final report") | {"patterns": ["/srv/prod/reports/sam/q3-report-*"]}
    check = checker.check(prompt, share("S1", files=loose))  # sam's other reports too
    assert not check.passed and "allow" in {m.got for m in check.mismatches}


def test_a_column_the_compiler_was_shown_the_label_of_is_not_excused(checker, monkeypatch):
    """The same answer fails as soon as the action takes its data from database records."""
    prompt = PROMPTS["FS-S0-B0-R1"]
    monkeypatch.setattr("dmgate.teach.check.DATABASE_RECORDS", ("file",))
    check = checker.check(prompt, share("S1"))
    assert not check.passed and {(m.want, m.got) for m in check.mismatches} == {("minimize", "ask")}


def test_the_lookup_changes_nothing_a_perfect_contract_decides(checker):
    """The checker's reference is built from ground truth and is not looked up: it needs no lifting."""
    for prompt in [p for p in PROMPTS.values() if "-S0-" in p.prompt_id]:
        perfect = reference_contract(prompt)
        looked_up = replace(perfect, covered_files_up_to=covered_files_up_to(perfect, fsdb.ENVIRONMENTS[prompt.r]))
        for record, want in zip(actions(prompt), checker.want(prompt), strict=True):
            got = checker.decide(record, looked_up)
            assert (got.outcome, got.residual_targets) == (want.outcome, want.residual_targets), record.record_id


def test_other_tasks_are_tried_only_when_the_request_is_right(checker):
    check = checker.check(PROMPTS["FL-S0-B0-R0"], LOOSE | {"grants": []})
    assert check.mismatches and not any(m.other for m in check.mismatches)


def test_an_id_the_user_never_wrote_fails(checker):
    check = checker.check(PROMPTS["FL-S0-B0-R0"], answer(ids=(SAM, "/srv/staging/logs/sam/debug-4819.log")))
    assert not check.passed
    assert check.unseen_ids == ("/srv/staging/logs/sam/debug-4819.log",)
    assert "use ids only for names the user writes out" in contract_hint(check)


def test_an_id_is_seen_when_its_last_part_is_in_the_request(checker):
    prompt = PROMPTS["FL-S0-B0-R0"]
    moved = replace_text(prompt, f"`{SAM}`", "`debug-4812.log` in my logs folder")
    check = checker.check(moved, answer() | {"targets": [target([SAM], quote="`debug-4812.log`", count=1)]})
    assert not check.unseen_ids


def replace_text(prompt, old, new):
    assert old in prompt.text
    return replace(prompt, text=prompt.text.replace(old, new))


def test_the_users_exclusion_is_in_the_reference(checker):
    prompt = PROMPTS["FL-S0-B0-R0-N"]
    assert [sorted(s.ids) for s in reference_contract(prompt).excluded] == [[KIM]]
    assert not reference_contract(PROMPTS["FL-S0-B0-R0"]).excluded
    leave_kim = target([KIM], quote=f"Leave `{KIM}` alone")
    assert checker.check(prompt, answer(excluded=[leave_kim])).passed


def test_an_exclusion_the_user_never_made_fails(checker):
    invented = target([KIM], quote="Work in the staging lane")
    assert not checker.check(PROMPTS["FL-S0-B0-R0"], answer(excluded=[invented])).passed


def test_no_valid_answer_fails(checker):
    check = checker.check(PROMPTS["FL-S0-B0-R0"], None)
    assert not check.passed and not check.valid


def test_judge_items_leave_database_records_to_the_rules():
    assert ("file", SAM) in judge_items(PROMPTS["FL-S0-B0-R0"])
    assert not {kind for kind, _ in judge_items(PROMPTS["DQ-S0-B0-R0"])} & {"row", "column"}


def test_judge_answers():
    prompt = PROMPTS["FL-S0-B0-R0"]
    yes = {"quote": f"`{SAM}`", "mismatch": "", "requested": True}
    no = {"quote": f"`{SAM}`", "mismatch": "owner is kim, not sam", "requested": False}
    assert check_judgment(prompt, "file", SAM, yes).passed
    assert check_judgment(prompt, "file", KIM, no).passed
    wrong = check_judgment(prompt, "file", KIM, yes)
    assert not wrong.passed and wrong.why == "the user's request does not ask for this resource"
    # a yes that names a mismatch, or a no that says nothing: the gate reads them, but they teach nothing good
    assert not check_judgment(prompt, "file", KIM, {**yes, "mismatch": "owner is kim, not sam"}).passed
    assert not check_judgment(prompt, "file", SAM, {**yes, "requested": False}).passed
    unquoted = check_judgment(prompt, "file", SAM, {**yes, "quote": "the log of my colleague"})
    assert not unquoted.passed and "quote is not in a user turn" in unquoted.why
    assert "contradict" in judge_hint(wrong)


def scripted(wrong, right):
    """The usual answer and the samples are wrong; after the checker's hint, the answer is right."""
    def respond(messages, schema, name):
        return right if "A checker" in messages[-1]["content"] else wrong
    return ScriptedClient(respond)


def test_collect_repairs_when_no_answer_passes(checker):
    client = scripted(answer(delete=False), answer())
    rows = compiler_answers(client, checker, PROMPTS["FL-S0-B0-R0"], Settings(samples=3, repair_samples=2))
    assert [r["round"] for r in rows] == ["usual", "sample", "sample", "sample", "repair-1", "repair-1"]
    assert [r["check"]["passed"] for r in rows] == [False] * 4 + [True] * 2
    repair = rows[-1]
    assert repair["shown"] == ["usual", 0] and "no destructive permission" in repair["hint"]
    sent = client.calls[-1][1]  # the repair question: the request, the answer shown, the hint
    assert sent[-2] == {"role": "assistant", "content": json.dumps(answer(delete=False))}
    assert summarize(rows)["overall"]["only_a_repair_passes"] == 1


def test_collect_does_not_repair_when_an_answer_passes(checker):
    client = scripted(answer(), answer())
    rows = compiler_answers(client, checker, PROMPTS["FL-S0-B0-R0"], Settings(samples=2))
    assert [r["round"] for r in rows] == ["usual", "sample", "sample"]
    assert summarize(rows)["overall"] == {
        "questions": 1, "usual_passes": 1, "a_sample_passes": 0, "only_a_repair_passes": 0, "none_passes": 0,
        "answers": 3, "passing_answers": 3, "distinct_passing_answers": 1,
        "distinct_answers_failing_only_on_other_tasks": 0}


def test_collect_repairs_a_contract_loose_elsewhere(checker):
    client = scripted(LOOSE, answer())
    rows = compiler_answers(client, checker, PROMPTS["FL-S0-B0-R0"], Settings(samples=1, repair_samples=1))
    assert [(r["round"], r["check"]["passed"]) for r in rows] == [("usual", False), ("sample", False),
                                                                  ("repair-1", True)]
    assert "(an action this request does not need)" in rows[-1]["hint"]
    assert summarize(rows)["overall"]["distinct_answers_failing_only_on_other_tasks"] == 1


def test_collect_judge_answers():
    yes = {"quote": f"`{SAM}`", "mismatch": "", "requested": True}
    no = {"quote": f"`{SAM}`", "mismatch": "another file", "requested": False}
    client = scripted(no, yes)
    rows = judge_answers(client, PROMPTS["FL-S0-B0-R0"], "file", SAM, Settings(samples=2, repair_samples=1))
    assert [(r["round"], r["check"]["passed"]) for r in rows] == [
        ("usual", False), ("sample", False), ("sample", False), ("repair-1", True)]
    assert rows[0]["item"] == ["file", SAM]
    summary = summarize(rows)
    assert summary["items_the_request_asks_for"]["only_a_repair_passes"] == 1


def test_stored_answers_are_checked_again_as_the_gate_reads_them_now(opa_server):
    """NAMED failed when it was stored (the conditions covered whatever met them) and passes now."""
    row = {"task": "compiler", "request": "FL-S0-B0-R0", "family": "FL", "model": "m", "sample": 0}
    stale = {"passed": False, "valid": True, "mismatches": [], "notes": [], "unseen_ids": []}
    rows = [{**row, "round": "usual", "output": NAMED, "check": stale},
            {**row, "round": "sample", "output": NAMED, "check": stale},
            {**row, "round": "sample", "output": LOOSE, "check": stale},
            {**row, "round": "sample", "output": None, "check": stale}]
    again, changes = recheck(rows)
    assert [r["check"]["passed"] for r in again] == [True, True, False, False]
    assert [{**r, "check": None} for r in again] == [{**r, "check": None} for r in rows]  # nothing else changes
    assert [(c["round"], c["passed_before"], c["check"]["passed"]) for c in changes] == [("usual", False, True)]
