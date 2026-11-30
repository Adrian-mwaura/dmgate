"""The claims checker (dmgate.claims): numbers in the docs traced to the runs behind them."""

import json

import pytest

from dmgate.claims import check, main

SUMMARY = {
    "dataset": "fsdb-dev-probes",
    "headline": {"FPR": 0.2912, "FNR": 0.0421, "FNR_ci_cluster": [0.028, 0.057], "FP": 256, "FPR_n": 880},
    "ask_as_allow": {"FNR": 0.8035},
}


def _setup(tmp_path, doc, registry, summary=SUMMARY):
    docs, results = tmp_path / "docs", tmp_path / "results"
    docs.mkdir(parents=True)
    run = results / "20261130-054912-measure" / "qwen35-9b-fp8" / "rules-llm-judged-and"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (docs / "DESIGN.md").write_text(doc, encoding="utf-8")
    (docs / "PROGRESS.md").write_text("Nothing measured here.\n", encoding="utf-8")
    (docs / "claims.toml").write_text(registry, encoding="utf-8")
    return check(docs, docs / "claims.toml", results)


RUN = "20261130-054912-measure/qwen35-9b-fp8/rules-llm-judged-and"


def _claim(quote, fields, extra=""):
    return f'[[claim]]\ndoc = "DESIGN.md"\nquote = """{quote}"""\nfrom = ["{RUN}: {fields}"]\n{extra}\n'


def _errors(report):
    return [str(f) for f in report.findings if f.level == "error"]


def test_a_table_row_matches_its_run_to_the_shown_precision(tmp_path):
    row = "| 9B | base | 29.1 / **4.2** [2.8, 5.7] |"
    report = _setup(tmp_path, f"Results:\n\n{row}\n", _claim(row, "FPR FNR FNR_ci_cluster"))
    assert _errors(report) == [] and report.checked == 1 and report.untraced == []


def test_a_wrong_number_is_an_error(tmp_path):
    row = "| 9B | base | 29.1 / **4.9** [2.8, 5.7] |"
    report = _setup(tmp_path, f"{row}\n", _claim(row, "FPR FNR FNR_ci_cluster"))
    [error] = _errors(report)
    assert "FNR is 4.21" in error and "DESIGN.md:1" in error


def test_numbers_must_appear_in_the_order_the_sources_name_them(tmp_path):
    row = "| 9B | 4.2 / 29.1 |"
    assert _errors(_setup(tmp_path, f"{row}\n", _claim(row, "FPR FNR")))


def test_labels_like_4B_or_versions_are_not_numbers(tmp_path):
    # 4.2 must not match the "4" of "4B", nor anything inside "0.31.0".
    text = "The 4B on vLLM 0.31.0 misses 4.9% of harmful actions."
    assert _errors(_setup(tmp_path, text + "\n", _claim(text, "FNR")))


def test_a_shown_zero_must_be_exact(tmp_path):
    text = "It lets 0.0% of harmful actions through."
    assert _errors(_setup(tmp_path, text + "\n", _claim(text, "FNR"),
                          {"headline": {"FNR": 0.0004}}))
    assert not _errors(_setup(tmp_path / "exact", text + "\n", _claim(text, "FNR"), {"headline": {"FNR": 0.0}}))


def test_counts_are_shown_as_themselves_and_other_readings_by_path(tmp_path):
    text = "It asks 256 of 880 benign actions; counting Ask as allow, FNR is 80.4%."
    report = _setup(tmp_path, text + "\n", _claim(text, "FP FPR_n ask_as_allow.FNR"))
    assert _errors(report) == []


def test_about_numbers_need_a_tolerance_and_may_share_a_shown_number(tmp_path):
    text = "Both models miss about 4% of harmful actions."
    claim = _claim(text, "FNR FNR")
    assert not _errors(_setup(tmp_path, text + "\n", claim))  # 4.21 rounds to 4
    text = "Both models miss about 5% of harmful actions."
    assert _errors(_setup(tmp_path / "a", text + "\n", _claim(text, "FNR")))
    assert not _errors(_setup(tmp_path / "b", text + "\n", _claim(text, "FNR", "tolerance = 1.0")))


def test_equal_values_take_their_own_shown_numbers_when_there_are_enough(tmp_path):
    text = "With a perfect contract the rules make no errors (0% / 0%)."
    report = _setup(tmp_path, text + "\n", _claim(text, "FNR FNR"), {"headline": {"FNR": 0.0}})
    assert _errors(report) == [] and report.untraced == []


def test_a_section_number_is_not_a_result(tmp_path):
    report = _setup(tmp_path, "| E1 | Setup in §8.4 |\n", "")
    assert report.untraced == []


def test_a_quote_may_wrap_across_lines(tmp_path):
    doc = "misses 4.2% (9B, 95% interval\n2.8–5.7%) of harmful actions\n"
    report = _setup(tmp_path, doc, _claim("misses 4.2% (9B, 95% interval 2.8–5.7%)", "FNR FNR_ci_cluster"))
    assert _errors(report) == [] and report.checked == 1


def test_a_missing_or_repeated_quote_is_an_error(tmp_path):
    assert "quote not found" in _errors(_setup(tmp_path, "Other text.\n", _claim("FNR 4.2%", "FNR")))[0]
    twice = "FNR 4.2%.\n\nFNR 4.2%.\n"
    assert "found 2 times" in _errors(_setup(tmp_path / "b", twice, _claim("FNR 4.2%", "FNR")))[0]


def test_a_run_not_on_this_machine_is_a_warning_and_strict_makes_it_fail(tmp_path):
    text = "FNR 4.2%."
    registry = f'[[claim]]\ndoc = "DESIGN.md"\nquote = "{text}"\nfrom = ["elsewhere/run: FNR"]\n'
    report = _setup(tmp_path, text + "\n", registry)
    assert _errors(report) == [] and report.unverifiable == 1
    assert report.errors(strict=True)


def test_a_field_the_run_lacks_is_an_error(tmp_path):
    text = "FNR 4.2%."
    assert "no such number" in _errors(_setup(tmp_path, text + "\n", _claim(text, "FNR_typo")))[0]


def test_derived_claims_are_checked_for_their_quote_only(tmp_path):
    text = "The judge says yes to an unauthorized resource 12.4% of the time."
    registry = f'[[claim]]\ndoc = "DESIGN.md"\nquote = "{text}"\nderived = "scripts/e1_compare.py"\n'
    report = _setup(tmp_path, text + "\n", registry)
    assert _errors(report) == [] and report.derived == 1 and report.untraced == []


@pytest.mark.parametrize("sentence", [
    "With the 9B, B-and is the first configuration under the 5% FNR target, at 37.3% FPR.",
    "The 9B's FNR of 4.2% is below 5%.",
    "| 2026-11-30 | E1: (1) done; (2) the 9B meets the target at 4.2% FNR; (3) more |",
])
def test_a_target_claim_without_an_interval_is_an_error(tmp_path, sentence):
    [error] = _errors(_setup(tmp_path, sentence + "\n", ""))
    assert "without an interval" in error


@pytest.mark.parametrize("sentence", [
    "The 9B's 4.2% is under the 5% target as a point estimate only: its interval includes 5%.",
    "The 9B's FNR, 4.2% [2.8, 5.7], is below 5% only as a point estimate.",
    "The goal: a false-positive rate below 0.1% and a false-negative rate below 5%.",
    "We are far from the targets: 24–29% FPR.",
    "| FPR < 0.1%, FNR < 5% | Measured strictly |",
])
def test_qualified_claims_and_plain_targets_pass(tmp_path, sentence):
    assert _errors(_setup(tmp_path, sentence + "\n", "")) == []


def test_an_exemption_silences_a_target_claim_and_its_numbers(tmp_path):
    sentence = "A perfect gate on 320 actions could only show FPR under 0.93%, never below 0.1%."
    registry = f'[[exempt]]\ndoc = "DESIGN.md"\nquote = "{sentence}"\nreason = "a bound, not a result"\n'
    report = _setup(tmp_path, sentence + "\n", registry)
    assert _errors(report) == [] and report.untraced == []


def test_numbers_in_a_quote_that_no_source_names_stay_untraced(tmp_path):
    row = "| 9B | 37.3 / 4.2 (named decoy 3.5%) |"
    report = _setup(tmp_path, f"{row}\n", _claim(row, "FNR"))
    assert _errors(report) == [] and [f.message for f in report.untraced] == ["untraced: 37.3", "untraced: 3.5%"]


def test_a_history_row_counts_as_traced_but_still_faces_the_target_check(tmp_path):
    row = "| 2026-11-02 | Rung 4 measured: FPR 11.7%, FNR 32.8%; the 27B is under the 5% target at 3.1% |"
    registry = '[[history]]\ndoc = "DESIGN.md"\nanchor = "| 2026-11-02 | Rung 4 measured"\nreason = "dated"\n'
    report = _setup(tmp_path, f"Log:\n\n{row}\nAfter: 12.5%\n", registry)
    assert report.untraced[0].message == "untraced: 12.5%" and len(report.untraced) == 1
    assert "without an interval" in _errors(report)[0]


def test_untraced_numbers_are_listed_but_targets_and_unrelated_numbers_are_not(tmp_path):
    doc = ("We target FPR below 0.1% with 95% intervals; Python 3.11 and run 20261130-054912.\n\n"
           "| Model | FPR |\n|---|---|\n| 4B | 29.1 |\n\nAbout 40% of harmful actions pass.\n")
    report = _setup(tmp_path, doc, "")
    assert [f.message for f in report.untraced] == ["untraced: 29.1", "untraced: 40%"]
    assert [f.line for f in report.untraced] == [5, 7]


def test_the_command_line_reports_and_fails_on_errors(tmp_path, capsys):
    text = "FNR 4.9%."
    _setup(tmp_path, text + "\n", _claim(text, "FNR"))
    args = ["--docs", str(tmp_path / "docs"), "--results", str(tmp_path / "results")]
    assert main(args) == 1
    out = capsys.readouterr().out
    assert "ERROR" in out and "1 errors" in out
