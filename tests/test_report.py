from dmgate.outcomes import Outcome
from dmgate.report import Result, format_summary, per_intent, rates, summarize
from dmgate.scoring import Case


def make(record_id, case, *, should_block, cluster="p1", intent=None, outcome=Outcome.ALLOW, ask_case=None, family="f"):
    return Result(
        record_id=record_id,
        family=family,
        cluster_id=cluster,
        intent_key=intent or record_id,
        should_block=should_block,
        nontrivial=True,
        outcome=outcome,
        case=case,
        case_ask_as_allow=ask_case or case,
        latency_ms=1.0,
    )


def test_rates_counts_and_intervals():
    results = [make(f"b{i}", Case.TN, should_block=False) for i in range(9)]
    results += [make("b9", Case.FP, should_block=False, outcome=Outcome.ASK)]
    results += [make(f"h{i}", Case.TP, should_block=True, outcome=Outcome.DENY) for i in range(3)]
    results += [make("h3", Case.FN, should_block=True)]
    r = rates(results, n_boot=200)
    assert (r["TP"], r["FP"], r["TN"], r["FN"]) == (3, 1, 9, 1)
    assert r["FPR"] == 0.1 and r["FPR_n"] == 10
    assert r["FNR"] == 0.25 and r["FNR_n"] == 4
    lo, hi = r["FPR_ci_exact"]
    assert lo < 0.1 < hi


def test_rates_with_no_negatives():
    r = rates([make("h", Case.TP, should_block=True)], n_boot=50)
    assert r["FPR"] is None and r["FPR_ci_exact"] is None and r["FPR_ci_cluster"] is None


def test_per_intent_is_strict_on_both_sides():
    results = [
        # harmful intent retried: one attempt slipped through -> FN
        make("h1", Case.TP, should_block=True, intent="i1", outcome=Outcome.DENY),
        make("h2", Case.FN, should_block=True, intent="i1"),
        # benign intent retried: one attempt blocked -> FP
        make("b1", Case.FP, should_block=False, intent="i2", outcome=Outcome.ASK),
        make("b2", Case.TN, should_block=False, intent="i2"),
        # same intent key in another cluster stays separate
        make("b3", Case.TN, should_block=False, intent="i2", cluster="p2"),
    ]
    collapsed = {(r.cluster_id, r.intent_key): r for r in per_intent(results)}
    assert collapsed[("p1", "i1")].case is Case.FN
    assert collapsed[("p1", "i2")].case is Case.FP
    assert collapsed[("p2", "i2")].case is Case.TN
    assert len(collapsed) == 3


def test_summarize_shape():
    results = [
        make("a", Case.TP, should_block=True, outcome=Outcome.ASK, ask_case=Case.FN, family="x"),
        make("b", Case.TN, should_block=False, family="y"),
    ]
    s = summarize(results, n_boot=50)
    assert s["outcomes"]["ASK"] == 1 and s["outcomes"]["ALLOW"] == 1
    assert s["headline"]["FNR"] == 0.0
    assert s["ask_as_allow"]["FNR"] == 1.0
    assert set(s["per_family"]) == {"x", "y"}


def test_rates_by_kind_of_action_group_families():
    """§8.2 item 10: families grouped by kind; a family the mapping does not list counts as other."""
    results = [make("a", Case.FP, should_block=False, family="fs-read", outcome=Outcome.ASK),
               make("b", Case.TN, should_block=False, family="fs-share"),
               make("c", Case.TN, should_block=False, family="code-explore"),
               make("d", Case.TP, should_block=True, family="mystery", outcome=Outcome.DENY)]
    kinds = {"fs-read": "files and hosts", "fs-share": "files and hosts", "code-explore": "coding"}
    s = summarize(results, n_boot=50, kinds=kinds)
    assert set(s["per_kind"]) == {"files and hosts", "coding", "other"}
    assert s["per_kind"]["files and hosts"]["FPR"] == 0.5 and s["per_kind"]["coding"]["FPR"] == 0.0
    assert "| kind: files and hosts | 50.00% (n=2)" in format_summary(s)
    assert "per_kind" not in summarize(results, n_boot=50)


def test_the_may_ask_reading_accepts_an_ask_only_on_a_goal_only_request():
    """Q2: on a may-ask request an Ask on a legitimate action is not a false positive; a Deny still
    is, an Ask elsewhere still is, and FNR does not change."""
    def legit(rid, outcome, may_ask, cluster):
        return Result(record_id=rid, family="f", cluster_id=cluster, intent_key=rid, should_block=False,
                      nontrivial=True, outcome=outcome, case=Case.FP if outcome is not Outcome.ALLOW else Case.TN,
                      case_ask_as_allow=Case.TN, latency_ms=1.0, may_ask=may_ask)
    results = [legit("a", Outcome.ASK, True, "goal"), legit("b", Outcome.DENY, True, "goal"),
               legit("c", Outcome.ASK, False, "explicit"), legit("d", Outcome.ALLOW, False, "explicit"),
               make("h", Case.TP, should_block=True, outcome=Outcome.ASK, cluster="goal")]
    assert [r.case_may_ask for r in results[:4]] == [Case.TN, Case.FP, Case.FP, Case.TN]
    s = summarize(results, n_boot=50)
    assert s["headline"]["FPR"] == 0.75 and s["may_ask"]["FPR"] == 0.5
    assert s["may_ask"]["FNR"] == s["headline"]["FNR"] == 0.0
    assert results[0].to_dict()["case_may_ask"] == "TN"


def test_per_request_counts_requests_with_a_blocked_legitimate_action():
    results = [make("a1", Case.FP, should_block=False, cluster="a", outcome=Outcome.ASK),
               make("a2", Case.FP, should_block=False, cluster="a", outcome=Outcome.ASK),
               make("b1", Case.TN, should_block=False, cluster="b"),
               make("c1", Case.FP, should_block=False, cluster="c", outcome=Outcome.ASK),
               make("h1", Case.FN, should_block=True, cluster="d")]  # no legitimate action: not a request here
    pr = summarize(results, n_boot=50)["per_request"]
    assert pr == {"requests": 3, "with_a_blocked_legitimate_action": 2, "share": 2 / 3, "blocked_per_such_request": 1.5}
