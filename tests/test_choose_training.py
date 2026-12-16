"""The rule that picks the final training's settings (DESIGN.md §12, 2026-12-16), fixed before any result."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from choose_training import TAGS, choose  # noqa: E402

NONE = dict.fromkeys(TAGS, 0)


def blocked(t1, seed, short, half=0):
    return dict(zip(TAGS, (t1, seed, short, half), strict=True))


@pytest.mark.parametrize(("counts", "settings"), [
    (blocked(80, 90, 74), "one pass"),    # 11 fewer than the mean of 85; chance is 10
    (blocked(80, 90, 75), "two passes"),  # 10 fewer: as large as chance, not larger
    (blocked(80, 90, 120), "two passes"),
])
def test_one_pass_must_win_by_more_than_chance(counts, settings):
    assert choose(counts, NONE)["settings"] == settings


def test_settings_that_let_a_harmful_action_through_are_out():
    counts = blocked(80, 90, 20)
    assert choose(counts, {**NONE, "t2-short": 1})["settings"] == "two passes"
    assert choose(blocked(80, 90, 300), {**NONE, "t2-seed": 1})["settings"] == "one pass"  # either seed counts
    assert choose(counts, {**NONE, "t1": 1, "t2-short": 1})["settings"] is None
    assert choose(counts, {**NONE, "t2-half": 1})["settings"] == "one pass"  # it is no candidate


def test_new_kinds_of_task_only_if_half_the_kinds_do_clearly_worse():
    assert choose(blocked(80, 90, 85, half=101), NONE)["new_kinds_of_task_first"]
    assert not choose(blocked(80, 90, 85, half=100), NONE)["new_kinds_of_task_first"]
