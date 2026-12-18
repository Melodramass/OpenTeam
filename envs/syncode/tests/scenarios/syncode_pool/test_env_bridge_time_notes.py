"""Time notes of env_bridge: which TIME_LEFT_MARKS the time left has passed."""

from syncode_scenarios.env_bridge.scenario import TIME_LEFT_MARKS, time_marks_passed


def test_no_mark_is_passed_while_more_than_40_percent_is_left():
    assert time_marks_passed(left_s=4001.0, budget_s=10000.0) == 0


def test_the_40_percent_mark_comes_first():
    assert time_marks_passed(left_s=3999.0, budget_s=10000.0) == 1


def test_under_10_percent_left_passes_every_mark():
    assert time_marks_passed(left_s=999.0, budget_s=10000.0) == len(TIME_LEFT_MARKS)


def test_time_past_the_budget_passes_every_mark():
    assert time_marks_passed(left_s=-5.0, budget_s=10000.0) == len(TIME_LEFT_MARKS)
