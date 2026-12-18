"""Trusted pipeline wiring. Do not edit."""

from pipeline.parse_events_1 import parse_events_1
from pipeline.parse_events_2 import parse_events_2
from pipeline.dedup_3 import dedup_3
from pipeline.window_4 import window_4
from pipeline.merge import merge
from pipeline.exclude_5 import exclude_5
from pipeline.aggregate import aggregate
from pipeline.format import format


def run(inputs: dict) -> list:
    v_parse_events_1 = parse_events_1(list(inputs['events_1']))
    v_parse_events_2 = parse_events_2(list(inputs['events_2']))
    v_dedup_3 = dedup_3(v_parse_events_2)
    v_window_4 = window_4(v_dedup_3)
    v_merge = merge(v_parse_events_1, v_window_4)
    v_exclude_5 = exclude_5(v_merge)
    v_aggregate = aggregate(v_exclude_5)
    v_format = format(v_aggregate)
    return v_format
