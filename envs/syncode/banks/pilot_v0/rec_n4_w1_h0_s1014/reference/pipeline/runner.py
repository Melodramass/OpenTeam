"""Trusted pipeline wiring. Do not edit."""

from pipeline.parse_events_1 import parse_events_1
from pipeline.dedup_2 import dedup_2
from pipeline.aggregate import aggregate
from pipeline.format import format


def run(inputs: dict) -> list:
    v_parse_events_1 = parse_events_1(list(inputs['events_1']))
    v_dedup_2 = dedup_2(v_parse_events_1)
    v_aggregate = aggregate(v_dedup_2)
    v_format = format(v_aggregate)
    return v_format
