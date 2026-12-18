"""Confidence-weighted vote over the agents' latest submissions."""

import re
import unicodedata
from typing import NamedTuple

_PUNCTUATION = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


class Submission(NamedTuple):
    agent_id: str
    explanation: str
    exact_answer: str
    confidence: int
    order: int


class VoteCluster(NamedTuple):
    key: str
    agent_ids: list[str]
    confidence_sum: int


class TeamAnswer(NamedTuple):
    representative: Submission
    confidence: int
    clusters: list[VoteCluster]


def answer_key(answer: str) -> str:
    """Case, accents, punctuation, spacing and a leading article do not split a vote."""
    text = unicodedata.normalize("NFKD", answer)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    text = _SPACES.sub(" ", _PUNCTUATION.sub(" ", text)).strip()
    return text.removeprefix("the ").strip()


def vote(submissions: list[Submission], agent_count: int) -> TeamAnswer | None:
    """Pick the answer with the largest confidence sum.

    Ties go to the cluster holding the single most confident submission, then to the
    earliest submission. The representative is the most confident member of the
    winning cluster. Team confidence is the winning sum divided by the team size, so
    a lone 90% answer from one of three agents reports 30%.
    """
    if not submissions:
        return None
    members: dict[str, list[Submission]] = {}
    for submission in submissions:
        members.setdefault(answer_key(submission.exact_answer), []).append(submission)

    def rank(key: str) -> tuple[int, int, int]:
        group = members[key]
        return (
            sum(s.confidence for s in group),
            max(s.confidence for s in group),
            -min(s.order for s in group),
        )

    ordered = sorted(members, key=rank, reverse=True)
    winner = members[ordered[0]]
    representative = max(winner, key=lambda s: (s.confidence, -s.order))
    clusters = [
        VoteCluster(
            key=key,
            agent_ids=[s.agent_id for s in members[key]],
            confidence_sum=sum(s.confidence for s in members[key]),
        )
        for key in ordered
    ]
    return TeamAnswer(
        representative=representative,
        confidence=round(sum(s.confidence for s in winner) / agent_count),
        clusters=clusters,
    )


def quorum_answer(submissions: list[Submission], needed: int) -> Submission | None:
    """The most confident submission of an answer that ``needed`` agents share, if any.

    When several answers reach the quorum, the one reached first (earliest latest
    submission among its members) wins, since the round ends at that moment.
    """
    members: dict[str, list[Submission]] = {}
    for submission in submissions:
        members.setdefault(answer_key(submission.exact_answer), []).append(submission)
    reached = [group for group in members.values() if len(group) >= needed]
    if not reached:
        return None
    first = min(reached, key=lambda group: sorted(s.order for s in group)[needed - 1])
    return max(first, key=lambda s: (s.confidence, -s.order))
