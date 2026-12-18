"""The browsecomp_plus team vote over agents' submissions."""

from browsecomp_plus.answer_vote import (
    Submission,
    answer_key,
    quorum_answer,
    vote,
)


def submission(agent_id: str, answer: str, confidence: int, order: int) -> Submission:
    return Submission(
        agent_id=agent_id,
        explanation=f"{agent_id} explanation",
        exact_answer=answer,
        confidence=confidence,
        order=order,
    )


def test_formatting_differences_are_one_answer() -> None:
    assert answer_key("The Café-Royal!") == answer_key("cafe royal")


def test_confidence_sum_beats_one_confident_outlier() -> None:
    team = vote(
        submissions=[
            submission(agent_id="agent_1", answer="Paris", confidence=95, order=1),
            submission(agent_id="agent_2", answer="Lyon", confidence=60, order=2),
            submission(agent_id="agent_3", answer="lyon", confidence=50, order=3),
        ],
        agent_count=3,
    )
    assert team is not None
    assert team.representative.agent_id == "agent_2"
    assert team.confidence == round(110 / 3)
    assert [c.key for c in team.clusters] == ["lyon", "paris"]


def test_tie_goes_to_the_most_confident_submission() -> None:
    team = vote(
        submissions=[
            submission(agent_id="agent_1", answer="A", confidence=40, order=1),
            submission(agent_id="agent_2", answer="A", confidence=40, order=2),
            submission(agent_id="agent_3", answer="B", confidence=80, order=3),
        ],
        agent_count=3,
    )
    assert team is not None
    assert team.representative.exact_answer == "B"


def test_no_submissions_is_no_answer() -> None:
    assert vote(submissions=[], agent_count=3) is None


def test_quorum_needs_enough_agents_on_one_answer() -> None:
    subs = [
        submission(agent_id="agent_1", answer="A", confidence=50, order=1),
        submission(agent_id="agent_2", answer="B", confidence=90, order=2),
    ]
    assert quorum_answer(submissions=subs, needed=2) is None
    subs.append(submission(agent_id="agent_3", answer="a", confidence=70, order=3))
    team = quorum_answer(submissions=subs, needed=2)
    assert team is not None
    assert team.agent_id == "agent_3"
