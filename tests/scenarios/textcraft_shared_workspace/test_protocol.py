"""Versioned prompts, historical reconstruction, and hard stop on tool termination."""

from datetime import datetime, timedelta, timezone

import pytest
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    FunctionToolResultEvent,
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from glossogen.evaluation.log_reader import extract_agent_configs
from glossogen.message_history_builder import build_message_history
from glossogen.models.event import AgentRegistered, LLMResponseReceived, SimulationStarted
from glossogen.models.event_base import TokenUsage
from glossogen.runners.communication_protocol import (
    CONTINUE_PROMPT,
    INITIAL_PROMPT,
    build_full_system_prompt,
    interaction_prompts,
)
from glossogen.runners.pydantic_ai_runner import _run_agent_call, _RunCheckpoint, _StreamingState
from tests.scenarios.textcraft_shared_workspace.test_workspace import build


async def ungated(response: ModelResponse) -> None:
    """Run the response's tools at once, as a run without a virtual clock does."""
    _ = response


def registration(protocol="communication"):
    return AgentRegistered(
        agent_id="crafter_1",
        role_name="Crafter 1",
        system_prompt="base",
        channel_ids=["workspace"],
        tool_names=["act"],
        model="test",
        provider="self-hosted",
        max_tokens=100,
        round_number=0,
        interaction_protocol=protocol,
    )


def test_legacy_serialization_and_prompts_unchanged():
    event = registration()
    assert "interaction_protocol" not in event.model_dump(mode="json")
    old = AgentRegistered.model_validate_json(event.model_dump_json())
    assert old.interaction_protocol == "communication"
    assert interaction_prompts(old.interaction_protocol, old.tool_names) == (
        INITIAL_PROMPT,
        CONTINUE_PROMPT,
    )
    assert "Follow this exact protocol:" in build_full_system_prompt(
        base_prompt="base",
        role_name="Crafter 1",
        interaction_protocol="communication",
        tool_names=old.tool_names,
    )


@pytest.mark.parametrize(
    "visible,comms", [(False, False), (False, True), (True, False), (True, True)]
)
def test_workspace_opts_in_without_prescribing_a_strategy(visible, comms):
    scenario = build(
        state_visible=visible, comms_enabled=comms, round_time_budget_seconds=800 if comms else 0
    )
    agent = scenario.get_agents("test", "self-hosted")[0]
    assert agent.interaction_protocol == "workspace_action_v2"
    prompt = build_full_system_prompt(
        agent.system_prompt, agent.role_name, agent.interaction_protocol, agent.tool_names
    )
    assert "WORKSPACE INTERACTION PROTOCOL v2" in prompt
    assert "You decide whether, when, and what to broadcast" in prompt
    assert "there is no other way" not in prompt
    assert "NEVER stop or end your turn" not in prompt
    assert "initially visible only to you" in prompt
    if not comms:
        assert "Natural-language messaging is disabled" in prompt
    assert "infer" not in prompt.lower()


def test_workspace_v1_remains_replayable():
    scenario = build(interaction_protocol="workspace_action_v1")
    agent = scenario.get_agents("test", "self-hosted")[0]
    prompt = build_full_system_prompt(
        agent.system_prompt, agent.role_name, agent.interaction_protocol, agent.tool_names
    )
    assert agent.interaction_protocol == "workspace_action_v1"
    assert "WORKSPACE INTERACTION PROTOCOL v1" in prompt
    assert "listen" not in agent.tool_names


def test_workspace_v2_profile_round_trips_and_reconstructs_its_prompt():
    event = AgentRegistered.model_validate_json(
        registration("workspace_action_v2").model_dump_json()
    )
    configs = extract_agent_configs([event])
    initial, continuation = interaction_prompts(event.interaction_protocol, event.tool_names)
    assert configs[0].interaction_protocol == "workspace_action_v2"
    assert "Call read_notifications() once to receive your private task card" in initial
    assert "Continue the active task" in continuation
    assert "WORKSPACE INTERACTION PROTOCOL v2" in build_full_system_prompt(
        base_prompt="base",
        role_name="Crafter 1",
        interaction_protocol=event.interaction_protocol,
        tool_names=event.tool_names,
    )


def test_profile_round_trips_and_reconstructs_continuation():
    event = registration("workspace_action_v1")
    start = datetime(2026, 9, 8, tzinfo=timezone.utc)
    event.timestamp = start
    event = AgentRegistered.model_validate_json(event.model_dump_json())
    configs = extract_agent_configs([event])
    assert configs[0].interaction_protocol == "workspace_action_v1"
    responses = [
        LLMResponseReceived(
            agent_id="crafter_1",
            round_number=1,
            timestamp=start + timedelta(seconds=i),
            text="working",
            thinking=None,
            tool_calls=[],
            stop_reason="end_turn",
            usage=TokenUsage(
                input_tokens=0,
                output_tokens=0,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
        )
        for i in (1, 2)
    ]
    prompt = build_full_system_prompt(
        "base", "Crafter 1", event.interaction_protocol, event.tool_names
    )
    history = build_message_history(
        events=[
            SimulationStarted(
                run_id="textcraft_shared_workspace/test",
                scenario_name="textcraft_shared_workspace",
                scenario_description="test",
                channel_ids=["workspace"],
                provider="self-hosted",
                round_number=0,
                timestamp=start,
            ),
            event,
            *responses,
        ],
        agent_id="crafter_1",
        system_prompt=prompt,
        target_timestamp=start + timedelta(seconds=3),
        cutoff_round=None,
        tool_calls_only=False,
        channel_visibility={},
        filter_below_round=None,
        split_parallel_tool_calls=False,
    )
    rendered = ModelMessagesTypeAdapter.dump_json(history).decode()
    initial, continuation = interaction_prompts(event.interaction_protocol, event.tool_names)
    assert history[0].parts[1].content == initial
    assert "receive your private task card" in rendered
    assert "Continue the current task" in rendered
    assert CONTINUE_PROMPT not in rendered
    assert continuation != CONTINUE_PROMPT


@pytest.mark.parametrize("stop_on_done", [False, True])
@pytest.mark.parametrize("done", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
async def test_no_model_request_after_done_only_for_opted_in_profile(stop_on_done, done, streaming):
    requests = []

    def model(messages, info):
        _ = info
        requests.append(messages)
        if len(requests) == 1:
            return ModelResponse(parts=[ToolCallPart("read_notifications", {}, "call1")])
        return ModelResponse(parts=[TextPart("finished")])

    async def stream(messages, info):
        _ = info
        requests.append(messages)
        if len(requests) == 1:
            yield {
                0: DeltaToolCall(name="read_notifications", json_args="{}", tool_call_id="call1")
            }
        else:
            yield "finished"

    agent = Agent(FunctionModel(model, stream_function=stream), output_type=str)

    @agent.tool_plain
    def read_notifications():
        return {"type": "done" if done else "new_info"}

    state = _StreamingState()

    async def handle(ctx, events):
        _ = ctx
        async for event in events:
            if isinstance(event, FunctionToolResultEvent):
                state.got_done = event.part.content["type"] == "done"

    usage = []
    responses = []
    outcome = await _run_agent_call(
        agent=agent,
        checkpoint=_RunCheckpoint(messages=None, prompt="start"),
        event_stream_handler=handle,
        max_tokens=100,
        record_usage=usage.append,
        non_streaming_model_requests=not streaming,
        state=state,
        flush_inter_call_response=lambda: None,
        stop_on_done=stop_on_done,
        intercept_wait=False,
        on_model_response=responses.append,
        before_model_request=lambda: None,
        gate_model_response=ungated,
        report_stream_progress=lambda _output_tokens: None,
        compactor=None,
    )
    assert len(requests) == (1 if stop_on_done and done else 2)
    assert (outcome.kind == "done") == (stop_on_done and done)
    assert (outcome.result is None) == (stop_on_done and done)
    assert len(usage) == 1
    # One callback per model response, so per-request usage can be logged.
    assert len(responses) == len(requests)


@pytest.mark.parametrize("streaming", [False, True])
async def test_a_streamed_request_reports_its_output_so_far(streaming):
    def model(messages, info):
        _ = messages, info
        return ModelResponse(parts=[TextPart("one two three four five six")])

    async def stream(messages, info):
        _ = messages, info
        for word in ("one ", "two ", "three ", "four ", "five ", "six"):
            yield word

    agent = Agent(FunctionModel(model, stream_function=stream), output_type=str)

    async def handle(ctx, events):
        _ = ctx
        async for _event in events:
            pass

    progress = []
    responses = []
    await _run_agent_call(
        agent=agent,
        checkpoint=_RunCheckpoint(messages=None, prompt="start"),
        event_stream_handler=handle,
        max_tokens=100,
        record_usage=lambda _usage: None,
        non_streaming_model_requests=not streaming,
        state=_StreamingState(),
        flush_inter_call_response=lambda: None,
        stop_on_done=False,
        intercept_wait=False,
        on_model_response=responses.append,
        before_model_request=lambda: None,
        gate_model_response=ungated,
        report_stream_progress=progress.append,
        compactor=None,
    )
    if not streaming:
        assert progress == []
        return
    # Reported after every streamed event, never decreasing, ending at the request's own output.
    assert len(progress) > 1
    assert progress == sorted(progress)
    assert progress[-1] == responses[-1].usage.output_tokens


@pytest.mark.parametrize("streaming", [False, True])
async def test_retry_after_failed_request_resumes_with_the_card_and_prior_steps(streaming):
    """A model error mid-cycle must not replay the cycle from its first prompt.

    Before the checkpoint, tenacity re-ran the cycle from its input history, so
    an agent that had already consumed its one-shot task card came back with no
    card and no memory of the crafts it had made.
    """
    requests = []
    tool_runs = []
    failed = []

    def respond(messages):
        requests.append(messages)
        step = sum(isinstance(m, ModelResponse) for m in messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart("read_notifications", {}, "call1")])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart("act", {"command": "craft"}, "call2")])
        if not failed:
            failed.append(True)
            raise ModelHTTPError(status_code=503, model_name="test", body="overloaded")
        return ModelResponse(parts=[TextPart("finished")])

    def model(messages, info):
        _ = info
        return respond(messages)

    async def stream(messages, info):
        _ = info
        response = respond(messages)
        part = response.parts[0]
        if isinstance(part, ToolCallPart):
            yield {
                0: DeltaToolCall(
                    name=part.tool_name,
                    json_args=part.args_as_json_str(),
                    tool_call_id=part.tool_call_id,
                )
            }
        else:
            yield part.content

    agent = Agent(FunctionModel(model, stream_function=stream), output_type=str)

    @agent.tool_plain
    def read_notifications():
        tool_runs.append("read_notifications")
        return {"type": "new_info", "text": "YOUR PRIVATE TASK: r956917"}

    @agent.tool_plain
    def act(command: str):
        tool_runs.append(command)
        return "crafted"

    async def handle(ctx, events):
        _ = ctx
        async for _event in events:
            pass

    checkpoint = _RunCheckpoint(messages=None, prompt="start")
    outcome = await _run_agent_call(
        agent=agent,
        checkpoint=checkpoint,
        event_stream_handler=handle,
        max_tokens=100,
        record_usage=lambda _usage: None,
        non_streaming_model_requests=not streaming,
        state=_StreamingState(),
        flush_inter_call_response=lambda: None,
        stop_on_done=False,
        intercept_wait=False,
        on_model_response=lambda _response: None,
        before_model_request=lambda: None,
        gate_model_response=ungated,
        report_stream_progress=lambda _output_tokens: None,
        compactor=None,
    )
    result = outcome.result
    assert result is not None and result.output == "finished"
    assert tool_runs == ["read_notifications", "craft"]
    retried = ModelMessagesTypeAdapter.dump_json(requests[-1]).decode()
    assert "YOUR PRIVATE TASK: r956917" in retried
    assert "crafted" in retried
    assert retried.count('"start"') == 1


def test_workspace_v3_prompts_describe_the_four_operations_and_no_polling():
    scenario = build(interaction_protocol="workspace_action_v3")
    agent = scenario.get_agents("test", "self-hosted")[0]
    prompt = build_full_system_prompt(
        agent.system_prompt, agent.role_name, agent.interaction_protocol, agent.tool_names
    )
    assert agent.interaction_protocol == "workspace_action_v3"
    assert agent.tool_names == ["send", "act", "observe", "wait", "wait_for_message", "finish"]
    assert "WORKSPACE INTERACTION PROTOCOL v3" in prompt
    assert "wait must be the only tool call" in prompt
    assert (
        "This task needs teamwork. At the start, negotiate with your teammates who takes which targets and steps, and keep coordinating as the depot changes."
        in prompt
    )
    assert "there is no automatic broadcast of state changes" not in prompt
    assert "'depot'" not in prompt
    assert "get, deposit, withdraw, delete, transfer, trade" in prompt
    initial, continuation = interaction_prompts(agent.interaction_protocol, agent.tool_names)
    assert "read_notifications() once" in initial
    assert "suspend with wait" in continuation


@pytest.mark.parametrize("streaming", [False, True])
async def test_a_lone_wait_call_suspends_the_cycle_before_any_tool_runs(streaming):
    requests = []
    executed = []

    def respond(messages):
        requests.append(messages)
        return ModelResponse(
            parts=[ToolCallPart("wait", {"until": {"any_new_public_message": True}}, "w1")]
        )

    def model(messages, info):
        _ = info
        return respond(messages)

    async def stream(messages, info):
        _ = info
        part = respond(messages).parts[0]
        yield {
            0: DeltaToolCall(
                name=part.tool_name,
                json_args=part.args_as_json_str(),
                tool_call_id=part.tool_call_id,
            )
        }

    agent = Agent(FunctionModel(model, stream_function=stream), output_type=str)

    @agent.tool_plain
    def wait(until: dict, deadline_s: float | None = None):
        executed.append((until, deadline_s))
        return "never"

    async def handle(ctx, events):
        _ = ctx
        async for _event in events:
            pass

    outcome = await _run_agent_call(
        agent=agent,
        checkpoint=_RunCheckpoint(messages=None, prompt="start"),
        event_stream_handler=handle,
        max_tokens=100,
        record_usage=lambda _usage: None,
        non_streaming_model_requests=not streaming,
        state=_StreamingState(),
        flush_inter_call_response=lambda: None,
        stop_on_done=True,
        intercept_wait=True,
        on_model_response=lambda _response: None,
        before_model_request=lambda: None,
        gate_model_response=ungated,
        report_stream_progress=lambda _output_tokens: None,
        compactor=None,
    )
    assert outcome.kind == "suspended"
    assert executed == []
    assert len(requests) == 1
    assert [call.tool_call_id for call in outcome.tool_calls] == ["w1"]
    assert outcome.history is not None
    assert isinstance(outcome.history[-1], ModelResponse)
    assert outcome.history[-1].parts[0].tool_call_id == "w1"


@pytest.mark.parametrize("streaming", [False, True])
async def test_wait_beside_another_call_rejects_the_whole_response(streaming):
    executed = []

    def respond(messages):
        _ = messages
        return ModelResponse(
            parts=[
                ToolCallPart("act", {"command": "craft"}, "a1"),
                ToolCallPart("wait", {"until": {}}, "w1"),
            ]
        )

    def model(messages, info):
        _ = info
        return respond(messages)

    async def stream(messages, info):
        _ = info
        parts = respond(messages).parts
        yield {
            index: DeltaToolCall(
                name=part.tool_name,
                json_args=part.args_as_json_str(),
                tool_call_id=part.tool_call_id,
            )
            for index, part in enumerate(parts)
        }

    agent = Agent(FunctionModel(model, stream_function=stream), output_type=str)

    @agent.tool_plain
    def act(command: str):
        executed.append(command)
        return "crafted"

    @agent.tool_plain
    def wait(until: dict, deadline_s: float | None = None):
        executed.append(("wait", until, deadline_s))
        return "never"

    async def handle(ctx, events):
        _ = ctx
        async for _event in events:
            pass

    outcome = await _run_agent_call(
        agent=agent,
        checkpoint=_RunCheckpoint(messages=None, prompt="start"),
        event_stream_handler=handle,
        max_tokens=100,
        record_usage=lambda _usage: None,
        non_streaming_model_requests=not streaming,
        state=_StreamingState(),
        flush_inter_call_response=lambda: None,
        stop_on_done=True,
        intercept_wait=True,
        on_model_response=lambda _response: None,
        before_model_request=lambda: None,
        gate_model_response=ungated,
        report_stream_progress=lambda _output_tokens: None,
        compactor=None,
    )
    assert outcome.kind == "rejected"
    assert executed == []
    assert [call.tool_name for call in outcome.tool_calls] == ["act", "wait"]


async def test_without_interception_a_wait_tool_simply_runs():
    executed = []

    def model(messages, info):
        _ = info
        if sum(isinstance(m, ModelResponse) for m in messages) == 0:
            return ModelResponse(parts=[ToolCallPart("wait", {"until": {}}, "w1")])
        return ModelResponse(parts=[TextPart("finished")])

    agent = Agent(FunctionModel(model), output_type=str)

    @agent.tool_plain
    def wait(until: dict, deadline_s: float | None = None):
        executed.append((until, deadline_s))
        return "ran"

    async def handle(ctx, events):
        _ = ctx
        async for _event in events:
            pass

    outcome = await _run_agent_call(
        agent=agent,
        checkpoint=_RunCheckpoint(messages=None, prompt="start"),
        event_stream_handler=handle,
        max_tokens=100,
        record_usage=lambda _usage: None,
        non_streaming_model_requests=True,
        state=_StreamingState(),
        flush_inter_call_response=lambda: None,
        stop_on_done=True,
        intercept_wait=False,
        on_model_response=lambda _response: None,
        before_model_request=lambda: None,
        gate_model_response=ungated,
        report_stream_progress=lambda _output_tokens: None,
        compactor=None,
    )
    assert outcome.kind == "completed"
    assert executed == [({}, None)]
