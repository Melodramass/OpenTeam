from typing import Literal

from pydantic import model_validator

from glossogen.team_workspace.harness_knobs import TeamHarnessKnobs
from glossogen.team_workspace.team_log import PushMode
from syncode_scenarios.syncode_pool.knobs import SYNCODE_ROOT, SyncodePoolKnobs


class EnvBridgeKnobs(SyncodePoolKnobs, TeamHarnessKnobs):
    instance_dir: str = f"{SYNCODE_ROOT}/banks/program_rebuild_pilot_v2/ledger_coupled_101"
    pool_agent_count: int = 2
    assignment_mode: Literal["none"] = "none"
    workspace_mode: Literal["shared"] = "shared"
    team_protocol: Literal["none", "chat", "shared_dir", "chat_and_dir"] = "chat"
    skill: Literal["none", "coordination", "investigation", "review", "all"] = "none"
    # None: no command limit (runs bounded by time); tool results then carry no actions_remaining.
    team_action_limit: int | None = 240
    team_token_limit: int | None = 6_000_000
    max_round_duration_seconds: float = 900
    output_limit: int = 12000
    serialize_commands: bool = True
    # Oracle communication: the environment does the sharing a perfect teammate would.
    probe_feed: bool = (
        False  # every teammate probe (request + full response) arrives in tool results
    )
    oracle_split: bool = False  # each agent is told which operations are its own
    # Simulated time (runtime virtual clock): a model reply costs base + output/throughput, a
    # command costs its run time plus probe_seconds per probe on the team's one probe channel.
    virtual_clock: bool = False
    virtual_base_latency_s: float = 1.0
    virtual_output_tokens_per_second: float = 50.0
    virtual_input_tokens_per_second: float | None = None
    virtual_round_seconds: float | None = (
        None  # simulated time limit; the wall limit stays a safety net
    )
    # Each agent keeps its own simulated time (runtime OwnClock): a reply or command is charged to its own
    # timeline and released at once, without waiting for teammates' simulated turns. Snapshots of main
    # are stamped with the team frontier, the latest time any agent has reached. False puts the team on one
    # clock (runtime VirtualClock) whose replies are released in simulated order. Only read with virtual_clock.
    virtual_time_per_agent: bool = True
    # With per-agent time: the k-th seat starts k times this many simulated seconds into the episode, once the
    # seats before it have got there, so later agents see the earlier agents' first claims (0 = all start at once).
    virtual_start_stagger_s: float = 0.0
    # Run each command outside the clock's one execution slot. Its agent bounds the clock at start + elapsed
    # run time, so teammates whose events come earlier act while it runs, instead of waiting for the command.
    concurrent_commands: bool = False
    # Team harness, teams only: bash takes a one-line intent (recorded for analysis); the environment
    # mirrors each clone, uncommitted edits included, to origin's wip/<agent>, which the file-overlap
    # notices and file groups read.
    peer_status: bool = True
    # The team digest shows a teammate's push only when it changed a file the agent pushed or has in
    # its wip.
    team_push: PushMode = "files"
    # How a team splits the work at the start. free: no protocol (board claims only). delm: DeLM's opening
    # (DeLM prompts/prompts_n4.py): the first agent adds the initial board items while implementing,
    # the others start in fixed directions, and the board holds one unfinished claim per agent.
    opening: Literal["free", "delm"] = "free"
    # Team harness: finish(note) gives the seat to a new agent, up to this many new agents per seat (0: finish()
    # always parks the seat). The new agent starts like everyone did at the start (empty history, the same
    # system prompt, first prompt and task card, a fresh clone of origin's main, an empty /tmp); the note is
    # recorded but not shown to it. Team records keep arriving only as news, as they did for the agent it
    # replaces. A team is told about new agents; a solo agent is
    # not, so its prompt is the one it would have without them.
    handoffs_per_seat: int = 0
    # With handoffs: the new agent keeps the seat's clone, /tmp and image changes as the old agent left them
    # (uncommitted and unpushed work included) and starts with an empty history only. Off: a fresh clone of
    # origin's main and an empty /tmp, as above.
    handoff_keeps_workspace: bool = False
    # Wall seconds each agent of a seat has, counted from when it takes the seat (the first agent: the episode's
    # start). seconds_remaining and the time-left notes count it down (never past the episode's own end), and
    # once it is used up commands are refused until the agent calls finish(). None: every agent shares the
    # episode's limit. Wall clock only.
    seat_seconds: float | None = None
    # While time is left, finish() (and a solo agent's text turn, which nothing could wake) is answered with the
    # time remaining and the agent continues with its history: every agent works until the time limit.
    keep_working: bool = False
    # Collaboration harness for the CLI-tool track: `board` and `ws` Bash commands plus their skills.
    team_tools: bool = False
    # Oracle harness of the board/ws track (team_tools): the environment posts a verified FACT the first
    # time any run distinguishes it, and (teams) an initial CLAIM split of the subcommands.
    oracle_harness: bool = False
    # Live tracking in Weights & Biases (off unless a project is named): model usage, a grade for each main
    # snapshot and the final result, all against simulated time. Nothing tracked reaches the agents.
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_group: str | None = None
    wandb_name: str | None = None
    wandb_grade_workers: int = (
        2  # snapshots graded at once; grades are still logged in snapshot order
    )
    # A main snapshot is graded live only when it comes at least this many simulated seconds (wall seconds
    # without a virtual clock) after the last graded one and at least wandb_grade_min_commits commits reached
    # main since then; the first snapshot always is. 0 = no such condition. Every snapshot is archived either way.
    wandb_grade_interval_s: float = 0.0
    wandb_grade_min_commits: int = 0
    # Grades run at once when the episode ends: each clone's, and the snapshot grades still queued for wandb.
    # Main's final grade runs beside them. ProgramBench's evaluator runs each grade's tests on 10 xdist
    # workers (its container --cpus 10), so 12 grades keep about 120 test processes on a 144-core node; more
    # would slow tests toward their 30 s timeout.
    final_grade_workers: int = 12
    # Wall seconds between checkpoints saved during the round, each under every agent's lock (no command is
    # halfway through) and marked by a SyncodeCheckpointSaved event, under syncode/checkpoints/<name>, with
    # syncode/checkpoint pointing at the latest. A run resumed from one has its log cut right after that event.
    # For crash recovery and for branching ablations. 0 = only the checkpoint saved when the round ends.
    checkpoint_interval_s: float = 0.0
    # A resumed segment that only grades: the round ends at once, with the trigger the end-of-round checkpoint
    # recorded, and no command runs. For an episode whose final grading was cut off.
    grade_only: bool = False
    # finish() gives the seat to a new agent only while at least this many seconds are left; with fewer the seat
    # parks, since a new agent would spend them reading the task and the repository. 0 = no such limit.
    handoff_min_seconds_left: float = 0.0
    # team_harness (TeamHarnessKnobs): tools are bash (+ send / wait_for_message when message is a channel);
    # each agent works in its own clone of a bare origin whose main is graded; board and knowledge are team
    # commands; finish() ends.

    @model_validator(mode="after")
    def validate_program(self):
        if self.comms_enabled != (self.team_protocol in ("chat", "chat_and_dir")):
            raise ValueError("comms_enabled must match whether team_protocol includes chat")
        if self.pool_agent_count == 1 and self.team_protocol != "none":
            raise ValueError("solo uses team_protocol=none")
        if self.check_cap:
            raise ValueError("no hidden-score feedback in the program reconstruction track")
        if self.oracle_harness and not self.team_tools:
            raise ValueError(
                "oracle_harness posts on the team_tools board; with team_harness use oracle"
            )
        if self.team_harness and (
            self.team_tools or self.team_protocol in ("shared_dir", "chat_and_dir")
        ):
            raise ValueError("team_harness replaces the team_tools board and the shared directory")
        if self.team_harness and self.serialize_commands:
            raise ValueError(
                "team_harness gives every agent its own clone; use serialize_commands=false"
            )
        if self.oracle != "off" and not self.team_harness:
            raise ValueError("oracle needs team_harness")
        if self.team_action_limit is None and not self.team_harness:
            raise ValueError("team_action_limit=None (no command limit) needs team_harness")
        errors = self.harness_errors(
            agent_count=self.pool_agent_count, comms_enabled=self.comms_enabled
        )
        if errors:
            raise ValueError("; ".join(errors))
        if self.opening == "delm" and not (
            self.team_harness and "board" in self.team_channels and self.pool_agent_count > 1
        ):
            raise ValueError("opening=delm needs a team harness team with the board channel")
        if self.handoffs_per_seat > 0 and not self.team_harness:
            raise ValueError("handoffs_per_seat needs the team harness")
        if self.keep_working and self.handoffs_per_seat > 0:
            raise ValueError(
                "keep_working never lets an agent finish, so it leaves handoffs_per_seat unused"
            )
        if self.team_records == "private" and (
            {"message", "board"} & set(self.team_channels)
            or self.peer_status
            or self.opening != "free"
        ):
            raise ValueError(
                "team_records=private is the setting without team coordination: it needs team_channels "
                "without message and board, peer_status off and opening free"
            )
        if self.final_grade_workers < 1:
            raise ValueError("final_grade_workers must be at least 1")
        if self.checkpoint_interval_s < 0:
            raise ValueError("checkpoint_interval_s must be nonnegative")
        if self.checkpoint_interval_s > 0 and not self.team_harness:
            raise ValueError(
                "checkpoint_interval_s needs the team harness (its clones are what is saved)"
            )
        if self.checkpoint_interval_s > 0 and self.virtual_clock:
            # A command waiting out simulated time holds its agent's lock while the clock waits on teammates.
            raise ValueError(
                "checkpoint_interval_s is for wall-clock episodes; it needs virtual_clock off"
            )
        if self.wandb_grade_min_commits < 0 or self.handoff_min_seconds_left < 0:
            raise ValueError(
                "wandb_grade_min_commits and handoff_min_seconds_left must be nonnegative"
            )
        if self.grade_only and not self.team_harness:
            raise ValueError("grade_only needs the team harness")
        if self.virtual_start_stagger_s < 0:
            raise ValueError("virtual_start_stagger_s must be nonnegative")
        if self.virtual_start_stagger_s > 0 and not (
            self.virtual_clock and self.virtual_time_per_agent
        ):
            raise ValueError(
                "virtual_start_stagger_s needs virtual_clock with virtual_time_per_agent"
            )
        if self.concurrent_commands and not self.virtual_clock:
            raise ValueError("concurrent_commands needs virtual_clock")
        if self.virtual_clock and self.serialize_commands:
            # A command waiting out its probes in simulated time must not hold the team lock.
            raise ValueError("virtual_clock needs serialize_commands=false")
        return self
