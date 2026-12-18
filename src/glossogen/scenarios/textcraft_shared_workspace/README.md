# TextCraft Shared Workspace

An independent GlossoGen scenario with **private targets and complete local recipes,
one finite shared depot, and optional public broadcast**. There is no public target
item, private inventory, shared recipe database, slot, or replenishing `get` action.
The public team objective is to satisfy everyone's private target simultaneously.

## What ships

Detailed design choices and the next experiment sequence are recorded in
[the design list](../../../../docs/textcraft_shared_workspace_design_choices.md).
Shipped presets now select `prompt_variant=resource_v2`; `inference_v2` adds
explicit reasoning about peers' possible needs and dependencies. `mechanics_v1`
retains the historical system prompt. Missing fields in old configs default to
`mechanics_v1`. Shipped presets use the reliable public-message protocol
`workspace_action_v2`; old configs that omit `interaction_protocol` retain
`workspace_action_v1` for replay. The prompt variants have not yet been compared
under this new transport with a model.

The first suite contains synthetic `chain` and `fork_join` tasks expressed in
TextCraft's `craft N item using N input, ...` syntax. It needs no Minecraft recipe
download. Opaque item names and role assignments change deterministically by seed.
These are controlled multiset-rewrite tasks, not a numerical reproduction of
Minecraft TextCraft benchmark scores.

The `random_dag` family adds connected, layered dependency DAGs with randomized
depth, joins, shared bottlenecks and intermediate-output overlap. Its full
generative semantics, controls and offline visualization workflow are documented
in [the random DAG design](../../../../docs/textcraft_shared_workspace_random_dag.md).
Legacy `mixed` continues alternating only chain and fork_join for reproducibility;
select `task_family=random_dag` explicitly for the new generator.

The `layered` family controls work and span directly, independent of team size.
`crafter_count` is the grid width W and `steps_per_agent` the span L. Each of the
W columns is a local chain of L recipes. `dag_cross_edge_density` adds inputs from
other columns of the previous layer, capped by `dag_max_fan_in`. Every path visits
one recipe per layer, so work is W·L, span is L and every layer is exactly W wide,
whatever the density. W=1 is a pure chain. Density 0 gives W independent chains.
Columns may feed each other at different layers, so card-level depth is reported
as `None`. `resource_slack_fraction` adds that fraction of each raw item's exact
need, rounded up, so the same redundancy compares across widths. The
`knobs_layered_pool` preset runs a 4×3 grid as a public pool of three agents,
with `actions_per_witness_step=2` so the team budget scales with work.

Each agent receives all stages of its **local** processing chain. Inputs supplied
by another chain are named in its recipes, but the other chain's recipes and target
assignment are private. A local chain is complete with respect to its imported
inputs; it is not a copy of the entire global recipe graph. Any agent can execute a
valid recipe learned from another agent. Recipes are not gated by ownership.

All chains draw from a finite common raw-material pool. The pool is exactly enough
for the witness at zero `resource_slack`; duplicate work can exhaust it. A target
needed as someone else's precursor has surplus recipe yield, leaving one target
unit after the downstream craft. Success tests the current depot, not historical
target production. No agent is automatically retired after meeting its own target.

`fork_join` has independent producer chains and a final consumer chain. It exposes
logical parallelism; runtime calls interleave asynchronously and each craft commits
atomically. There are no simultaneous snapshot-based commits, overwrite semantics,
or artificial action durations in this version.

## Observation and communication contract

| Preset | Current depot + ordered deltas | Public broadcast |
|---|---|---|
| `knobs_state_only` | yes | no |
| `knobs_broadcast_only` | no | yes |
| `knobs_neither` | no | no |
| `knobs_hybrid` / `knobs_default` | yes | yes |

All arms share the same task IDs, resources, recipes and executable backend.
Everyone receives the initial raw quantities. Visible-state action results contain
all current quantities (including zeros for depleted items) and each atomic delta
since that agent's last observation, without actor IDs or private recipes. Ordered
deltas retain changes that would cancel in a net diff. Observer cursors are private.
There is no unsolicited state notification; an agent observes when it calls `act`.
The state is persistent within a round, and clears at the next round.

Hidden-state arms return only own-action acknowledgements, remaining action and
speech budgets. `depot` cannot bypass hiding. Nevertheless, execution success or
failure can reveal input availability, and public initial quantities plus private
recipe structure convey prior information. `neither` is therefore an empirical
reference, not a mathematically guaranteed zero-success condition.

No direct messages or free debrief. Broadcast costs `len(text)` characters once
per send, regardless of audience size; state reads are not charged to that budget.
This is a language-budget intervention, not an equal-total-information-cost claim.
`-1` means unlimited. Exact-cap use is allowed; exceeding it fails and ends the
round, and the action tool refuses further execution. The crossing message is
already charged before closure, so reported usage may exceed the nominal cap.
Every `act` attempt, including invalid commands, polling, waiting and `think:`, uses
one action. Model tokens and wall time remain separate costs.

Under `workspace_action_v2`, each public send is stored once and marks it unread
for every other channel member. An agent receives unread message bodies, with sender
attribution, in its next `act` result. If its next useful step depends on a reply,
it can call `listen`: this consumes one action, waits for a new public message for
at most `listen_timeout_seconds`, and then returns both the permitted depot view and
all unread public bodies. Delivery advances a private cursor, so a message appears
once through this automatic path. `read_channel` remains available for deliberate
history review, while `read_notifications` carries round lifecycle events rather
than public-message pointers. The model still decides whether to send, what to say,
and whether a reply is worth waiting for.

Because a v2 listener has a bounded wait and all useful waits consume actions,
generic `all_agents_idle` no longer ends a v2 round. A round ends through collective
success, exhausted actions or broadcast budget, or the configured round timeout.
This prevents a temporary wait for a peer from being scored as abandonment. The
full contract and the v1 compatibility boundary are documented in
[the action-v2 protocol](../../../../docs/textcraft_shared_workspace_action_v2.md).

The 2026-09-24 v3 communication update adds addressed messages and reply IDs,
startup teammate rosters, message wake-ups enabled by default during resource
waits, `wait_for_message()` and explicit per-round `finish()`. Addressed messages
are hidden from nonrecipients, including in channel history. The budget rule is
unchanged. See the [v3 protocol](../../../../docs/textcraft_shared_workspace_action_v3.md)
for the updated contract; broadcast-only descriptions above refer to v1/v2.

`workspace_action_v3` (preset `knobs_hybrid_v3`) replaces `listen` and the
`depot`/`wait` pseudo commands with a free `observe()` and a free
`wait(until, deadline_s)`. `wait` suspends the agent without model requests until a
public message from someone else, a `depot_at_least` condition or a lifecycle event,
and resumes it with a wake package holding the current depot and every message that
arrived. `send(text)` replaces `send_message`: no conflict check, and the receipt
carries the current observation. A v3 round in which every agent is parked with no
deadline also ends at once, with trigger `all_agents_waiting`: no agent can act or
speak again, so this is the outcome the round timeout would have recorded. See
[the action-v3 protocol](../../../../docs/textcraft_shared_workspace_action_v3.md).

Agent prompts state all these mechanics but do not prescribe a division of labour
or reveal task family, global dependencies, other targets, or the oracle witness.
Ordinary conversation history can persist across rounds; no explicit memory store
is provided. State-only does not mean zero model-context retention.

## Card views and action budgets

`crafter_count` is the number of task cards the generator writes. The views below
change who sees what, never the task, so every view runs the same task IDs.

| Preset | Agents | Each briefing shows |
|---|---|---|
| `knobs_hybrid_v3` | one per card | its own card only |
| `knobs_public_pool` | `crafter_count` (any number via `pool_agent_count`) | every target and every recipe, identical for all agents |
| `knobs_single_agent` | 1 | the same pool briefing |

In a pool nothing is assigned. Targets are listed without owners and recipes are
sorted rather than grouped by card, so the listing does not suggest a division of
work: who crafts what, and who spends the finite raw material, is for the agents to
settle. The system prompt says so and gives the team size. The single-agent
baseline is a pool of one, so it differs from a pool only in the number of agents.
With `card_view=private`, prompts and briefings are byte-identical to earlier runs.

The budget is per card. A private agent gets its card's. A pool shares the team
total, per card times card count, as evenly as possible, earlier agents taking the
remainder, so changing `pool_agent_count` changes how the same total is split, and
a single agent gets all of it.

The default 40 attempts per card is several times the witness, so any agent could
make everything alone. `actions_per_witness_step` ties the budget to the task: at
1.0 the team has exactly the witness's attempts. Use a generous budget to measure
what the system can do, then lower the factor to make division of labour necessary.

`shared_action_pool=true` keeps the same team total as one pool: any agent's
attempt draws from it, and the round ends with `actions_exhausted` once it is
empty. Briefings then name the team total and observations report `Team actions
remaining`. `team_token_limit` sets a second team pool, of prompt plus completion
tokens over every model response in the round. Each response is charged as the
runner releases it, before its tool calls run, so a response that crosses the
limit ends the round with `team_tokens_exhausted` and its calls are refused.

`workspace_dependency_completion` names producer and consumer cards. Pool agents
are not cards, so a pool records no designated dependencies and the metric reports
no value for it; compare pools on success, actions, failed crafts and time.

## Reversible crafting

`uncraft_enabled=true` (preset `knobs_hybrid_v3_uncraft`, v3 only) lets `act`
take `uncraft <exact crafting command>`. It reverses the most recent unreversed
craft of that recipe, one step only: the full output quantity leaves the depot and
that recipe's direct inputs return in full. An input that was itself crafted comes
back as that intermediate; breaking it down further takes another uncraft. It costs one action, like any craft attempt. It fails, changing
nothing, unless the depot holds the full output quantity and that recipe has an
unreversed craft this round. Raw resources were never crafted, so they cannot be
uncrafted. Anyone may reverse anyone's craft.

With `resource_slack=0` a duplicated craft normally spends raw material another
chain needed. Uncrafting makes that mistake recoverable, which is the factor this
knob varies against `knobs_hybrid_v3`, on the same task IDs.

Dependencies are not reversed: a designated edge, once exercised, stays completed
after the craft that exercised it is undone. The returned input lots go back to
the producers they came from, at the front of each item's FIFO queue, so the next
consumer takes them first. The output units leave last in, first out. When nothing consumed them in between, they are exactly the
units the reversed craft added.

Uncrafts appear in `workspace_action_executed` with their `uncraft ...` command;
their `consumed_from` lists the output units removed. `failed_crafts` counts
crafts only.

## Simulated API latency

On a shared local inference server, a request's latency depends on how many
teammates are generating at the same time, so which agent acts first is decided
by GPU contention. `virtual_clock=true` (`workspace_action_v3` only) replaces
that with the latency a hosted API would charge. Each request costs

    virtual_base_latency_s
      + output_tokens / virtual_output_tokens_per_second
      + uncached_input_tokens / virtual_input_tokens_per_second   (when set)

computed from that request's own usage, thinking tokens included. A request
starts when the agent's previous step ran, or when a message, a workspace
change or a deadline woke it. The runner holds each response until no other
agent could still act at an earlier virtual instant, then runs its tool calls.
Craft effects, messages and wake-ups therefore happen in virtual order. The
clock lives in `glossogen.runtime.virtual_clock`, and any scenario can opt in
through `get_virtual_clock_config`.

While it runs, `wait(deadline_s=...)` and `wait_for_message(timeout_s=...)`
count virtual seconds. `virtual_round_seconds` caps a round's virtual duration
and ends it with trigger `virtual_round_timeout`. `max_round_duration_seconds`
stays a wall-clock safety net: a slow server stretches wall time but changes no
virtual timing, so set it generously. Prompts are unchanged; agents are not told
about the clock.

What gets recorded:

- `virtual_request_released`, one per model response: `started_at_s`,
  `completed_at_s` (virtual seconds since the run started) and the token counts
  behind them.
- `virtual_time_s` on each `workspace_action_executed`, relative to round start.
- `virtual_elapsed_seconds` on `workspace_round_resolved`: virtual seconds from
  round start to the terminal condition, the makespan on success.

A response still queued when the run ends is released at shutdown and its tool
calls are refused, the same as a request in flight at a wall-clock round end.
`--resume` starts a fresh clock at zero. The `knobs_layered_pool_api` preset is
`knobs_layered_pool` with the clock on at 1 s overhead and 50 output tokens/s.

## Frontier unlocking, depot waits and oracle communication

These knobs come from the GlossoGen-scale fork's team-size scaling batch. Each
defaults to off, and the shipped presets above render the same prompts and
schemas as before.

- `recipe_reveal=frontier` (v3 pool, visible state, no `recipe_holders`): a recipe
  is usable and announced once each of its inputs has been in the depot. The
  briefing lists the recipes the initial depot can feed; later ones appear, for
  everyone at once, in the next act, observe, send or wake result. A locked
  recipe is refused like an unknown command. An unlock is never withdrawn, not
  even when an uncraft takes its input back out.
- `depot_view=nonzero`: the snapshot leaves out items at zero.
- `depot_wait` (v3, visible state): `wait(until={"depot_items": [...]})` parks
  the agent until one of those items has gone up since its last depot
  observation, or a recipe unlocked since then. A wait that already holds
  resumes at once. It is a workspace predicate like `depot_at_least`, re-checked
  on every depot change including a timed craft landing, so on the virtual
  clock the woken agent's next request starts at the instant of that change.
  The wake names the item that increased. Keys in `until` are alternatives.
- `raw_ownership=private` (layered): each column has its own raw items.
- `team_feed` (v3, visible state): observations list which teammate started,
  finished, made or undid which craft, and who is making each in-progress one.
- `oracle_plan` (pool): each agent's briefing ends with its share of a
  highest-level-first list schedule of the witness (`oracle_plan.py`).

`knobs_original` and `knobs_adapted` are the two arms of that batch on a 12×6
grid at density 0.3, with one private raw item per column in the adapted arm,
ten actions per witness step, no broadcast cap and the virtual clock on.
`knobs_original` keeps shared raws, every recipe in the briefing, no uncraft and
instant crafts. `knobs_adapted` turns on private raws, frontier unlocking,
uncraft and 30 s crafts. Both offer depot waits and the nonzero view. Set the
team with `pool_agent_count` (1, 3 or 10 in the batch) and `comms_enabled`.

## Tasks and offline manifests

`tasks.py` generates and certifies tasks independently of the LLM. Each manifest
contains private cards, initial depot, designated dependency edges and a centralized
executable witness. It has a content hash for paired-condition comparisons.
`certify()` proves feasibility and retained final targets, **not** decentralized
solvability or successful intent inference. Ground truth is logged for evaluators;
only private card slices enter agent injections.

From the repository directory:

```bash
.venv/bin/python -m glossogen.scenarios.textcraft_shared_workspace.tasks --family fork_join --count 6
.venv/bin/python local/visualize_shared_workspace_tasks.py \
  --output runs/random_dag_gallery --count 12 --min-agents 2 --max-agents 5 \
  --steps-per-agent 3
.venv/bin/python -m glossogen validate textcraft_shared_workspace
.venv/bin/python -m glossogen run textcraft_shared_workspace \
  --model Qwen/Qwen3-8B --provider self-hosted \
  --config src/glossogen/scenarios/textcraft_shared_workspace/knobs_default.json
```

The task command prints a JSON array, which can be saved as a manifest. For
`random_dag`, omitting `--agents` samples 2–5 agents independently per seed. Set
`task_manifest` to its path in a config to replay it; at least `round_count` tasks
and the configured `crafter_1 ... crafter_N` seats are required. Because one
scenario process has fixed seats, the visualizer also writes one-task manifests
and a replay index for launching mixed-size banks as separate processes. Without a
manifest, tasks are generated before simulation using `seed + round_index` and the
configured fixed `crafter_count`.

| Knob | Default | Meaning |
|---|---|---|
| `task_family` | mixed | alternates legacy families, or selects chain/fork_join/random_dag |
| `crafter_count` | 3 | chain supports 2+, fork_join/mixed 3+, random_dag 2–5 |
| `steps_per_agent` | 2 | local recipe edges; total edges = count × steps |
| `quantity_scale` | 2 | raw inputs per chain are sampled from 1..scale |
| `resource_slack` | 0 | extra raw units beyond the feasible witness |
| `dag_depth` | null | random_dag agent layers; null samples a bounded depth |
| `dag_max_fan_in` | 3 | random_dag producer agents per consumer |
| `dag_branching_factor` | 3 | requested bottleneck consumers |
| `dag_cross_edge_density` | 0.25 | optional cross-agent edge probability |
| `dag_overlap_probability` | 0.5 | chance to share a producer intermediate |
| `dag_bottleneck_position` | random | early/middle/late/random layer and stage |
| `dag_raw_material_count` | null | samples 1–3 distinct finite raw materials in random_dag |
| `dag_max_raw_inputs` | 3 | maximum raw ingredients per first-stage recipe |
| `actions_per_agent` | 40 | attempts per card, includes polling/failures (see budgets below) |
| `actions_per_witness_step` | null | when set, replaces `actions_per_agent`: each card gets ceil(value × witness length ÷ card count) |
| `shared_action_pool` | false | one team pool of attempts instead of fixed per-agent shares |
| `team_token_limit` | null | prompt + completion tokens the team may spend per round; crossing it ends the round |
| `card_view` | private | `private`: each agent holds one card; `pool`: every agent gets all targets and recipes, assigned to nobody |
| `recipe_holders` | unset | `pool` only: deal each recipe to this many agents, hands as even as possible; every agent still sees every target and may run any recipe whose exact command it has. The deal is logged as `workspace_recipes_dealt` |
| `pool_agent_count` | null | agents in a pool; null means `crafter_count`, 1 is the single-agent baseline |
| `state_visible` | true | show full current depot and per-observer deltas |
| `comms_enabled` | true | admit public broadcast. Under `workspace_action_v3`, false also removes `send`, `wait_for_message` and the channel base tools from the tool list, and every mention of messages from prompts, tool descriptions and observations |
| `round_time_budget_seconds` | 800 | broadcast character cap; -1 unlimited |
| `seed` | 42 | names, local costs and role permutation |
| `task_manifest` | null | optional offline JSON task array |
| `prompt_variant` | mechanics_v1 (schema); resource_v2 (presets) | versioned mechanics, resource guidance, or resource + inference guidance |
| `interaction_protocol` | workspace_action_v1 (schema); workspace_action_v2 (presets) | replay-compatible v1, reliable public delivery (v2), or suspended waits (v3) |
| `listen_timeout_seconds` | 5 | maximum bounded wait for one v2 `listen` action |
| `wait_deadline_seconds` | null | v3 deadline applied when a `wait` names none; null waits for a condition or lifecycle event |
| `uncraft_enabled` | false | v3 only: `act` also takes `uncraft <exact crafting command>` to reverse a craft |
| `send_back_thinking` | true (schema); false (`knobs_hybrid_v3`) | include earlier reasoning in later self-hosted requests |

Increasing edges increases work, but depth and available parallelism also depend
on family. For random DAG experiments, report task IDs and realized structural
metrics rather than treating the requested knobs as observed topology.

## Evaluation and boundaries of the claim

`round_success` is deterministic. `workspace_dependency_completion` is the fraction
of designated producer-consumer edges completed, including zero-completion rounds.
The environment tracks quantity-conserving FIFO provenance and counts an edge only
when its designated consumer actually consumes an item produced by its designated
producer. An informed solo agent can solve a task while scoring zero on this metric.

`workspace_task_started`, `workspace_action_executed`, `workspace_round_resolved`
record manifests, true before/after information via deltas and depot snapshots,
consumption provenance, actual agent observation, used actions, failed crafts,
completed dependencies, target count and speech expenditure. This log contains
private information for evaluation and must not be fed back into agents.

Use the standard success/character/token metrics with the dependency metric. It is
a process measure and does not prove that an agent inferred a peer's hidden plan.
Controlled hidden-plan diagnostic tasks, overwrite cases, private-message routing,
Minecraft-subgraph import, and a model-capability/budget sweep are subsequent
experiments; no results for those claims are asserted by this implementation.

Files: `tasks.py` (offline manifests), `state.py` (atomic rewrites and provenance),
`world.py` (budgets), `scenario.py` (platform integration), `prompts/` (public mechanics
and private cards), `events.py` and `evaluation/` (auditable measurements).

## Tests

```bash
.venv/bin/python -m pytest tests/scenarios/textcraft_shared_workspace -q
.venv/bin/python -m pytest tests/engine/test_scenario_decisions_unchanged.py \
  tests/conformance/test_scenario_contract.py -k textcraft_shared_workspace -q
```

The scenario suite checks certified witnesses, finite resources, observation
privacy, paired task IDs, broadcast budgets, dependency provenance, concurrent
actions and the real two-round runtime with scripted model decisions. These are
implementation checks, not model-performance experiments.

For restricted environments that fail to wake asyncio after worker-thread I/O,
set `GLOSSOGEN_TEST_POLL_LOOP=1`. This opt-in test fixture polls the event loop with
a timer without replacing file I/O, MCP or logging. For tests outside the scenario
directory, also pass `-p tests.scenarios.textcraft_shared_workspace.conftest` to
load the fixture. Ordinary CI does not need this workaround.
