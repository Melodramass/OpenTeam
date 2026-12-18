"""Offline, content-addressed synthetic crafting tasks with executable witnesses.

Recipes use TextCraft's craft syntax, but are deliberately synthetic: no Minecraft
data or memorized recipe knowledge is needed. Each card contains its entire local
chain, including imported input requirements, not the recipes producing imports.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Family = Literal["chain", "fork_join", "random_dag", "layered"]
BottleneckPosition = Literal["random", "early", "middle", "late"]
RawOwnership = Literal["shared", "private"]


def sample_random_dag_agent_count(seed: int, min_agents: int = 2, max_agents: int = 5) -> int:
    """Choose a reproducible team size for an independently launched task."""
    if not 2 <= min_agents <= max_agents <= 5:
        raise ValueError("random_dag agent range must lie within 2..5")
    return random.Random(seed ^ 0xDA6).randint(min_agents, max_agents)


class Recipe(BaseModel):
    """An atomic, positive integer multiset rewrite."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    output: str
    count: int = Field(ge=1)
    inputs: dict[str, int]

    @model_validator(mode="after")
    def validate_inputs(self) -> "Recipe":
        """Reject invalid quantities and names before running an experiment."""
        if not self.inputs or any(n < 1 for n in self.inputs.values()):
            raise ValueError("recipe inputs must be positive and nonempty")
        if any(not name.isidentifier() for name in [self.output, *self.inputs]):
            raise ValueError("item names must be identifiers")
        return self

    @property
    def command(self) -> str:
        """Canonical TextCraft command; input order is fixed in manifests."""
        inputs = ", ".join(f"{n} {item}" for item, n in sorted(self.inputs.items()))
        return f"craft {self.count} {self.output} using {inputs}"


class TaskCard(BaseModel):
    """Only this agent receives its target and local recipes."""

    target: str
    recipes: list[Recipe]


class WorkspaceTask(BaseModel):
    """Evaluator-only ground truth; never render the whole manifest to agents."""

    schema_version: int = 1
    family: Family
    seed: int
    initial_depot: dict[str, int]
    cards: dict[str, TaskCard]
    witness: list[tuple[str, str]]
    dependencies: list[tuple[str, str, str]]

    @property
    def task_id(self) -> str:
        """A portable identifier independent of execution order or condition."""
        payload = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:20]

    def certify(self) -> None:
        """Replay the witness to prove resource feasibility and retained targets.

        This is a centralized feasibility certificate, NOT proof that a particular
        decentralized policy or observation condition will solve the instance.
        """
        # A one-column layered grid is a pure chain for a pool; every other
        # family needs at least two cards.
        min_cards = 2
        if self.family == "layered":
            min_cards = 1
        if self.schema_version != 1 or len(self.cards) < min_cards:
            raise ValueError("unsupported manifest schema or team size")
        targets = [card.target for card in self.cards.values()]
        if len(set(targets)) != len(targets):
            raise ValueError("each private target must be distinct")
        outputs = [r.output for card in self.cards.values() for r in card.recipes]
        if len(set(outputs)) != len(outputs):
            raise ValueError("v1 manifests require one producing recipe per item")
        if set(outputs) & set(self.initial_depot):
            raise ValueError("initial resources must be raw, not crafted outputs")
        if any(card.target not in {r.output for r in card.recipes} for card in self.cards.values()):
            raise ValueError("each card must include the recipe for its own target")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("duplicate dependencies")
        for producer, consumer, item in self.dependencies:
            if producer == consumer or producer not in self.cards or consumer not in self.cards:
                raise ValueError("dependencies must connect distinct existing agents")
            if item not in {r.output for r in self.cards[producer].recipes} or not any(
                item in r.inputs for r in self.cards[consumer].recipes
            ):
                raise ValueError("dependency must connect an output to an actual input")
        depot = Counter(self.initial_depot)
        if any(n < 0 for n in depot.values()):
            raise ValueError("negative initial resources")
        for agent, command in self.witness:
            recipe = next((r for r in self.cards[agent].recipes if r.command == command), None)
            if recipe is None or any(depot[i] < n for i, n in recipe.inputs.items()):
                raise ValueError("infeasible witness")
            depot.subtract(recipe.inputs)
            depot[recipe.output] += recipe.count
        required = Counter(card.target for card in self.cards.values())
        if any(depot[item] < count for item, count in required.items()):
            raise ValueError("witness does not retain every private target")


def generate_task(
    seed: int,
    family: Family = "chain",
    crafter_count: int = 3,
    steps_per_agent: int = 2,
    resource_slack: int = 0,
    quantity_scale: int = 2,
    resource_slack_fraction: float = 0.0,
    dag_depth: int | None = None,
    dag_max_fan_in: int = 3,
    dag_branching_factor: int = 3,
    dag_cross_edge_density: float = 0.25,
    dag_overlap_probability: float = 0.5,
    dag_bottleneck_position: BottleneckPosition = "random",
    dag_raw_material_count: int | None = None,
    dag_max_raw_inputs: int = 3,
    raw_ownership: RawOwnership = "shared",
) -> WorkspaceTask:
    """Generate a chain or parallel producers followed by a join, without slots.

    Targets consumed downstream have surplus yield, so all terminal predicates
    remain satisfiable simultaneously. Roles and opaque item names are permuted.
    ``layered`` reads ``crafter_count`` as the grid width and ``steps_per_agent``
    as its span; ``resource_slack_fraction`` and ``raw_ownership`` apply only to it.
    """
    min_cards = 2
    if family == "layered":
        min_cards = 1
    if crafter_count < min_cards or steps_per_agent < 1 or resource_slack < 0 or quantity_scale < 1:
        raise ValueError("invalid task dimensions")
    if not 0 <= resource_slack_fraction <= 1:
        raise ValueError("resource_slack_fraction must lie in [0, 1]")
    if family != "layered" and resource_slack_fraction:
        raise ValueError("resource_slack_fraction is written for the layered family")
    if family != "layered" and raw_ownership != "shared":
        raise ValueError("raw_ownership is written for the layered family")
    if family == "layered":
        return _generate_layered_task(
            seed=seed,
            width=crafter_count,
            span=steps_per_agent,
            resource_slack=resource_slack,
            resource_slack_fraction=resource_slack_fraction,
            quantity_scale=quantity_scale,
            dag_max_fan_in=dag_max_fan_in,
            dag_cross_edge_density=dag_cross_edge_density,
            dag_raw_material_count=dag_raw_material_count,
            dag_max_raw_inputs=dag_max_raw_inputs,
            raw_ownership=raw_ownership,
        )
    if family == "random_dag":
        return _generate_random_dag_task(
            seed=seed,
            crafter_count=crafter_count,
            steps_per_agent=steps_per_agent,
            resource_slack=resource_slack,
            quantity_scale=quantity_scale,
            dag_depth=dag_depth,
            dag_max_fan_in=dag_max_fan_in,
            dag_branching_factor=dag_branching_factor,
            dag_cross_edge_density=dag_cross_edge_density,
            dag_overlap_probability=dag_overlap_probability,
            dag_bottleneck_position=dag_bottleneck_position,
            dag_raw_material_count=dag_raw_material_count,
            dag_max_raw_inputs=dag_max_raw_inputs,
        )
    if family not in ("chain", "fork_join") or (family == "fork_join" and crafter_count < 3):
        raise ValueError("fork_join requires at least three crafters")
    rng = random.Random(seed)
    agents = [f"crafter_{i + 1}" for i in range(crafter_count)]
    rng.shuffle(agents)
    symbols = [
        f"r{x:06d}" for x in rng.sample(range(1_000_000), 1 + crafter_count * steps_per_agent)
    ]
    raw = symbols.pop()
    outputs = [[symbols.pop() for _ in range(steps_per_agent)] for _ in agents]
    parents: list[list[int]] = [([] if i == 0 else [i - 1]) for i in range(crafter_count)]
    if family == "fork_join":
        parents = [[] for _ in agents]
        parents[-1] = list(range(crafter_count - 1))
    children = Counter(p for group in parents for p in group)
    cards: dict[str, TaskCard] = {}
    witness: list[tuple[str, str]] = []
    dependencies: list[tuple[str, str, str]] = []
    total_raw = resource_slack
    for index, agent in enumerate(agents):
        need = rng.randint(1, quantity_scale)
        total_raw += need
        recipes: list[Recipe] = []
        for stage, output in enumerate(outputs[index]):
            inputs = {raw: need} if stage == 0 else {outputs[index][stage - 1]: 1}
            if stage == 0:
                for parent in parents[index]:
                    imported = outputs[parent][-1]
                    inputs[imported] = 1
                    dependencies.append((agents[parent], agent, imported))
            recipe = Recipe(
                output=output,
                count=1 + children[index] if stage == steps_per_agent - 1 else 1,
                inputs=inputs,
            )
            recipes.append(recipe)
            witness.append((agent, recipe.command))
        cards[agent] = TaskCard(target=outputs[index][-1], recipes=recipes)
    task = WorkspaceTask(
        family=family,
        seed=seed,
        initial_depot={raw: total_raw},
        cards=cards,
        witness=witness,
        dependencies=dependencies,
    )
    task.certify()
    return task


def _generate_random_dag_task(
    *,
    seed: int,
    crafter_count: int,
    steps_per_agent: int,
    resource_slack: int,
    quantity_scale: int,
    dag_depth: int | None,
    dag_max_fan_in: int,
    dag_branching_factor: int,
    dag_cross_edge_density: float,
    dag_overlap_probability: float,
    dag_bottleneck_position: BottleneckPosition,
    dag_raw_material_count: int | None,
    dag_max_raw_inputs: int,
) -> WorkspaceTask:
    """Generate a layered dependency DAG with shared intermediate subgraphs.

    Local recipe chains are mandatory edges. Cross-agent edges always point from
    an earlier agent layer to a later one, so arbitrary intermediate-stage taps
    cannot introduce cycles. A producer output may feed its own next stage and
    several peers; exact witness demand determines its output quantity.
    """
    if not 2 <= crafter_count <= 5:
        raise ValueError("random_dag requires between two and five crafters")
    if steps_per_agent < 1 or resource_slack < 0 or quantity_scale < 1:
        raise ValueError("invalid task dimensions")
    if dag_max_fan_in < 1 or dag_branching_factor < 1:
        raise ValueError("DAG fan-in and branching factor must be positive")
    if not 0 <= dag_cross_edge_density <= 1 or not 0 <= dag_overlap_probability <= 1:
        raise ValueError("DAG density and overlap probability must lie in [0, 1]")
    if dag_bottleneck_position not in ("random", "early", "middle", "late"):
        raise ValueError("unknown DAG bottleneck position")

    rng = random.Random(seed)
    raw_material_count = (
        dag_raw_material_count if dag_raw_material_count is not None else rng.randint(1, 3)
    )
    if not 1 <= raw_material_count <= 3:
        raise ValueError("DAG raw material count must be between one and three")
    if dag_max_raw_inputs < 1:
        raise ValueError("DAG max raw inputs must be positive")
    depth = dag_depth if dag_depth is not None else rng.randint(2, min(5, crafter_count))
    if not 2 <= depth <= crafter_count:
        raise ValueError("DAG depth must be between 2 and crafter_count")

    agents = [f"crafter_{i + 1}" for i in range(crafter_count)]
    rng.shuffle(agents)
    # Keep one dependency root so every agent belongs to one weakly connected
    # cooperative graph; randomly partition the remaining agents across layers.
    cuts = sorted(rng.sample(range(2, crafter_count), depth - 2))
    bounds = [0, 1, *cuts, crafter_count]
    layers = [agents[bounds[i] : bounds[i + 1]] for i in range(depth)]

    if dag_bottleneck_position == "random":
        bottleneck_layer = rng.randrange(depth - 1)
    elif dag_bottleneck_position == "early":
        bottleneck_layer = 0
    elif dag_bottleneck_position == "middle":
        bottleneck_layer = (depth - 2) // 2
    else:
        bottleneck_layer = depth - 2
    bottleneck_agent = rng.choice(layers[bottleneck_layer])

    parents: dict[str, set[str]] = {agent: set() for agent in agents}
    # Install the shared bottleneck first. With fan-in one, only the immediately
    # following layer is eligible because every node must preserve a depth edge.
    later = [
        agent
        for layer in range(bottleneck_layer + 1, depth)
        for agent in layers[layer]
        if dag_max_fan_in > 1 or layer == bottleneck_layer + 1
    ]
    rng.shuffle(later)
    for consumer in later[:dag_branching_factor]:
        parents[consumer].add(bottleneck_agent)

    for layer in range(1, depth):
        earlier = [agent for prior in layers[:layer] for agent in prior]
        for consumer in layers[layer]:
            # At least one edge from the immediately preceding layer makes the
            # requested agent-layer depth observable in every generated graph.
            if not (parents[consumer] & set(layers[layer - 1])):
                parents[consumer].add(rng.choice(layers[layer - 1]))
            capacity = min(dag_max_fan_in, len(earlier))
            desired = rng.randint(1, capacity)
            candidates = [agent for agent in earlier if agent not in parents[consumer]]
            rng.shuffle(candidates)
            needed = max(0, desired - len(parents[consumer]))
            parents[consumer].update(candidates[:needed])
            for producer in candidates[needed:]:
                if len(parents[consumer]) >= capacity:
                    break
                if rng.random() < dag_cross_edge_density:
                    parents[consumer].add(producer)

    symbols = [
        f"r{x:06d}"
        for x in rng.sample(range(1_000_000), raw_material_count + crafter_count * steps_per_agent)
    ]
    raw_items = [symbols.pop() for _ in range(raw_material_count)]
    outputs = {agent: [symbols.pop() for _ in range(steps_per_agent)] for agent in agents}
    if dag_bottleneck_position == "random":
        bottleneck_stage = rng.randrange(steps_per_agent)
    elif dag_bottleneck_position == "early":
        bottleneck_stage = 0
    elif dag_bottleneck_position == "middle":
        bottleneck_stage = (steps_per_agent - 1) // 2
    else:
        bottleneck_stage = steps_per_agent - 1

    imports: dict[tuple[str, int], list[tuple[str, int]]] = {}
    dependencies: list[tuple[str, str, str]] = []
    for consumer in agents:
        for producer in sorted(parents[consumer]):
            if producer == bottleneck_agent:
                producer_stage = bottleneck_stage
            elif steps_per_agent > 1 and rng.random() < dag_overlap_probability:
                producer_stage = rng.randrange(steps_per_agent - 1)
            else:
                producer_stage = steps_per_agent - 1
            consumer_stage = rng.randrange(steps_per_agent)
            imports.setdefault((consumer, consumer_stage), []).append((producer, producer_stage))
            dependencies.append((producer, consumer, outputs[producer][producer_stage]))

    demand: Counter[str] = Counter()
    for agent in agents:
        for stage in range(1, steps_per_agent):
            demand[outputs[agent][stage - 1]] += 1
        demand[outputs[agent][-1]] += 1  # retain every private target
    for sources in imports.values():
        for producer, stage in sources:
            demand[outputs[producer][stage]] += 1

    raw_needs: dict[str, dict[str, int]] = {agent: {} for agent in agents}
    # Every raw material participates. Each agent then receives a randomized
    # one-to-K ingredient set for its first local stage.
    for index, item in enumerate(raw_items):
        raw_needs[agents[index % crafter_count]][item] = rng.randint(1, quantity_scale)
    for agent in agents:
        desired = rng.randint(1, min(dag_max_raw_inputs, raw_material_count))
        candidates = [item for item in raw_items if item not in raw_needs[agent]]
        rng.shuffle(candidates)
        for item in candidates[: max(0, desired - len(raw_needs[agent]))]:
            raw_needs[agent][item] = rng.randint(1, quantity_scale)
    initial_depot: Counter[str] = Counter()
    for needs in raw_needs.values():
        initial_depot.update(needs)
    for _ in range(resource_slack):
        initial_depot[rng.choice(raw_items)] += 1
    cards: dict[str, TaskCard] = {}
    witness: list[tuple[str, str]] = []
    for members in layers:
        for agent in members:
            recipes: list[Recipe] = []
            for stage, output in enumerate(outputs[agent]):
                inputs = dict(raw_needs[agent]) if stage == 0 else {outputs[agent][stage - 1]: 1}
                for producer, producer_stage in imports.get((agent, stage), []):
                    item = outputs[producer][producer_stage]
                    inputs[item] = inputs.get(item, 0) + 1
                recipe = Recipe(output=output, count=demand[output], inputs=inputs)
                recipes.append(recipe)
                witness.append((agent, recipe.command))
            cards[agent] = TaskCard(target=outputs[agent][-1], recipes=recipes)

    task = WorkspaceTask(
        family="random_dag",
        seed=seed,
        initial_depot=dict(initial_depot),
        cards=cards,
        witness=witness,
        dependencies=dependencies,
    )
    task.certify()
    return task


def _generate_layered_task(
    *,
    seed: int,
    width: int,
    span: int,
    resource_slack: int,
    resource_slack_fraction: float,
    quantity_scale: int,
    dag_max_fan_in: int,
    dag_cross_edge_density: float,
    dag_raw_material_count: int | None,
    dag_max_raw_inputs: int,
    raw_ownership: RawOwnership,
) -> WorkspaceTask:
    """Generate a ``width`` x ``span`` recipe grid with exact work and span.

    Card ``c`` holds column ``c``: one recipe per layer, each consuming the same
    column's previous output. Cross edges only join adjacent layers, so every
    path visits one recipe per layer. Work is ``width * span``, span is ``span``
    and every layer is exactly ``width`` recipes wide, whatever the density.
    Density zero gives ``width`` independent chains. The team size is not an
    input; a pool of any size can claim the columns.

    ``raw_ownership="shared"`` draws one set of ``dag_raw_material_count`` raw
    items that every column's first recipe draws from. ``"private"`` gives each
    column its own ``dag_raw_material_count`` raw items, used by no other
    column, so with density zero the columns share nothing at all.
    """
    if dag_max_fan_in < 1 or not 0 <= dag_cross_edge_density <= 1:
        raise ValueError("DAG fan-in must be positive and density must lie in [0, 1]")
    if dag_max_raw_inputs < 1:
        raise ValueError("DAG max raw inputs must be positive")
    rng = random.Random(seed)
    raw_material_count = dag_raw_material_count
    if raw_material_count is None:
        raw_material_count = rng.randint(1, 3)
    if not 1 <= raw_material_count <= 3:
        raise ValueError("DAG raw material count must be between one and three")

    columns = [f"crafter_{i + 1}" for i in range(width)]
    rng.shuffle(columns)
    raw_symbol_count = raw_material_count
    if raw_ownership == "private":
        raw_symbol_count = raw_material_count * width
    symbols = [f"r{x:06d}" for x in rng.sample(range(1_000_000), raw_symbol_count + width * span)]
    raw_items = [symbols.pop() for _ in range(raw_symbol_count)]
    outputs = {column: [symbols.pop() for _ in range(span)] for column in columns}

    # parents[(column, layer)] lists the producing columns in the previous layer.
    parents: dict[tuple[str, int], list[str]] = {}
    for layer in range(1, span):
        for column in columns:
            chosen = [column]
            others = [other for other in columns if other != column]
            rng.shuffle(others)
            for other in others:
                if len(chosen) >= dag_max_fan_in:
                    break
                if rng.random() < dag_cross_edge_density:
                    chosen.append(other)
            parents[(column, layer)] = chosen

    demand: Counter[str] = Counter()
    for column in columns:
        demand[outputs[column][-1]] += 1  # retain every target
    for (_, layer), producers in parents.items():
        for producer in producers:
            demand[outputs[producer][layer - 1]] += 1

    raw_needs: dict[str, dict[str, int]] = {column: {} for column in columns}
    if raw_ownership == "private":
        for index, column in enumerate(columns):
            owned = raw_items[index * raw_material_count : (index + 1) * raw_material_count]
            for item in owned:
                raw_needs[column][item] = rng.randint(1, quantity_scale)
    else:
        for index, item in enumerate(raw_items):
            raw_needs[columns[index % width]][item] = rng.randint(1, quantity_scale)
        for column in columns:
            desired = rng.randint(1, min(dag_max_raw_inputs, raw_material_count))
            candidates = [item for item in raw_items if item not in raw_needs[column]]
            rng.shuffle(candidates)
            for item in candidates[: max(0, desired - len(raw_needs[column]))]:
                raw_needs[column][item] = rng.randint(1, quantity_scale)
    initial_depot: Counter[str] = Counter()
    for needs in raw_needs.values():
        initial_depot.update(needs)
    # Proportional slack keeps "slightly redundant" comparable across widths.
    for item in raw_items:
        initial_depot[item] += math.ceil(resource_slack_fraction * initial_depot[item])
    for _ in range(resource_slack):
        initial_depot[rng.choice(raw_items)] += 1

    cards: dict[str, TaskCard] = {}
    recipes_by_column: dict[str, list[Recipe]] = {column: [] for column in columns}
    witness: list[tuple[str, str]] = []
    dependencies: list[tuple[str, str, str]] = []
    for layer in range(span):
        for column in columns:
            if layer == 0:
                inputs = dict(raw_needs[column])
            else:
                inputs = {outputs[producer][layer - 1]: 1 for producer in parents[(column, layer)]}
                for producer in parents[(column, layer)][1:]:
                    dependencies.append((producer, column, outputs[producer][layer - 1]))
            output = outputs[column][layer]
            recipe = Recipe(output=output, count=demand[output], inputs=inputs)
            recipes_by_column[column].append(recipe)
            witness.append((column, recipe.command))
    for column in columns:
        cards[column] = TaskCard(target=outputs[column][-1], recipes=recipes_by_column[column])

    task = WorkspaceTask(
        family="layered",
        seed=seed,
        initial_depot=dict(initial_depot),
        cards=cards,
        witness=witness,
        dependencies=dependencies,
    )
    task.certify()
    return task


def main() -> None:
    """Print certified JSON manifests for offline inspection and later replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument(
        "--family", choices=["chain", "fork_join", "random_dag", "layered"], default="chain"
    )
    parser.add_argument("--agents", type=int)
    parser.add_argument("--min-agents", type=int, default=2)
    parser.add_argument("--max-agents", type=int, default=5)
    parser.add_argument("--steps-per-agent", type=int, default=2)
    parser.add_argument("--dag-depth", type=int)
    parser.add_argument("--dag-max-fan-in", type=int, default=3)
    parser.add_argument("--dag-branching-factor", type=int, default=3)
    parser.add_argument("--dag-cross-edge-density", type=float, default=0.25)
    parser.add_argument("--dag-overlap-probability", type=float, default=0.5)
    parser.add_argument("--dag-raw-material-count", type=int)
    parser.add_argument("--dag-max-raw-inputs", type=int, default=3)
    parser.add_argument(
        "--dag-bottleneck-position", choices=["random", "early", "middle", "late"], default="random"
    )
    args = parser.parse_args()
    tasks: list[dict[str, object]] = []
    for i in range(args.count):
        task_seed = args.seed + i
        agents = args.agents
        if agents is None:
            agents = (
                sample_random_dag_agent_count(task_seed, args.min_agents, args.max_agents)
                if args.family == "random_dag"
                else 3
            )
        tasks.append(
            generate_task(
                seed=task_seed,
                family=args.family,
                crafter_count=agents,
                steps_per_agent=args.steps_per_agent,
                dag_depth=args.dag_depth,
                dag_max_fan_in=args.dag_max_fan_in,
                dag_branching_factor=args.dag_branching_factor,
                dag_cross_edge_density=args.dag_cross_edge_density,
                dag_overlap_probability=args.dag_overlap_probability,
                dag_bottleneck_position=args.dag_bottleneck_position,
                dag_raw_material_count=args.dag_raw_material_count,
                dag_max_raw_inputs=args.dag_max_raw_inputs,
            ).model_dump()
        )
    print(json.dumps(tasks, indent=2))


if __name__ == "__main__":
    main()
