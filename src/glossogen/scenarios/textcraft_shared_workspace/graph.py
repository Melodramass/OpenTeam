"""Evaluator-only structural analysis and Graphviz rendering for task manifests."""

import html
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import cast

from glossogen.scenarios.textcraft_shared_workspace.tasks import WorkspaceTask

OwnerMap = dict[str, tuple[str, int]]
GraphEdge = tuple[str, str, int, str]


def _graph(task: WorkspaceTask) -> tuple[OwnerMap, list[GraphEdge]]:
    owners = {
        recipe.output: (agent, stage)
        for agent, card in task.cards.items()
        for stage, recipe in enumerate(card.recipes)
    }
    edges: list[GraphEdge] = []
    for consumer, card in task.cards.items():
        for recipe in card.recipes:
            for item, quantity in recipe.inputs.items():
                if item in owners:
                    kind = "local" if owners[item][0] == consumer else "cross"
                    edges.append((item, recipe.output, quantity, kind))
                else:
                    edges.append((item, recipe.output, quantity, "raw"))
    return owners, edges


def analyze_task(task: WorkspaceTask) -> dict[str, object]:
    """Return topology metrics computed from the realized recipe DAG."""
    owners, edges = _graph(task)
    nodes: set[str] = set(owners)
    incoming: dict[str, list[str]] = defaultdict(list)
    outgoing: dict[str, list[str]] = defaultdict(list)
    indegree: Counter[str] = Counter()
    for source, target, _, kind in edges:
        if kind != "raw":
            outgoing[source].append(target)
            incoming[target].append(source)
            indegree[target] += 1
    queue: deque[str] = deque(sorted(node for node in nodes if indegree[node] == 0))
    depth: dict[str, int] = dict.fromkeys(nodes, 1)
    visited: list[str] = []
    while queue:
        node = queue.popleft()
        visited.append(node)
        for child in outgoing[node]:
            depth[child] = max(depth[child], depth[node] + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if len(visited) != len(nodes):
        raise ValueError("recipe graph is cyclic")

    agent_incoming: dict[str, set[str]] = {agent: set() for agent in task.cards}
    agent_outgoing: Counter[str] = Counter()
    for producer, consumer, _ in task.dependencies:
        agent_incoming[consumer].add(producer)
        agent_outgoing[producer] += 1
    agent_depth: dict[str, int] = {}
    remaining = set(task.cards)
    while remaining:
        ready = sorted(a for a in remaining if agent_incoming[a] <= agent_depth.keys())
        if not ready:
            # Layered columns may feed each other at different layers; the
            # recipe graph stays acyclic but card-level layering is undefined.
            if task.family != "layered":
                raise ValueError("agent dependency graph is cyclic")
            agent_depth = {}
            break
        for agent in ready:
            agent_depth[agent] = 1 + max((agent_depth[p] for p in agent_incoming[agent]), default=0)
            remaining.remove(agent)

    crafted_in: Counter[str] = Counter(target for _, target, _, kind in edges if kind != "raw")
    crafted_out: Counter[str] = Counter(source for source, _, _, kind in edges if kind != "raw")
    max_out = max(crafted_out.values(), default=0)
    bottlenecks = sorted(node for node in nodes if crafted_out[node] == max_out and max_out > 0)
    target_by_agent = {agent: card.target for agent, card in task.cards.items()}
    overlap_edges = [
        (producer, consumer, item)
        for producer, consumer, item in task.dependencies
        if item != target_by_agent[producer]
    ]
    recipe_depth = max(depth.values(), default=0)
    path_count: dict[str, int] = dict.fromkeys(nodes, 1)
    for node in visited:
        if incoming[node]:
            path_count[node] = sum(path_count[parent] for parent in incoming[node])
    recipe_width: Counter[int] = Counter(depth.values())
    agent_width: Counter[int] = Counter(agent_depth.values())
    return {
        "task_id": task.task_id,
        "family": task.family,
        "seed": task.seed,
        "agents": len(task.cards),
        "raw_materials": len(task.initial_depot),
        "max_raw_inputs": max(
            (
                len(recipe.inputs.keys() & task.initial_depot.keys())
                for card in task.cards.values()
                for recipe in card.recipes
            ),
            default=0,
        ),
        "recipe_nodes": len(nodes),
        "recipe_edges": sum(1 for *_, kind in edges if kind != "raw"),
        "cross_agent_edges": len(task.dependencies),
        "agent_dag_depth": max(agent_depth.values(), default=0) if agent_depth else None,
        "recipe_dag_depth": recipe_depth,
        "agent_parallel_width": max(agent_width.values(), default=0) if agent_depth else None,
        "recipe_parallel_width": max(recipe_width.values(), default=0),
        "root_to_leaf_paths": sum(path_count[node] for node in nodes if not outgoing[node]),
        "root_agents": sum(not parents for parents in agent_incoming.values()),
        "max_fan_in": max(crafted_in.values(), default=0),
        "max_fan_out": max_out,
        "max_agent_fan_in": max((len(parents) for parents in agent_incoming.values()), default=0),
        "max_agent_fan_out": max(agent_outgoing.values(), default=0),
        "max_recipe_fan_in": max(crafted_in.values(), default=0),
        "max_item_fan_out": max_out,
        "branch_points": sum(value > 1 for value in crafted_out.values()),
        "join_points": sum(value > 1 for value in crafted_in.values()),
        "shared_precursors": sum(value > 1 for value in crafted_out.values()),
        "overlap_edges": len(overlap_edges),
        "overlap_fraction": (
            len(overlap_edges) / len(task.dependencies) if task.dependencies else 0.0
        ),
        "bottleneck_items": bottlenecks,
        "bottleneck_depth_fraction": (
            sum((depth[node] - 1) / max(1, recipe_depth - 1) for node in bottlenecks)
            / len(bottlenecks)
            if bottlenecks
            else None
        ),
    }


def task_to_dot(task: WorkspaceTask) -> str:
    """Render a task as DOT without exposing it to runtime agents."""
    _, edges = _graph(task)
    metrics = analyze_task(task)
    bottlenecks = set(cast(list[str], metrics["bottleneck_items"]))
    fanout: Counter[str] = Counter(source for source, _, _, kind in edges if kind != "raw")
    colors = ["#2563eb", "#7c3aed", "#059669", "#dc2626", "#d97706", "#0891b2"]
    lines: list[str] = [
        "digraph task {",
        '  graph [rankdir=LR, bgcolor="white", compound=true, fontname="Helvetica"];',
        '  node [shape=box, style="rounded,filled", fillcolor="white", fontname="Helvetica"];',
        '  edge [fontname="Helvetica", fontsize=9];',
    ]
    raw_items = sorted(set(task.initial_depot))
    for item in raw_items:
        quantity = task.initial_depot[item]
        lines.append(
            f'  "{item}" [shape=ellipse, fillcolor="#fef3c7", '
            f'label="{item}\\nraw × {quantity}"];'
        )
    for agent_index, (agent, card) in enumerate(task.cards.items()):
        color = colors[agent_index % len(colors)]
        lines.append(
            f'  subgraph "cluster_{agent}" {{ label="{agent}"; color="{color}"; penwidth=2;'
        )
        for stage, recipe in enumerate(card.recipes):
            flags: list[str] = []
            if recipe.output == card.target:
                flags.append("TARGET")
            if fanout[recipe.output] > 1:
                flags.append(f"shared ×{fanout[recipe.output]}")
            label = f"{recipe.output}\\nstage {stage + 1} · yield {recipe.count}"
            if flags:
                label += "\\n" + " · ".join(flags)
            fill = (
                "#fee2e2"
                if recipe.output in bottlenecks
                else ("#dcfce7" if recipe.output == card.target else "white")
            )
            penwidth = 3 if recipe.output in bottlenecks else 1
            lines.append(
                f'    "{recipe.output}" [label="{label}", color="{color}", '
                f'fillcolor="{fill}", penwidth={penwidth}];'
            )
        lines.append("  }")
    for source, target, quantity, kind in edges:
        if kind == "raw":
            attrs = 'color="#a16207"'
        elif kind == "cross":
            attrs = 'color="#2563eb", style=dashed, penwidth=2'
        else:
            attrs = 'color="#64748b"'
        lines.append(f'  "{source}" -> "{target}" [label="×{quantity}", {attrs}];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def gallery_html(entries: list[tuple[WorkspaceTask, Path]]) -> str:
    """Build a static index that embeds already-rendered SVG artifacts."""
    cards: list[str] = []
    for task, svg_path in entries:
        metrics = analyze_task(task)
        facts = " · ".join(
            f"{name}={metrics[name]}"
            for name in (
                "agents",
                "raw_materials",
                "agent_dag_depth",
                "recipe_dag_depth",
                "max_agent_fan_in",
                "max_item_fan_out",
                "overlap_edges",
            )
        )
        cards.append(
            f"<section><h2>{html.escape(task.task_id)} · seed {task.seed}</h2>"
            f'<p>{html.escape(facts)}</p><img src="{html.escape(svg_path.name)}" '
            'loading="lazy"></section>'
        )
    prefix = """<!doctype html>
<meta charset="utf-8">
<title>Shared workspace DAG gallery</title>
<style>
body { font: 14px system-ui; margin: 2rem; background: #f8fafc; color: #0f172a; }
section { background: white; padding: 1rem; margin: 1rem 0; border: 1px solid #cbd5e1; }
img { max-width: 100%; height: auto; }
h2 { font-size: 1rem; }
</style>
<h1>Shared workspace DAG gallery</h1>
<p>Blue dashed edges cross agent boundaries. Red nodes are maximum fan-out
bottlenecks; green nodes are private targets.</p>
"""
    return prefix + "".join(cards)
