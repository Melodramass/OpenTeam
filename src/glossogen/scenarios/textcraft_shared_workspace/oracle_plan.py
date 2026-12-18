"""Oracle communication: the plan a perfect coordinator would hand each crafter.

Every witness craft takes one slot; a craft is ready once the crafts making its
inputs are done. Each slot, the free crafters take the ready crafts with the
longest remaining chain first (highest-level-first list scheduling), ties broken
by witness order.
"""

from glossogen.scenarios.textcraft_shared_workspace.tasks import WorkspaceTask


def list_schedule(task: WorkspaceTask, seats: list[str]) -> dict[str, list[str]]:
    """Each seat's crafting commands in the order it should run them."""
    recipes = {recipe.command: recipe for card in task.cards.values() for recipe in card.recipes}
    crafts = [command for _, command in task.witness]
    position = {command: index for index, command in enumerate(crafts)}
    producer = {recipes[command].output: command for command in crafts}
    parents = {
        command: [producer[item] for item in recipes[command].inputs if item in producer]
        for command in crafts
    }
    children: dict[str, list[str]] = {command: [] for command in crafts}
    for command, producers in parents.items():
        for parent in producers:
            children[parent].append(command)
    # The witness is in dependency order, so walking it backwards sees children first.
    level: dict[str, int] = {}
    for command in reversed(crafts):
        level[command] = 1 + max((level[child] for child in children[command]), default=0)
    done: set[str] = set()
    plan: dict[str, list[str]] = {seat: [] for seat in seats}
    while len(done) < len(crafts):
        ready = sorted(
            (
                command
                for command in crafts
                if command not in done and all(parent in done for parent in parents[command])
            ),
            key=lambda command: (-level[command], position[command]),
        )[: len(seats)]
        for seat, command in zip(seats, ready, strict=False):
            plan[seat].append(command)
        done.update(ready)
    return plan
