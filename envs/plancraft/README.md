# plancraft

[PlanCraft](https://github.com/gautierdag/plancraft) (Dagan et al. 2024) as the `plancraft_v1` instance kind of the `env_bridge` scenario. Each instance is one PlanCraft example, a target item and a starting inventory. The paper uses every example of the official `test.small` split (117: 40 easy, 20 medium, 37 hard, 20 impossible) with 15 minutes per episode.

The repository holds `TASK.md` and `./plancraft`, which has the subcommands `obs`, `act "move: ..."`, `act "smelt: ..."`, `act "impossible: ..."` and `search ITEM`. An episode has one environment, so every agent on a team acts on the same crafting table and inventory. The environment's state when the episode ends is graded, not the repository.

Kept from PlanCraft: the text observation, the actions and their syntax, the gold recipe search, the 30-step limit, and success defined as the target in an inventory slot (or `impossible` on an impossible example). Changed for agents in a terminal: `obs` and `search` are commands and cost no step. Only `act` counts, and a team shares one step limit.

## Setup

The environment server imports `plancraft` (0.4.9), so it runs in its own Python environment:

```bash
uv venv /path/to/plancraft-venv --python 3.12
uv pip install --python /path/to/plancraft-venv/bin/python plancraft==0.4.9
DATA=$(/path/to/plancraft-venv/bin/python -c "import plancraft, os; print(os.path.dirname(plancraft.__file__))")/data
IDS=$(python3 -c "import json; print(' '.join(e['id'] for e in json.load(open('$DATA/test.small.json'))))")
python -m plancraft_task.task build --bank /path/to/banks/test_small117 --data $DATA --split test.small \
    --ids $IDS --max-steps 30
```

Start the server before a run. Team runs reach it through `PLANCRAFT_ENV_URL`:

```bash
(cd envs/plancraft/plancraft_task/scripts && /path/to/plancraft-venv/bin/python -I env_server.py --port 8095) &
export PLANCRAFT_ENV_URL=http://127.0.0.1:8095
```

`tests/` runs the kind against a stub environment server.
