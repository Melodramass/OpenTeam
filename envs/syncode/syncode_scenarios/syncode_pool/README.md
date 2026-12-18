# syncode_pool

The base scenario that `env_bridge` extends. It runs one instance under the `workspace_action_v3` runner, records each agent's commands and their results, and grades the workspace when the round ends (`<run_dir>/syncode/result.json`). `env_bridge` replaces the shared workspace with one git clone per agent and adds the team harness on top.
