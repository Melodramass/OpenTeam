#!/bin/bash
# Gold check: submit each arm64 reference as the solution and run the official `programbench eval`, unchanged,
# through shim/docker. Run on a compute node after building the task images.
#   gold_eval.sh [TASK ...]   (default: pandoc cppcheck ctags duckdb; also rumdl, php); WORK as in build.sh
# Installs ProgramBench at the commit the task files pin into $WORK/programbench and $WORK/pbenv (uv) once.
# Expected: cppcheck 2126/2126, ctags 2255/2258, pandoc 5128/5214; README.md has the reasons.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${PB_CLEANROOM_WORK:?set PB_CLEANROOM_WORK to the image directory}
PB_COMMIT=895f65916bc5ba34a915d36da321fde0301125ad
TASKS=("${@:-pandoc cppcheck ctags duckdb}"); read -r -a TASKS <<< "${TASKS[*]}"
command -v apptainer > /dev/null || { echo "apptainer not found on PATH" >&2; exit 1; }

if [ ! -x "$WORK/pbenv/bin/programbench" ]; then
    [ -d "$WORK/programbench" ] || git clone -q https://github.com/facebookresearch/ProgramBench.git "$WORK/programbench"
    git -C "$WORK/programbench" checkout -q "$PB_COMMIT"
    uv venv -q -p 3.13 "$WORK/pbenv"
    VIRTUAL_ENV=$WORK/pbenv uv pip install -q -e "$WORK/programbench"
fi

python3 - "$WORK" "$HERE/tasks.json" > "$WORK/images.json" <<'EOF'
import json, sys
work, tasks = sys.argv[1], json.load(open(sys.argv[2]))
print(json.dumps({t["image"]: f"{work}/{name}/{name}_cleanroom_arm64.sif" for name, t in tasks.items()}, indent=1))
EOF
export PROGRAMBENCH_DOCKER_EXECUTABLE=$HERE/shim/docker PBSHIM_IMAGES=$WORK/images.json
export PBSHIM_STATE=${PBSHIM_STATE:-/dev/shm/pbshim-$USER} HF_HOME=${HF_HOME:-$WORK/hf_home}
chmod -R u+rwX "$PBSHIM_STATE" 2> /dev/null || true; rm -rf "$PBSHIM_STATE"

G=$WORK/gold_run/gold; rm -rf "$WORK/gold_run"; mkdir -p "$G"
for t in "${TASKS[@]}"; do
    iid=$(python3 -c "import json; print(json.load(open('$HERE/tasks.json'))['$t']['instance_id'])")
    S=$WORK/gold_run/src_$t; mkdir -p "$S" "$G/$iid"
    # The reference, read as fakeroot root (agents run without fakeroot and cannot read it).
    apptainer -q exec --fakeroot "$WORK/$t/${t}_cleanroom_arm64.sif" cat /opt/pbench/executable > "$S/ref.bin"
    printf '#!/bin/bash\nset -e\ncp ref.bin executable\nchmod +x executable\n' > "$S/compile.sh"; chmod +x "$S/compile.sh"
    tar -C "$S" -czf "$G/$iid/submission.tar.gz" compile.sh ref.bin
done
cd "$WORK"
"$WORK/pbenv/bin/programbench" eval gold_run/gold -o gold_run/eval -w 3 -b 4 --docker-cpus 8 > gold_run/eval.log 2>&1
"$WORK/pbenv/bin/python" - <<'EOF'
import pathlib
from programbench.submission import benchmark_instances, test_results_map
instances = benchmark_instances()
for eval_json in sorted(pathlib.Path("gold_run/eval/gold").glob("*/*.eval.json")):
    results = test_results_map(eval_json, instances[eval_json.parent.name])
    print(f"{eval_json.parent.name}: {sum(results.values())}/{len(results)} passed")
EOF
