#!/bin/bash
# Exercise every shim subcommand the evaluator uses, the way container.py calls them. Needs gold_eval.sh's
# $WORK/images.json (or PBSHIM_IMAGES) and the cppcheck task image.
WORK=${PB_CLEANROOM_WORK:?set PB_CLEANROOM_WORK to the image directory}
command -v apptainer > /dev/null || { echo "apptainer not found on PATH" >&2; exit 1; }
export PBSHIM_IMAGES=${PBSHIM_IMAGES:-$WORK/images.json} PBSHIM_STATE=/dev/shm/pbshim-selftest-$USER
chmod -R u+rwX $PBSHIM_STATE 2>/dev/null; rm -rf $PBSHIM_STATE; D=$(cd "$(dirname "$0")" && pwd)/docker
c=$($D run -d --init --name x -w /workspace --cpus 8 -e A=1 programbench/danmar_1776_cppcheck.0a5b103:task_cleanroom_v6 sleep 2h) || exit 1
echo "run: $c"
$D exec -w /workspace $c bash -lc 'echo "uid=$(id -u) pwd=$PWD A=$A HOME=$HOME"; ls -A /opt/pbench | wc -l | sed "s/^/opt-pbench-entries=/"'
$D exec $c mkdir -p /workspace/
printf 'hello\n' > /tmp/st_f; tar -C /tmp -czf /tmp/st.tgz st_f
$D exec -i $c tar -C /workspace/ -xzf - < /tmp/st.tgz && echo "tar-in OK"
$D exec $c bash -lc 'cp -f /etc/resolv.conf /tmp/r.bak && printf "nameserver 192.0.2.1\n" > /etc/resolv.conf && cat /etc/resolv.conf && cat /tmp/r.bak > /etc/resolv.conf' && echo "resolv rewrite OK"
$D exec $c bash -lc 'mv /workspace/st_f /opt/programbench-stashed-executable-do-not-modify && echo stash-OK'
$D exec $c bash -lc 'pip3 install -q --disable-pip-version-check pytest-rerunfailures==16.4 && echo pip-OK' 2>&1 | tail -1
$D cp /tmp/st_f $c:/tmp/copied.py && $D exec $c cat /tmp/copied.py
$D exec $c bash -c 'sleep 600 & echo started'; $D exec $c bash -c 'kill -KILL -1 2>/dev/null; sleep 0.2; true'; $D exec $c bash -c 'pgrep -c sleep || echo no-sleep-left'
$D commit $c programbench-compiled/x:abc >/dev/null && echo commit-OK; $D stop $c; $D rm -f $c
b=$($D run -d --init -w /workspace -e PYTEST_ADDOPTS=--max-worker-restart=4 programbench-compiled/x:abc sleep 2h) || exit 1
$D exec $b bash -lc 'cat /opt/programbench-stashed-executable-do-not-modify; python3 -c "import pytest_rerunfailures; print(\"rerun-plugin-inherited\")"; ls -A /opt/pbench | wc -l | sed "s/^/opt-pbench-entries=/"; echo "<x/>" > /workspace/r.xml; rm -f /workspace/st_f; echo rm-file-from-lower-OK'
$D cp $b:/workspace/r.xml /tmp/st_out && cat /tmp/st_out
$D stop $b; $D rm -f $b; $D rmi -f programbench-compiled/x:abc
echo "left: $(ls $PBSHIM_STATE/containers | wc -l) containers, $(ls $PBSHIM_STATE/layers | wc -l) layers, $(ls $PBSHIM_STATE/images | wc -l) images"
