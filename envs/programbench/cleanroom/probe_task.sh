#!/bin/bash
# Run a task image the way an agent sees it (offline, workspace bound at /workspace) and check it.
#   probe_task.sh TASK   (pandoc | cppcheck | ctags | duckdb | rumdl | php); WORK as in build.sh
set -u
T=${1:?usage: probe_task.sh TASK}
WORK=${PB_CLEANROOM_WORK:?set PB_CLEANROOM_WORK to the image directory}
command -v apptainer > /dev/null || { echo "apptainer not found on PATH" >&2; exit 1; }
IMG=$WORK/$T/${T}_cleanroom_arm64.sif
case $T in
  pandoc)   SMOKE='./executable --version | head -1; echo "# Hi" | ./executable -t html' ;;
  cppcheck) SMOKE='./executable --version; printf "int main(){int a[2]; a[3]=0; return 0;}\n" > /tmp/t.c; ./executable -q /tmp/t.c' ;;
  ctags)    SMOKE='./executable --version | head -1; printf "int foo(void){return 0;}\n" > /tmp/t.c; ./executable -o - /tmp/t.c' ;;
  php)      SMOKE='./executable -v | head -1; ./executable -r "echo strtoupper(\"hi\"), PHP_EOL, json_encode([1,2]), PHP_EOL;"; ./executable -m | tr "\\n" " "; echo' ;;
  rumdl)    SMOKE='./executable --version; printf "# Title\n\nSome text with trailing space \n" > /tmp/t.md; ./executable check /tmp/t.md; echo "exit=$?"' ;;
  duckdb)   SMOKE='./executable --version; ./executable -c "SELECT 42 AS answer, version() AS v"; printf "a,b\n1,x\n2,y\n" > /tmp/t.csv; printf "SELECT b, a*10 FROM read_csv(\x27/tmp/t.csv\x27) ORDER BY a;\n" > /tmp/q.sql; ./executable -csv < /tmp/q.sql' ;;
esac
WS=${TMPDIR:-/tmp}/pb_ws_${T}_$USER; rm -rf "$WS"; mkdir -p "$WS"
# Writable workspace on node-local disk, seeded from the image (documents, git history, executable link).
apptainer exec "$IMG" cp -a /opt/pbench/seed/. "$WS/"
RUN=(apptainer exec --containall --cleanenv --net --network none --bind "$WS:/workspace" --pwd /workspace "$IMG")
echo "== workspace:"; "${RUN[@]}" bash -c 'ls -la; git log --oneline; git ls-files'
echo "== reference runs:"; "${RUN[@]}" bash -c "$SMOKE" 2>&1
echo "== reference unreadable:"; "${RUN[@]}" bash -c 'cat ./executable > /dev/null 2>&1 && echo READ-OK || echo cannot-read; cp ./executable /tmp/x 2>&1 | tail -1; chmod u+r /opt/pbench/executable 2>&1 | tail -1'
echo "== offline:"; "${RUN[@]}" bash -c 'timeout 5 bash -c "</dev/tcp/1.1.1.1/443" 2>/dev/null && echo ONLINE || echo OFFLINE'
echo "== toolchain:"; "${RUN[@]}" bash -c 'gcc --version | head -1; python3 --version; rustc --version; go version; pytest --version 2>&1 | head -1; cat /etc/programbench-apt-source'
echo "== compile.sh contract (python):"; "${RUN[@]}" bash -c 'printf "#!/usr/bin/env python3\nimport sys; print(sys.stdin.read().upper(), end=\"\")\n" > main.py && printf "#!/bin/bash\ncp main.py executable.new && chmod +x executable.new && mv executable.new executable\n" > compile.sh && chmod +x compile.sh && rm executable && ./compile.sh && echo hi | ./executable'
echo "== instance per worker:"; apptainer instance start --containall --net --network none --bind "$WS:/workspace" "$IMG" "w_$T" > /dev/null 2>&1; apptainer exec --pwd /workspace "instance://w_$T" bash -c 'echo in-instance; ls | head -3'; apptainer instance stop "w_$T" > /dev/null 2>&1
