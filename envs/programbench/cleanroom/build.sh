#!/bin/bash
# Build the arm64 cleanroom images with Apptainer (fakeroot, no root needed). Run on a compute node.
#   build.sh base            -> $WORK/pb_base_arm64.sif   (APT_SOURCE=live when the snapshot service is down)
#   build.sh TASK            -> $WORK/TASK/TASK_cleanroom_arm64.sif, after prepare.py TASK $WORK
# WORK is $PB_CLEANROOM_WORK. Each image is built in node-local
# $TMPDIR first and copied to WORK only when the build passes, so a failed build never replaces a good image.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WHAT=${1:?usage: build.sh base|pandoc|cppcheck|ctags|duckdb|rumdl|php}
WORK=${PB_CLEANROOM_WORK:?set PB_CLEANROOM_WORK to the image directory}
command -v apptainer > /dev/null || { echo "apptainer not found on PATH" >&2; exit 1; }
LOCAL=${TMPDIR:-/tmp}/pb_cleanroom_build_$USER
export APPTAINER_CACHEDIR=$LOCAL/cache APPTAINER_TMPDIR=$LOCAL/tmp
mkdir -p "$WORK" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

if [ "$WHAT" = base ]; then
    cd "$WORK"
    cp "$HERE/defs/pb_base_arm64.def" .
    apptainer build -F --fakeroot --build-arg "APT_SOURCE=${APT_SOURCE:-snapshot}" "$LOCAL/pb_base_arm64.sif" \
        pb_base_arm64.def > build_base.log 2>&1 || { tail -30 build_base.log; exit 1; }
    cp "$LOCAL/pb_base_arm64.sif" pb_base_arm64.sif
    echo "base image built (apt source: ${APT_SOURCE:-snapshot})"
    exit 0
fi

[ -f "$WORK/pb_base_arm64.sif" ] || { echo "build the base image first: build.sh base" >&2; exit 1; }
[ -f "$WORK/$WHAT/${WHAT}_cleanroom_arm64.def" ] || python3 "$HERE/prepare.py" "$WHAT" "$WORK"
cd "$WORK/$WHAT"
apptainer build -F --fakeroot "$LOCAL/${WHAT}_cleanroom_arm64.sif" "${WHAT}_cleanroom_arm64.def" > build_task.log 2>&1 \
    || { tail -30 build_task.log; exit 1; }
cp "$LOCAL/${WHAT}_cleanroom_arm64.sif" "${WHAT}_cleanroom_arm64.sif"
echo "$WHAT: task image built: $WORK/$WHAT/${WHAT}_cleanroom_arm64.sif"
