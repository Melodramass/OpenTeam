#!/bin/bash
# Serve DeepSeek-V4.1-Flash with SGLang in docker (lmsysorg/sglang dev-dsv41 image, pinned by digest): TP=4, EP=4,
# a 1M-token context, endpoint http://127.0.0.1:$PORT/v1, API key glossogen-local.
#
# Weights: deepseek-ai/DeepSeek-V4.1-Flash at revision 314113f8a7dadb388215396ba5fbee2c610a04d6, downloaded first:
#   hf download deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --local-dir "$WEIGHTS"
#
# PROFILE picks the flags for the number of agents on the server:
# - solo: one agent. DSpark speculative decoding for latency; at mem fraction 0.75 its SWA pool sized for 64
#   requests leaves no room for the KV pool, so the batch is capped at 16.
# - team: several agents with long contexts. Decode needs temporary memory roughly in proportion to the summed
#   context of the batch (a batch of six ~450k-token contexts asked for 9.7 GB at 0.8 and stopped the server), so
#   the batch is capped (MAX_RUNNING, default 5) at mem fraction 0.72, and HiCache keeps the contexts that do not
#   fit the GPU KV pool. Requests beyond the cap queue.
# Both use 4096-token prefill chunks: at the default 16384, prefill activations grew with context length until the
# scheduler ran out of memory. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True avoids the fragmentation behind
# an OOM seen at 0.8 (21 GB reserved but unallocated against a 9.7 GB request).
#
# Harness side: DeepSeek-V4.1 writes tool calls as JSON inside the DSML invoke tag (parsed as empty arguments)
# when a tool definition carries "strict": true, so run the agents with SELF_HOSTED_NO_STRICT_TOOLS=1.
# Environment: GPUS, PORT, NAME, WEIGHTS, PROFILE, MAX_RUNNING, MEM_FRAC (overrides the profile's), IMAGE.
set -euo pipefail

# ---- env ----
IMAGE=${IMAGE:-lmsysorg/sglang@sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860}
NAME=${NAME:-dsv41}
GPUS=${GPUS:-0,1,2,3}
PORT=${PORT:-8100}
WEIGHTS=${WEIGHTS:?set WEIGHTS to the directory holding the DeepSeek-V4.1-Flash shards}
PROFILE=${PROFILE:-team}
MAX_RUNNING=${MAX_RUNNING:-5}
API_KEY=glossogen-local
case "$PROFILE" in
  solo) SPEC=(--mem-fraction-static "${MEM_FRAC:-0.75}" --max-running-requests 16
              --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --cuda-graph-max-bs-decode 16) ;;
  team) SPEC=(--mem-fraction-static "${MEM_FRAC:-0.72}" --max-running-requests "$MAX_RUNNING"
              --enable-hierarchical-cache --hicache-ratio 3) ;;
  *) echo "PROFILE must be solo or team" >&2; exit 1 ;;
esac

# ---- engine ----
docker run -d --name "$NAME" --gpus "\"device=$GPUS\"" --ipc=host --network=host --shm-size 64g \
  -v "$WEIGHTS:/weights:ro" \
  -e HF_HUB_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$IMAGE" \
  python3 -m sglang.launch_server \
    --trust-remote-code --model-path /weights --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
    --host 127.0.0.1 --port "$PORT" --tp 4 --ep-size 4 \
    --context-length 1048576 --chunked-prefill-size 4096 "${SPEC[@]}" \
    --reasoning-parser auto --tool-call-parser auto \
    --api-key "$API_KEY"

echo "started container $NAME ($PROFILE); logs: docker logs -f $NAME"
