#!/bin/bash
# Serve Qwen3.8-27B with SGLang v0.5.23 in docker: one TP=4 worker with MTP (NEXTN, 3 steps), a 262,144-token
# context and Qwen3.8's thinking-mode sampling as the server default. Endpoint: http://$HOST:$PORT/v1, API key
# glossogen-local (what experiments/env_bridge.py sends).
#
#   GPUS=0,1,2,3 PORT=8100 HF_CACHE=/path/to/hf_cache bash serving/serve_qwen.sh
#
# Environment: GPUS, PORT, HOST (0.0.0.0 to serve other nodes), NAME (container name), HF_CACHE (a Hugging Face
# hub cache holding Qwen/Qwen3.8-27B), MEM_FRAC (default 0.85), IMAGE, MTP=0 to turn speculative decoding off,
# Q3C_PATCH=1 for the patched tool-call parser (patches/qwen3_coder).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${IMAGE:-lmsysorg/sglang:v0.5.23}
NAME=${NAME:-qwen}
GPUS=${GPUS:-0,1,2,3}
PORT=${PORT:-8100}
HOST=${HOST:-127.0.0.1}
MEM_FRAC=${MEM_FRAC:-0.85}
HF_CACHE=${HF_CACHE:?set HF_CACHE to a Hugging Face hub cache holding Qwen/Qwen3.8-27B}
SGL=/sgl-workspace/sglang/python/sglang/srt
SAMPLING='{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0,"presence_penalty":0.0,"repetition_penalty":1.0}'

# SGLang 0.5.23 returns a weight_versions list in the response metadata, which the OpenAI SDK (and so
# pydantic-ai) rejects; the patch keeps only the weight_version string.
MOUNTS=(-v "$HERE/patches/weight_versions.py:$SGL/utils/weight_versions.py:ro")
if [ "${Q3C_PATCH:-0}" = 1 ]; then
  MOUNTS+=(-v "$HERE/patches/qwen3_coder/qwen3_coder_detector.py:$SGL/function_call/qwen3_coder_detector.py:ro")
fi
SPEC=()
if [ "${MTP:-1}" = 1 ]; then
  SPEC=(--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1
        --speculative-num-draft-tokens 4)
fi

docker run -d --name "$NAME" --gpus "\"device=$GPUS\"" --ipc=host --network=host --shm-size 32g \
  -v "$HF_CACHE:/hf" "${MOUNTS[@]}" \
  -e HF_HUB_CACHE=/hf -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
  "$IMAGE" \
  python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3.8-27B --served-model-name Qwen/Qwen3.8-27B \
    --host "$HOST" --port "$PORT" --tp 4 \
    --context-length 262144 --mem-fraction-static "$MEM_FRAC" \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
    --api-key glossogen-local \
    --sampling-defaults model --preferred-sampling-params "$SAMPLING" \
    --enable-cache-report --random-seed 0 "${SPEC[@]}"

echo "started container $NAME; logs: docker logs -f $NAME"
