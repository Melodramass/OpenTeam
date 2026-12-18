# Serving

Agents talk to an OpenAI-compatible chat endpoint. We served every model with SGLang.

## Qwen3.8-27B

```bash
GPUS=0,1,2,3 PORT=8100 HF_CACHE=/path/to/hf_cache bash serving/serve_qwen.sh
```

One TP=4 worker on a 4-GPU node, with:

- MTP speculative decoding (NEXTN, 3 steps)
- a 262,144-token context
- Qwen3.8's thinking-mode sampling as the server default: temperature 1.0, top_p 0.95, top_k 20, min_p 0,
  presence and repetition penalties off

Teams of 1, 8 and 32 agents share one such server. Run the driver with `SELF_HOSTED_STREAMING=1`.

Two patches can be mounted into the image:

- `patches/weight_versions.py` is always mounted. SGLang 0.5.23 returns a list of weight versions in the
  response metadata, and the OpenAI SDK rejects any value there that is not a string.
- `patches/qwen3_coder/` is mounted with `Q3C_PATCH=1`. Qwen3.8 writes tool arguments raw between XML-like
  tags. The stock parser ends an argument at the first `</parameter>` or `</function>` it sees, even inside
  the value, so a shell command that writes such a tag (a cppcheck `.cfg` file, for example) arrives cut. The
  patched parser takes an end tag only when the text after it is what the chat template emits next. Its
  tests run without SGLang installed: `python -m pytest serving/patches/qwen3_coder/tests`.

### More than one server

The 128-agent run used 5 nodes, each running the worker above, behind SGLang's router with cache-aware
routing:

```bash
python3 -m sglang_router.launch_router --worker-urls http://node1:8100 http://node2:8100 ... \
  --policy cache_aware --balance-abs-threshold 8 --balance-rel-threshold 1.2 \
  --api-key glossogen-local --host 0.0.0.0 --port 8000
```

The router's default balance threshold (64) let requests that share a prompt pile onto one worker. With
thresholds of 8 and 1.2 they spread evenly. Start the workers with `HOST=0.0.0.0`. 128 agents with
150k-token contexts need about 20M tokens of KV cache. At 0.85 memory fraction, four such nodes were the
fewest that held it without evicting prefixes.

## DeepSeek-V4.1-Flash

```bash
WEIGHTS=/path/to/DeepSeek-V4.1-Flash PROFILE=team bash serving/serve_deepseek.sh
```

Run the agents with `SELF_HOSTED_NO_STRICT_TOOLS=1` (see the script header). If replies sometimes come back
without a tool call, `SELF_HOSTED_TEXT_TURN_RETRIES=N` resends such a request up to N times when the reply
looks like a tool call the server could not parse.
