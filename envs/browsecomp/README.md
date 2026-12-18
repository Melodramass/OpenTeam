# browsecomp

[BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) as the `browsecomp_v1` instance kind of the `env_bridge` scenario. Each instance is one question. The team searches a fixed corpus of about 100,000 web documents, writes its answer to `ANSWER.md` and pushes it to `main`. The answer on `main` when the run ends is graded with the official BrowseComp-Plus grader prompt. The paper uses 100 questions with a 30-minute budget each.

- `browsecomp_plus/task.py` builds instances and grades them. With `--tools browser` (the setting in the paper), agents get `./search`, `./open` and `./find` over whole documents, as in TRACE. With `--tools search` they get the official main setting: the top 5 hits, cut to each document's first 512 tokens. Searches cost no time and have no limit. When the answer on `main` changes, an agent that had already finished is called back.
- `browsecomp_plus/scripts/retrieval_server.py` serves the official FAISS retriever (Qwen3-Embedding-8B) over HTTP. It needs torch, faiss and tevatron, so it runs in its own Python environment.
- `browsecomp_plus/scripts/download_assets.py` downloads the models, corpus and index at pinned revisions and decrypts the queries with the official script.
- `browsecomp_plus/regrade_official.py` regrades finished runs with the official judge settings: Qwen3-32B, temperature 0.7, top-p 0.8, thinking off. During a run, answers are judged by the agents' own server.

## Setup

```bash
git clone https://github.com/texttron/BrowseComp-Plus $BCP/BrowseComp-Plus
uv venv $BCP/retrieval-env --python 3.12 && source $BCP/retrieval-env/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu130
uv pip install transformers faiss-cpu datasets peft accelerate fastapi uvicorn sentencepiece huggingface_hub
git clone https://github.com/texttron/tevatron $BCP/tevatron && git -C $BCP/tevatron checkout dd063104c81a76d6a77c845f667b46b9e5abd625
uv pip install -e $BCP/tevatron
python envs/browsecomp/browsecomp_plus/scripts/download_assets.py \
    --data-root $BCP/data --browsecomp-root $BCP/BrowseComp-Plus --hf-home $HF_HOME
deactivate
```

The script writes `$BCP/data/assets.env` with the local paths and `$BCP/data/data/browsecomp_plus_decrypted.jsonl` with all 830 questions and their answers. Keep that file and the bank out of public places.

The 100 questions are 20 fixed ones plus 80 drawn from the other 810 with `random.Random(42)`:

```bash
QIDS="5 11 51 53 56 59 61 67 71 81 83 86 105 107 116 122 126 134 140 153 154 155 156 161 169 174 179 180 181 \
190 194 196 199 210 216 226 228 240 261 285 289 294 349 362 384 393 396 401 405 411 418 434 480 495 498 513 517 \
579 583 590 602 610 618 621 630 639 643 709 712 745 753 760 827 883 897 909 923 951 972 976 996 999 1021 1033 \
1040 1044 1060 1078 1098 1134 1141 1147 1167 1192 1201 1207 1208 1226 1231 1242"
cd envs/browsecomp
python -m browsecomp_plus.task build --bank $BCP/banks/bcp100_browser \
    --ground-truth $BCP/data/data/browsecomp_plus_decrypted.jsonl --query-ids $QIDS --tools browser
```

Start the retriever on one GPU before a run. The team runs reach it through `BCP_RETRIEVAL_URL`, which defaults to `http://127.0.0.1:8090`:

```bash
source $BCP/data/assets.env
$BCP/retrieval-env/bin/python envs/browsecomp/browsecomp_plus/scripts/retrieval_server.py \
    --browsecomp-root $BCP/BrowseComp-Plus --index-path "$BCP/data/indexes/qwen3-embedding-8b/corpus.shard*.pkl" \
    --model-name "$EMBEDDING_MODEL_PATH" --snippet-tokenizer "$SNIPPET_TOKENIZER_PATH" --snippet-max-tokens 512 \
    --host 127.0.0.1 --port 8090
```

After the runs, serve `$JUDGE_MODEL_PATH` (Qwen3-32B) and regrade:

```bash
python -m browsecomp_plus.regrade_official --out <run output dir> --bank $BCP/banks/bcp100_browser \
    --judge-base-url http://127.0.0.1:8200/v1
```
