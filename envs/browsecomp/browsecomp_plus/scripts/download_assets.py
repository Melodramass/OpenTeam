"""Download the BrowseComp-Plus models, corpus and index at pinned revisions. CPU and network only.

Decrypts the queries with the official script and checks their sha256. Writes assets.env, which points
loaders at the snapshot paths rather than at mutable refs/main.

  python download_assets.py --data-root /path/to/bcp_data --browsecomp-root /path/to/BrowseComp-Plus --hf-home $HF_HOME
"""

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import os
import shlex
from pathlib import Path

MODELS = {
    "MODEL_PATH": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", None),
    "EMBEDDING_MODEL_PATH": (
        "Qwen/Qwen3-Embedding-8B",
        "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
        None,
    ),
    "SNIPPET_TOKENIZER_PATH": (
        "Qwen/Qwen3-0.6B",
        "c1899de289a04d12100db370d81485cdf75e47ca",
        ["tokenizer*", "vocab.json", "merges.txt", "config.json"],
    ),
    "JUDGE_MODEL_PATH": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137", None),
}
DATASETS = {
    "Tevatron/browsecomp-plus": "144cff8e35b5eaef7e526346aa60774a9deb941f",
    "Tevatron/browsecomp-plus-corpus": "b27b02bc3e45511b8b82a13e6f90ce761df726f6",
    "Tevatron/browsecomp-plus-indexes": "b3f37f70c33829eb09d04784a54277a31871fd63",
}
QUERY_SHA256 = "d3d47d3cd6a8e14fa24268b75fbbda50dadd280d09c30412257978933b9c0bfa"


def write_env(path, settings):
    path.write_text(
        "# Generated asset paths; source this before prepare/launch.\n"
        + "".join(f"export {key}={shlex.quote(str(value))}\n" for key, value in settings.items())
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--browsecomp-root", required=True)
    ap.add_argument("--hf-home", required=True)
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="Check remote revisions and sizes without downloading",
    )
    args = ap.parse_args()
    data, reference, cache = (
        Path(p).expanduser().resolve() for p in (args.data_root, args.browsecomp_root, args.hf_home)
    )
    decrypt_script = reference / "scripts_build_index/decrypt_dataset.py"
    if not decrypt_script.is_file():
        raise SystemExit(f"Clone BrowseComp-Plus first; missing {decrypt_script}")
    # Set before importing HF libraries: their cache/offline constants are read at import.
    os.environ.update(
        HF_HOME=str(cache),
        HF_HUB_CACHE=str(cache / "hub"),
        HF_DATASETS_CACHE=str(cache / "datasets"),
        HF_HUB_OFFLINE="0",
        HF_DATASETS_OFFLINE="0",
    )
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    records = []
    for repo, revision in DATASETS.items():
        info = api.dataset_info(repo, revision=revision, files_metadata=True)
        # The official corpus reader uses the default dataset revision. Refuse a
        # moving default rather than silently warming a different corpus cache.
        if api.dataset_info(repo).sha != revision:
            raise SystemExit(
                f"{repo} main changed; review corpus/default-cache handling before proceeding"
            )
        files = info.siblings
        if repo.endswith("-indexes"):
            files = [f for f in files if f.rfilename.startswith("qwen3-embedding-8b/")]
        records.append(dict(repo=repo, revision=info.sha, bytes=sum(f.size or 0 for f in files)))
    for repo, revision, patterns in MODELS.values():
        info = api.model_info(repo, revision=revision, files_metadata=True)
        files = [
            f
            for f in info.siblings
            if patterns is None or any(fnmatch.fnmatch(f.rfilename, p) for p in patterns)
        ]
        records.append(dict(repo=repo, revision=info.sha, bytes=sum(f.size or 0 for f in files)))
    print(
        json.dumps(
            {
                "assets": records,
                "download_bytes_before_cache_reuse": sum(r["bytes"] for r in records),
            },
            indent=2,
        ),
        flush=True,
    )
    if args.check_only:
        return

    from datasets import load_dataset

    for folder in (data / "data", data / "topics-qrels", data / "indexes"):
        folder.mkdir(parents=True, exist_ok=True)
    questions = data / "topics-qrels/queries.tsv"
    gold = data / "data/browsecomp_plus_decrypted.jsonl"
    if not (
        questions.is_file()
        and gold.is_file()
        and hashlib.sha256(questions.read_bytes()).hexdigest() == QUERY_SHA256
        and sum(1 for _ in gold.open(encoding="utf-8")) == 830
    ):
        spec = importlib.util.spec_from_file_location("official_decrypt", decrypt_script)
        decrypt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(decrypt)
        ds = load_dataset(
            "Tevatron/browsecomp-plus", split="test", cache_dir=str(cache / "datasets")
        )
        assert len(ds) == 830, "Unexpected query dataset size"
        gold_tmp, questions_tmp = gold.with_suffix(".jsonl.tmp"), questions.with_suffix(".tsv.tmp")
        with (
            gold_tmp.open("w", encoding="utf-8") as output,
            questions_tmp.open("w", encoding="utf-8") as topics,
        ):
            for i, row in enumerate(ds, 1):
                row = decrypt.transform_decrypt(row, decrypt.DEFAULT_CANARY, {"query_id"})
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                query = str(row.get("query", "")).replace("\t", " ")
                topics.write(f"{row.get('query_id', '')}\t{query}\n")
                if i % 100 == 0:
                    print(f"Decrypted {i}/830 queries locally", flush=True)
        assert hashlib.sha256(questions_tmp.read_bytes()).hexdigest() == QUERY_SHA256, (
            "Query text differs from the pinned checksum"
        )
        gold_tmp.replace(gold)
        questions_tmp.replace(questions)

    corpus = load_dataset(
        "Tevatron/browsecomp-plus-corpus", split="train", cache_dir=str(cache / "datasets")
    )
    print(f"Corpus cached: {len(corpus)} documents", flush=True)
    snapshot_download(
        "Tevatron/browsecomp-plus-indexes",
        repo_type="dataset",
        revision=DATASETS["Tevatron/browsecomp-plus-indexes"],
        allow_patterns=["qwen3-embedding-8b/*"],
        local_dir=str(data / "indexes"),
        max_workers=4,
    )
    shards = list((data / "indexes/qwen3-embedding-8b").glob("corpus.shard*.pkl"))
    assert len(shards) == 4, "Expected four Qwen3-Embedding-8B index shards"
    settings = dict(
        BCP_DATA=data,
        BROWSECOMP_DATA=data,
        BCP_ROOT=reference,
        HF_HOME=cache,
        HF_HUB_CACHE=cache / "hub",
        HF_DATASETS_CACHE=cache / "datasets",
    )
    for key, (repo, revision, patterns) in MODELS.items():
        print(f"Caching {repo}@{revision}", flush=True)
        settings[key] = snapshot_download(
            repo,
            revision=revision,
            allow_patterns=patterns,
            cache_dir=str(cache / "hub"),
            max_workers=4,
        )
    settings.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    write_env(data / "assets.env", settings)
    (data / "assets.json").write_text(
        json.dumps(
            dict(
                assets=records,
                corpus_documents=len(corpus),
                query_sha256=QUERY_SHA256,
                paths={k: str(v) for k, v in settings.items()},
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Assets ready. Run: source {shlex.quote(str(data / 'assets.env'))}")


if __name__ == "__main__":
    main()
