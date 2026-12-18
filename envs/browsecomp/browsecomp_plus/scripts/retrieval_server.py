"""HTTP retrieval service for browsecomp_v1 instances.

Wraps the official BrowseComp-Plus ``FaissSearcher`` (dense Qwen3-Embedding index) and
reproduces the official tool output: top-k hits with docid, score and a snippet cut to
``--snippet-max-tokens`` tokens of the Qwen3-0.6B tokenizer. Runs in an environment with
torch, faiss, tevatron and datasets, separate from the main one:

    python retrieval_server.py --browsecomp-root /path/to/BrowseComp-Plus \
        --index-path "/path/indexes/qwen3-embedding-8b/corpus.shard*.pkl" \
        --model-name Qwen/Qwen3-Embedding-8B --port 8090
"""

import argparse
import functools
import logging
import sys
import threading
import types
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer

logger = logging.getLogger("browsecomp_retrieval")


class SearchRequest(BaseModel):
    query: str
    k: int


class SearchHit(BaseModel):
    docid: str
    score: float
    snippet: str
    url: str


class SearchResponse(BaseModel):
    hits: list[SearchHit]


class DocumentRequest(BaseModel):
    docid: str


class DocumentResponse(BaseModel):
    docid: str
    text: str
    url: str


class HealthResponse(BaseModel):
    status: str
    documents: int
    snippet_max_tokens: int


def build_app(
    searcher: object, snippet_tokenizer: object, snippet_max_tokens: int, urls: dict[str, str]
) -> FastAPI:
    """One encoder on one GPU: requests are answered one at a time. ``urls`` maps docid to the
    corpus url."""
    app = FastAPI()
    lock = threading.Lock()

    def snippet_of(text: str) -> str:
        if snippet_max_tokens <= 0:
            return text
        tokens = snippet_tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) <= snippet_max_tokens:
            return text
        return snippet_tokenizer.decode(tokens[:snippet_max_tokens], skip_special_tokens=True)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            documents=len(searcher.docid_to_text),
            snippet_max_tokens=snippet_max_tokens,
        )

    @app.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest) -> SearchResponse:
        with lock:
            candidates = searcher.search(request.query, request.k)
        return SearchResponse(
            hits=[
                SearchHit(
                    docid=str(c["docid"]),
                    score=float(c["score"]),
                    snippet=snippet_of(c["text"]),
                    url=urls.get(str(c["docid"]), ""),
                )
                for c in candidates
            ]
        )

    @app.post("/get_document", response_model=DocumentResponse)
    def get_document(request: DocumentRequest) -> DocumentResponse:
        document = searcher.get_document(request.docid)
        if document is None:
            raise HTTPException(status_code=404, detail=f"No document with docid {request.docid}")
        docid = str(document["docid"])
        return DocumentResponse(docid=docid, text=document["text"], url=urls.get(docid, ""))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browsecomp-root", required=True, help="BrowseComp-Plus checkout")
    parser.add_argument("--index-path", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--snippet-tokenizer",
        default="Qwen/Qwen3-0.6B",
        help="HF model ID or pinned local tokenizer snapshot",
    )
    parser.add_argument("--snippet-max-tokens", type=int, required=True)
    parser.add_argument(
        "--attn-implementation", required=True, choices=["flash_attention_2", "sdpa", "eager"]
    )
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    # The official searcher modules import each other as the top-level package ``searchers``,
    # whose __init__ also imports the BM25 searcher (pyserini, Java). Registering the package
    # without running __init__ loads only the dense searcher.
    package_dir = Path(args.browsecomp_root) / "searcher" / "searchers"
    package = types.ModuleType("searchers")
    package.__path__ = [str(package_dir)]
    sys.modules["searchers"] = package
    from searchers import faiss_searcher

    # The official searcher builds tevatron's ModelArguments, whose default attention is
    # flash_attention_2. flash-attn has no build here, so the encoder runs PyTorch SDPA.
    faiss_searcher.ModelArguments = functools.partial(
        faiss_searcher.ModelArguments, attn_implementation=args.attn_implementation
    )
    FaissSearcher = faiss_searcher.FaissSearcher

    searcher_args = argparse.Namespace(
        index_path=args.index_path,
        model_name=args.model_name,
        normalize=True,
        pooling="eos",
        torch_dtype="float16",
        dataset_name="Tevatron/browsecomp-plus-corpus",
        task_prefix=(
            "Instruct: Given a web search query, retrieve relevant passages that answer the"
            " query\nQuery:"
        ),
        max_length=8192,
    )
    searcher = FaissSearcher(searcher_args)
    snippet_tokenizer = AutoTokenizer.from_pretrained(args.snippet_tokenizer)
    from datasets import load_dataset

    corpus = load_dataset(searcher_args.dataset_name, split="train")
    urls = {str(d): u or "" for d, u in zip(corpus["docid"], corpus["url"])}
    logger.info("Serving %d documents on %s:%d", len(searcher.docid_to_text), args.host, args.port)
    app = build_app(
        searcher=searcher,
        snippet_tokenizer=snippet_tokenizer,
        snippet_max_tokens=args.snippet_max_tokens,
        urls=urls,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
