"""Train and evaluate the router models.

    uv run python -m workers.router_training.train                 # synthetic seed data
    uv run python -m workers.router_training.train --data labels.jsonl
    uv run python -m workers.router_training.train --embedding-url http://localhost:8081/v1 \
        --embedding-model BAAI/bge-small-en-v1.5                     # must match the gateway's embedder

Writes ``router-full--<embedder>.npz`` (embedding + features; one per embedder, so models for
different embedding spaces live side by side), ``router-features.npz`` (features only) and
``metrics--<embedder>.json`` to ``--out`` (default: gateway/router/models).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

from gateway.cache.embeddings import Embedder, HashingEmbedder, OpenAICompatibleEmbedder
from gateway.cache.keys import normalize
from gateway.router.classifier import LogisticModel, train_logistic
from gateway.router.features import extract_features
from gateway.router.router import candidate_model_path, full_model_path, model_slug
from gateway.schemas import ChatCompletionRequest
from workers.router_training.dataset import Example, load_jsonl, split_by_group, synthetic_examples

SMALL_T, FRONTIER_T = 0.35, 0.70


def features_matrix(examples: list[Example]) -> np.ndarray:
    def as_request(prompt: str) -> ChatCompletionRequest:
        return ChatCompletionRequest(model="auto", messages=[{"role": "user", "content": prompt}])

    return np.vstack([extract_features(as_request(e.prompt)) for e in examples])


async def embed_all(embedder: Embedder, examples: list[Example], batch: int = 64) -> np.ndarray:
    texts = [normalize(e.prompt) for e in examples]
    parts = [await embedder.embed(texts[i:i + batch]) for i in range(0, len(texts), batch)]
    return np.vstack(parts)


def evaluate(model: LogisticModel, X: np.ndarray, y: np.ndarray) -> dict:
    scores = model.score_batch(X)
    pred = (scores >= 0.5).astype(int)
    tiers = np.where(scores < SMALL_T, "small", np.where(scores < FRONTIER_T, "medium", "frontier"))
    complex_mask, simple_mask = y == 1, y == 0
    tp = int(((pred == 1) & complex_mask).sum())
    return {
        "accuracy": round(float((pred == y).mean()), 4),
        "complex_recall": round(tp / max(1, int(complex_mask.sum())), 4),
        "complex_precision": round(tp / max(1, int((pred == 1).sum())), 4),
        # quality risk: complex prompts that would be sent to the small tier
        "complex_routed_to_small": round(float((tiers[complex_mask] == "small").mean()), 4),
        # savings opportunity missed: simple prompts sent to the frontier tier
        "simple_routed_to_frontier": round(float((tiers[simple_mask] == "frontier").mean()), 4),
        "tier_share": {t: round(float((tiers == t).mean()), 4) for t in ("small", "medium", "frontier")},
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="JSONL with prompt/label (default: synthetic seed set)")
    ap.add_argument("--out", default="gateway/router/models")
    ap.add_argument("--embedding-url", help="OpenAI-compatible embeddings URL (default: hashing)")
    ap.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--candidate", action="store_true",
                    help="write a canary candidate (router-candidate--<embedder>.npz), not the live model")
    ap.add_argument("--complex-weight", type=float, default=1.5,
                    help=">1 makes misrouting complex prompts to the small tier costlier")
    args = ap.parse_args()

    examples = load_jsonl(args.data) if args.data else synthetic_examples()
    train, test = split_by_group(examples)
    print(f"examples: {len(examples)}  train: {len(train)}  test: {len(test)} (held-out templates)")

    if args.embedding_url:
        client = httpx.AsyncClient(base_url=args.embedding_url.rstrip("/") + "/", timeout=60)
        embedder: Embedder = OpenAICompatibleEmbedder(client, model=args.embedding_model, dim=args.dim)
        embedder_id = f"openai:{args.embedding_model}:{args.dim}"
    else:
        embedder = HashingEmbedder(args.dim)
        embedder_id = f"hashing:{args.dim}"

    f_train, f_test = features_matrix(train), features_matrix(test)
    e_train, e_test = await embed_all(embedder, train), await embed_all(embedder, test)
    y_train = np.array([e.label for e in train])
    y_test = np.array([e.label for e in test])
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M")

    full = train_logistic(np.hstack([e_train, f_train]), y_train, version=f"full-{stamp}",
                          embedder=embedder_id, class_weight_complex=args.complex_weight)
    feats = train_logistic(f_train, y_train, version=f"features-{stamp}", embedder=None,
                           class_weight_complex=args.complex_weight)

    metrics = {
        "trained_at": stamp,
        "data": args.data or "synthetic",
        "embedder": embedder_id,
        "n_train": len(train),
        "n_test": len(test),
        "full_model": evaluate(full, np.hstack([e_test, f_test]), y_test),
        "features_model": evaluate(feats, f_test, y_test),
    }
    if args.candidate:
        write_candidate(Path(args.out), full, embedder_id)
    else:
        write_outputs(Path(args.out), full, feats, metrics)
    print(json.dumps(metrics, indent=2))


def write_candidate(out: Path, full: LogisticModel, embedder_id: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    full.save(candidate_model_path(out, embedder_id))


def write_outputs(out: Path, full: LogisticModel, feats: LogisticModel, metrics: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    full.save(full_model_path(out, full.embedder or ""))
    feats.save(out / "router-features.npz")
    slug = model_slug(full.embedder or "")
    (out / f"metrics--{slug}.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
