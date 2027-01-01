# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Inject any embedder callable; hybrid RRF fuses it with BM25.

This example uses a tiny deterministic hashing vectorizer so it
runs offline with no downloads — it demonstrates the seam, it is
not a quality embedder. For the measured configuration install
the extra and use the real model:

    pip install "toolshortlist[embedding]"
    from toolshortlist import SentenceTransformerEmbedder
    router = Router(catalogue,
                    embedder=SentenceTransformerEmbedder(),
                    strategy="embedding", namespace_alpha=0.3)

    python3 examples/embedding_callable.py
"""
import hashlib
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]
                       / "src"))

from quickstart import TOOLS  # noqa: E402  (same directory)

from toolshortlist import Catalogue, Router  # noqa: E402


def hashing_embedder(texts, dims=256):
    """Bag-of-words hashing vectors (toy; deterministic, offline)."""
    vectors = []
    for text in texts:
        vec = [0.0] * dims
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16)
            vec[bucket % dims] += 1.0
        vectors.append(vec)
    return vectors


def main():
    catalogue = Catalogue.from_mcp(TOOLS)
    for strategy in ("embedding", "hybrid"):
        router = Router(catalogue, embedder=hashing_embedder,
                        strategy=strategy)
        result = router.route("send a message to the team channel",
                              top_k=2)
        print(f"{strategy}: " + ", ".join(
            f"{s.tool.id} ({s.score:.3f})" for s in result.tools))


if __name__ == "__main__":
    main()
