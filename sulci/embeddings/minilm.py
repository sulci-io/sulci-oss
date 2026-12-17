# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.

"""
sulci/embeddings/minilm.py
Local sentence-transformers embeddings — free, no API key, CPU-friendly.

Models:
    "minilm"  →  all-MiniLM-L6-v2      384-dim   fast    good quality
    "mpnet"   →  all-mpnet-base-v2      768-dim   slower  better quality
    "bge"     →  BAAI/bge-base-en-v1.5  768-dim   slower  best open-source

First call downloads the model (~90 MB for MiniLM). Cached locally after.
"""
from __future__ import annotations


class MiniLMEmbedder:

    MODELS = {
        "minilm": "all-MiniLM-L6-v2",
        "mpnet":  "all-mpnet-base-v2",
        "bge":    "BAAI/bge-base-en-v1.5",
    }

    def __init__(self, model_name: str = "minilm"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers not found.\n"
                # oss-0102 (S8): this named sulci[chroma], which installs ChromaDB too; the local default backend
                # (Cache's examples, sulci-proxy's --backend) is sqlite, whose extra brings only sentence-transformers.
                "Install with: pip install \"sulci[sqlite]\"  (or your backend's extra, such as \"sulci[qdrant]\")"
            )
        model_id    = self.MODELS.get(model_name, model_name)
        self._model = SentenceTransformer(model_id)
        # sentence-transformers v3+ renamed get_sentence_embedding_dimension →
        # get_embedding_dimension (the old name still works but emits a
        # FutureWarning). hasattr guard preserves v2.x compatibility.
        self._dim   = (
            self._model.get_embedding_dimension()
            if hasattr(self._model, "get_embedding_dimension")
            else self._model.get_sentence_embedding_dimension()
        )

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        """Embed a single string. Returns L2-normalised vector."""
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple strings in one efficient batch call."""
        return self._model.encode(
            texts, normalize_embeddings=True, batch_size=64
        ).tolist()
