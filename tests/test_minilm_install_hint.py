# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0102 (S8): without sentence-transformers, MiniLMEmbedder names the default local backend's extra."""
import sys

import pytest

from sulci.embeddings.minilm import MiniLMEmbedder


def test_the_hint_names_the_sqlite_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)   # import fails as if not installed
    with pytest.raises(ImportError) as e:
        MiniLMEmbedder()
    msg = str(e.value)
    assert 'pip install "sulci[sqlite]"' in msg
    assert "sulci[chroma]" not in msg
    assert "sentence-transformers not found" in msg
