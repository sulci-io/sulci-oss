# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0085: examples/isolation_scenarios.py runs, offline, on every CI job.

The example is what the README's "Per-user answers?" note and the Customer Guide, section 6.6, point readers to. Each
of its asserts is a promise those pages make (who is served whose answers), so running it here keeps the example and
the promises from drifting apart. scripts/run_examples.py runs the same file with the real MiniLM model.
"""
import importlib.util
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "isolation_scenarios.py"


def _load():
    spec = importlib.util.spec_from_file_location("isolation_scenarios", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_isolation_scenario_holds(tmp_path, fake_embedder, capsys):
    _load().main(embedding_model=fake_embedder, root=tmp_path)
    out = capsys.readouterr().out
    for n in range(1, 6):
        assert f"{n}. " in out
    assert "All isolation scenarios held." in out
