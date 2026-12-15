"""oss-0094: the CHANGELOG's release dates are the days each release reached PyPI (US Eastern), and no doc gives the
benchmark's run time as ten minutes.

The PyPI dates below were read from https://pypi.org/pypi/sulci/json on 2026-12-14 (each release's first file's
upload_time, converted to America/New_York). The headings of 1.0.1, 1.1.0 and 1.12.0 had given the day the entry was
written. A release published after this test was written is not checked here."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]

PYPI_DATE_ET = {
    "1.0.0": "2026-10-20", "1.0.1": "2026-10-22", "1.1.0": "2026-10-31", "1.1.1": "2026-10-31",
    "1.2.0": "2026-11-01", "1.3.0": "2026-11-03", "1.3.1": "2026-11-04", "1.3.2": "2026-11-06",
    "1.4.0": "2026-11-09", "1.5.0": "2026-11-17", "1.6.0": "2026-11-22", "1.7.0": "2026-12-03",
    "1.8.0": "2026-12-04", "1.9.0": "2026-12-10", "1.10.0": "2026-12-13", "1.11.0": "2026-12-13",
    "1.12.0": "2026-12-14",
}


def test_changelog_headings_carry_the_pypi_date():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    headings = dict(re.findall(r"^## \[([0-9.]+)\] — (\d{4}-\d{2}-\d{2})", text, re.M))
    wrong = {v: (headings.get(v), d) for v, d in PYPI_DATE_ET.items() if headings.get(v) != d}
    assert not wrong, f"CHANGELOG date vs PyPI (US Eastern): {wrong}"


def test_no_doc_says_the_benchmark_takes_ten_minutes():
    for rel in ("README.md", "LOCAL_SETUP.md", "benchmark/README.md", "benchmark/run.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "~10 min" not in text and "roughly 10 minutes" not in text, rel
        assert "about 15 min" in text.lower(), rel
