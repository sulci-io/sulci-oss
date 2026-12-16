# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0098: scripts/ci_install_redis.sh, the one Redis step of tests.yml, publish.yml and release-gate.yml.

On 2026-12-15 (PR #240) a job failed at "Install Redis" because `apt-get update` got a 403 from packages.microsoft.com,
a runner-image source sulci never installs from. The script reports such an update error as a warning and goes on;
the install itself, the start and the PING still fail the step. These tests hold the workflows to the script, and run
the script against stand-ins for sudo, apt-get, service, redis-cli and sleep, so no package is installed.
"""
from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "ci_install_redis.sh"
WORKFLOWS = ROOT / ".github" / "workflows"


@pytest.mark.parametrize("name", ["tests.yml", "publish.yml", "release-gate.yml"])
def test_each_workflow_installs_redis_with_the_script(name):
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    steps = re.findall(r"- name: Install Redis[^\n]*\n(.*?)(?=\n      - name:|\Z)", text, re.S)
    assert len(steps) == 1, f"{name}: expected one Install Redis step, found {len(steps)}"
    assert "run: bash scripts/ci_install_redis.sh" in steps[0]
    assert "timeout-minutes: 5" in steps[0], f"{name}: the Install Redis step has no timeout"
    commands = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    assert not [line for line in commands if "apt-get" in line], f"{name} calls apt-get directly: use the script"


def test_the_script_is_in_the_scripts_readme():
    assert "`ci_install_redis.sh`" in (ROOT / "scripts" / "README.md").read_text(encoding="utf-8")


STUBS = {
    "sudo": 'exec "$@"\n',
    "apt-get": 'echo "apt-get $*" >> "$LOG"\n'
               'case "$1" in update) exit "${UPDATE_RC:-0}";; install) exit "${INSTALL_RC:-0}";; esac\n',
    "service": 'echo "service $*" >> "$LOG"; exit "${START_RC:-0}"\n',
    "redis-cli": 'n=$(cat "$COUNT" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$COUNT"\n'
                 '[ "$n" -ge "${PONG_AFTER:-1}" ] && echo PONG || { echo "Could not connect" >&2; exit 1; }\n',
    "sleep": "exit 0\n",
}


@pytest.fixture
def run(tmp_path):
    if os.name == "nt":
        pytest.skip("the script runs on Ubuntu runners; its stand-ins are POSIX shell")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in STUBS.items():
        p = bin_dir / name
        p.write_text("#!/bin/sh\n" + body)
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    log, count = tmp_path / "log", tmp_path / "count"

    def _run(**env):
        e = {"PATH": f"{bin_dir}{os.pathsep}/usr/bin:/bin", "LOG": str(log), "COUNT": str(count)}
        e.update({k: str(v) for k, v in env.items()})
        r = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=e, timeout=30)
        return r, (log.read_text() if log.exists() else "")
    return _run


def test_all_well(run):
    r, log = run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PONG" in r.stdout and "::warning" not in r.stdout
    assert "apt-get install -y --no-install-recommends -o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 redis-server" in log
    assert "service redis-server start" in log


def test_an_update_error_is_a_warning_and_the_install_still_runs(run):
    r, log = run(UPDATE_RC=100)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "::warning title=apt-get update::" in r.stdout
    assert "apt-get install" in log


def test_a_failed_install_fails_the_step(run):
    r, log = run(INSTALL_RC=100)
    assert r.returncode == 1
    assert "::error title=Install Redis::apt-get install redis-server failed" in r.stdout
    assert "service" not in log


def test_a_failed_start_fails_the_step(run):
    r, _ = run(START_RC=1)
    assert r.returncode == 1
    assert "did not start" in r.stdout


def test_it_waits_for_the_server_to_answer(run):
    r, _ = run(PONG_AFTER=4)
    assert r.returncode == 0, r.stdout + r.stderr


def test_a_server_that_never_answers_fails_the_step(run):
    r, _ = run(PONG_AFTER=99)
    assert r.returncode == 1
    assert "did not answer PING within 10 s" in r.stdout
