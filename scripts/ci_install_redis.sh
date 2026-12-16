#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
#
# scripts/ci_install_redis.sh — install and start redis-server on a GitHub-hosted Ubuntu runner (oss-0098).
#
# tests.yml, publish.yml and release-gate.yml call this one script, so their Redis steps cannot drift apart.
#
# Why it isn't just `apt-get update && apt-get install`: `apt-get update` reads every package source on the runner image,
# including ones sulci never installs from, and fails if any one of them fails. On 2026-12-15 (oss-0095, PR #240) the
# ubuntu-latest 3.11 job stopped at "Install Redis" because packages.microsoft.com answered 403; a rerun went green with
# no change. So an error from `apt-get update` is reported as a warning and the script goes on. redis-server comes from
# Ubuntu's own archive: if that index was not fetched, the install fails, and so does this script, as it should.
# Network calls are retried and time out after 30 s each; the workflows cap the step at 5 minutes. The script waits up
# to 10 s for the server to answer PING.
set -uo pipefail

retries=3
# A stalled mirror waits at most 30 s a request, not until the job's ceiling (tests.yml, 2026-08-19, #151).
net=(-o Acquire::Retries="$retries" -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30)
if ! sudo apt-get update "${net[@]}"; then
  echo "::warning title=apt-get update::a package source failed to update (often a runner-image source sulci does not use); installing redis-server from the lists that were fetched"
fi
if ! sudo apt-get install -y --no-install-recommends "${net[@]}" redis-server; then
  echo "::error title=Install Redis::apt-get install redis-server failed"
  exit 1
fi
sudo service redis-server start || { echo "::error title=Install Redis::redis-server did not start"; exit 1; }
for _ in 1 2 3 4 5 6 7 8 9 10; do
  if redis-cli ping 2>/dev/null | grep -qx PONG; then
    echo "redis-server is up: PONG"
    exit 0
  fi
  sleep 1
done
echo "::error title=Install Redis::redis-server did not answer PING within 10 s"
exit 1
