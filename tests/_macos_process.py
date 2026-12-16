# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/_macos_process.py
───────────────────────
Lets the whole suite run in ONE pytest process on macOS, as publish.yml runs it on Linux (oss-0099):

    pytest tests/ sulci/tests/

Until oss-0099 that command died on a Mac with "Abort trap: 6" (exit 134) or a segfault, and kits had to run the
suite a file or a CI step at a time. Measured on an M-series Mac, 2026-12-15 (macOS 26.5.2, Python 3.12.13, torch
2.11.0, faiss 1.12.0, pymilvus/grpcio, milvus-lite), the abort was three problems stacked:

1. **Several OpenMP runtimes in one process.** faiss, torch, scikit-learn and milvus-lite each ship a libomp.dylib.
   Without ``KMP_DUPLICATE_LIB_OK`` the second one refuses to start (OMP Error #15, SIGABRT); with it alone, faiss and
   torch still crash each other's worker threads (SIGSEGV in ``__kmp_suspend_64``). ``KMP_DUPLICATE_LIB_OK=TRUE`` plus
   ``OMP_NUM_THREADS=1`` ran a faiss+torch script that crashed every other way. (The Makefile has exported the first
   since issue #43; that alone was not enough.)
2. **gRPC's fork handler.** pymilvus loads grpcio; a later test that starts a process (``subprocess.run``, a fork)
   ran grpc's ``PosixEventEngine::AfterFork`` handler, which aborted the pytest process. ``GRPC_ENABLE_FORK_SUPPORT=0``
   turns those handlers off; nothing here forks a process that then uses gRPC.
3. **macOS's open-file limit, 256 by default.** The run then stopped at 45% with ``[Errno 24] Too many open files``.

With all three the suite passed in one process: 1,979 passed, 93 skipped, 0 failed, 78 s.

So, on macOS only, tests/conftest.py calls ``macos_process_settings()`` before any test module imports torch, faiss
or grpc (pytest loads conftest.py first):
- the three variables are set unless already set (``setdefault``: yours win);
- the soft open-file limit is raised to 10,240, or to the hard limit if that is lower.

Why not a conftest.py at the repository root: pytest would then put the root on ``sys.path``, and the suite would
import ``sulci`` from the checkout instead of the installed package that CI's jobs test.

Linux and Windows are untouched: CI's Linux jobs have one system libomp and a high file limit, and keep running as
they always have. A variable set after its library loaded has no effect, which is why conftest.py calls this at load time and not
in a fixture; ``macos_process_settings`` warns if one of those libraries was already imported.
"""
from __future__ import annotations

import os
import sys
import warnings

MACOS_ENV = {
    "KMP_DUPLICATE_LIB_OK": "TRUE",   # let a second libomp start (OMP Error #15 otherwise)
    "OMP_NUM_THREADS": "1",           # no OpenMP worker threads for the runtimes to crash in
    "GRPC_ENABLE_FORK_SUPPORT": "0",  # grpc's AfterFork handler aborted the process at a test's fork
}
OPEN_FILES = 10240
ENOUGH_FILES = 4096   # below this, warn: the whole suite in one process ran out at 256
LOADED_TOO_EARLY = ("torch", "faiss", "grpc", "sklearn", "milvus_lite")


def macos_process_settings(environ=None, platform=None, resource_module=None, modules=None):
    """Apply the macOS settings above; return what was changed, for the tests. A no-op off macOS."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    modules = sys.modules if modules is None else modules
    changed = {}
    if platform != "darwin":
        return changed
    early = [m for m in LOADED_TOO_EARLY if m in modules]
    if early:
        warnings.warn(f"tests/conftest.py: {', '.join(early)} imported before the macOS settings; they may not apply")
    for key, value in MACOS_ENV.items():
        if key not in environ:
            environ[key] = value
            changed[key] = value
    try:
        resource = resource_module
        if resource is None:
            import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = OPEN_FILES if hard == resource.RLIM_INFINITY else min(OPEN_FILES, hard)
        if soft != resource.RLIM_INFINITY and soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
            changed["RLIMIT_NOFILE"] = (soft, want)
            soft = want
        if soft != resource.RLIM_INFINITY and soft < ENOUGH_FILES:
            # A process cannot raise its soft limit past the hard one. `ulimit -n N` in bash and zsh sets both, so a
            # shell that ran `ulimit -n 256` leaves 256 here (measured: the run then stopped at 45%, Errno 24).
            warnings.warn(f"tests/conftest.py: the open-file limit is {soft} (hard limit {hard}); the whole suite in "
                          f"one process needs more. In a new shell, or after `ulimit -n {OPEN_FILES}`, it is raised here")
    except (ImportError, ValueError, OSError) as e:
        warnings.warn(f"tests/conftest.py: could not raise the open-file limit ({e}); try `ulimit -n {OPEN_FILES}`")
    return changed
