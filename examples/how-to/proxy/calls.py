# SPDX-License-Identifier: Apache-2.0
# Copyright 2027 Sulci Labs Inc.
"""Watch Sulci Proxy's call feed: one line per call, labels only (the feed holds no question or answer text).

    python calls.py          # Ctrl+C to stop
    python calls.py --once   # print the calls the proxy has kept so far, then stop

Set SULCI_PROXY if the proxy is not on http://127.0.0.1:8787.
"""
import json, os, sys, time, urllib.request

PROXY = os.environ.get("SULCI_PROXY", "http://127.0.0.1:8787")


def show(page):
    for c in page["calls"]:
        if c["cache"] == "hit":
            print(f"  [cache] similarity {c['similarity']:.2f}")
        elif c["cache"] == "miss":
            print("  [model] answer stored")
        else:
            print(f"  [model] not cached: {c['reason'] or c['cache']}")


if "--once" in sys.argv:
    show(json.load(urllib.request.urlopen(f"{PROXY}/calls?since=0")))
    sys.exit(0)

since = json.load(urllib.request.urlopen(f"{PROXY}/calls?limit=1000")).get("next", 0)   # only calls from now on
print("watching Sulci Proxy calls …")
while True:
    page = json.load(urllib.request.urlopen(f"{PROXY}/calls?since={since}"))
    show(page)
    since = page["next"]
    time.sleep(0.5)
