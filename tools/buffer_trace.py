#!/usr/bin/env python3
"""Summarize a ROCKET_BUFFER_TRACE=1 log of the Rust `run` example.

Run the model with `ROCKET_BUFFER_TRACE=1 RUN_CALL_MARKERS=1` and pass the
stderr log. For every call it prints how the buffer cache served the call's
allocations (fresh GEM objects, free ones reused, and ones taken behind a
dealloca's frontier), and the peak number of transients of each size out at
once, counted two ways:

- issue: freed when its `queue_dealloca` is issued, the program's order;
- give:  freed when its GEM object reaches the cache.

The cache needs the `give` peak of objects. Before ISSUES.md P17 that peak
grew over the first calls with how far the host ran ahead of the device;
with allocations given back in program order it equals the `issue` peak.

    tools/buffer_trace.py run.log
"""

import collections
import re
import sys


def main(path):
    call = None
    calls = []
    takes = collections.defaultdict(collections.Counter)
    size_of_handle = {}
    size_of_ptr = {}
    out_issue = collections.Counter()
    out_give = collections.Counter()
    peak = {}
    for line in open(path, errors="replace"):
        marker = re.match(r"=== call (\d+) begin", line)
        if marker:
            call = int(marker.group(1))
            calls.append(call)
            peak[call] = (collections.Counter(), collections.Counter())
            continue
        event = re.match(r"bt \d+ (\S+) (.*)", line)
        if not event:
            continue
        kind, rest = event.groups()
        words = rest.split()
        fields = dict(word.split("=", 1) for word in words if "=" in word)
        if kind == "take":
            size_of_handle[fields["h"]] = int(fields["size"])
            if call is not None:
                takes[call][words[0]] += 1
        elif kind == "alloca":
            size = size_of_handle.get(fields["h"])
            if size is None:
                continue
            size_of_ptr[fields["ptr"]] = size
            out_issue[size] += 1
            out_give[size] += 1
            if call is not None:
                issue, give = peak[call]
                issue[size] = max(issue[size], out_issue[size])
                give[size] = max(give[size], out_give[size])
        elif kind == "dealloca-issue":
            size = size_of_ptr.get(fields["ptr"])
            if size is not None:
                out_issue[size] -= 1
        elif kind == "give":
            size = size_of_handle.get(fields["h"])
            if size is not None and out_give[size] > 0:
                out_give[size] -= 1
        elif kind == "destroy":
            size_of_ptr.pop(fields["ptr"], None)

    for call in calls:
        issue, give = peak[call]
        served = ", ".join(f"{n} {how}" for how, n in sorted(takes[call].items()))
        print(f"call {call}: {served}")
        print(f"  peak out, issue order: {sum(issue.values())} {dict(sorted(issue.items()))}")
        print(f"  peak out, given back:  {sum(give.values())} {dict(sorted(give.items()))}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
