"""Single-source shortest path solver for make.fun's "Shortest Path Blitz" bounty.

Reads one case from /input/<id>.in (the only file in /input) and writes
one answer per query to /output/<id>.out. Standard input is closed and
standard output is not read, so files are used, not stdio.

Per distinct source, run Dijkstra (heapq, exact integers) once, stopping
as soon as every target asked from that source is settled. Queries are
grouped by (source, target), so repeated pairs cost nothing extra.

Exactness notes (from RULES.txt):
- weights are 0..10^12, path totals can pass 2^53 (up to ~10^16), so all
  arithmetic is exact Python int, never float; infinity is 1 << 62, far
  above any real path total (max ~ 25,000 * 10^12 = 2.5e16 < 2^62).
- parallel edges: kept as-is; Dijkstra handles them, since a heavier
  parallel edge can never improve a distance. (Keeping only the first
  or only the last parallel edge would be wrong; keeping all is exact.)
- zero-weight edges and cycles are kept; Dijkstra stays correct with
  non-negative weights, and a target's distance is final when popped.
- s == t answers 0; unreachable targets answer -1.
"""

import heapq
import os

INF = 1 << 62


def dijkstra(adj, dist, stamp, token, src, targets):
    """targets: dict target -> list of query indices asking (src, target).
    Returns dict target -> distance (or -1). Stops once every target is
    settled. dist/stamp are reused across sources via the token stamp,
    so no O(N) fresh array is allocated per source."""
    remaining = set(targets)
    answers = {}
    if src in remaining:
        answers[src] = 0
        remaining.discard(src)
    dist[src] = 0
    stamp[src] = token
    heap = [(0, src)]
    push = heapq.heappush
    pop = heapq.heappop
    while heap and remaining:
        d, u = pop(heap)
        if stamp[u] != token or d != dist[u]:
            continue
        if u in remaining:
            answers[u] = d
            remaining.discard(u)
            if not remaining:
                break
        for v, w in adj[u]:
            nd = d + w
            if stamp[v] != token:
                stamp[v] = token
                dist[v] = nd
                push(heap, (nd, v))
            elif nd < dist[v]:
                dist[v] = nd
                push(heap, (nd, v))
    for t in remaining:
        answers[t] = -1
    return answers


def solve_case(nums):
    pos = 0
    n = nums[pos]
    m = nums[pos + 1]
    q = nums[pos + 2]
    pos += 3

    # Build adjacency. Parallel edges are kept as-is: Dijkstra handles
    # them (a heavier parallel edge simply never improves a distance),
    # and the reference does the same; deduplicating first measured
    # slower on every stress case.
    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = nums[pos]
        v = nums[pos + 1]
        w = nums[pos + 2]
        pos += 3
        adj[u].append((v, w))

    # Group queries by source, then by target.
    by_source = {}
    for qi in range(q):
        s = nums[pos]
        t = nums[pos + 1]
        pos += 2
        by_source.setdefault(s, {}).setdefault(t, []).append(qi)

    answers = [""] * q
    dist = [0] * n
    stamp = [0] * n
    token = 0
    for src, targets in by_source.items():
        token += 1
        res = dijkstra(adj, dist, stamp, token, src, targets)
        for t, d in res.items():
            for qi in targets[t]:
                answers[qi] = str(d) if d >= 0 else "-1"
    return answers


def main():
    # In the server's Docker sandbox /input and /output are mounts.
    # Under grade-local --driver process they are stand-in directories
    # named by MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, so honour those
    # when set and fall back to the mounts otherwise.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    names.sort()
    in_name = names[0]
    case_id = in_name[:-3]
    with open(os.path.join(in_dir, in_name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    out_lines = solve_case(nums)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w") as fh:
        fh.write("\n".join(out_lines))
        if out_lines:
            fh.write("\n")


if __name__ == "__main__":
    main()
