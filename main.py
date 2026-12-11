"""Single-source shortest path solver for make.fun's "Shortest Path Blitz" bounty.

Reads one case from /input/<id>.in (the only file in /input) and writes
one answer per query to /output/<id>.out. Standard input is closed and
standard output is not read, so files are used, not stdio.

Strategy (exact integers throughout; weights 0..10^12, answers to ~10^16):
- Queries are grouped by (source, target), so repeated pairs cost nothing
  extra, and Dijkstra runs once per distinct source, stopping as soon as
  every target asked from that source is settled.
- Large weights: binary-heap Dijkstra with packed integer heap keys
  (dist << 15) | node -- node ids are < 25,000 < 2^15 by the rules, and
  a tuple-key fallback covers any larger graph. A bytearray marks the
  current source's targets; answers are read back from dist[] afterwards
  (unsettled targets still hold INF, i.e. unreachable -> -1).
- Small weights (max edge weight <= 64, e.g. the ties test with weights
  0, 1, 2 and shortcuts up to 64): bucket Dijkstra -- nodes are grouped
  by exact distance in a dict of lists and a small heap holds the
  nonempty bucket distances. Distinct distances are far fewer than
  nodes there, so heap operations drop sharply. (Measured: bucket loses
  to the heap on the road grid, weights 1..1000 plus highways, so the
  threshold stays low.) A target counts as settled only when its whole
  bucket has been processed, which is when its distance is final.
- Many sources over a large graph reuse one dist[] array, resetting only
  the touched entries, instead of allocating a fresh array per source.
- No edges at all: every answer is 0 (s == t) or -1, no search needed.

Parallel edges and zero-weight edges/cycles are kept as-is; Dijkstra
stays correct with non-negative weights, and a heavier parallel edge
simply never improves a distance.
"""

import gc
import heapq
import os

INF = 1 << 62


def heap_dijkstra(adj, dist, mark, src, rem, touched):
    """Packed-key heap Dijkstra. Caller guarantees node ids < 32768 and
    dist[src] == 0 with every other entry INF (or reset afterwards via
    touched). Stops when rem targets have been settled."""
    heap = [src]
    push = heapq.heappush
    pop = heapq.heappop
    if touched is None:
        while heap:
            key = pop(heap)
            u = key & 32767
            d = key >> 15
            if d != dist[u]:
                continue
            if mark[u]:
                rem -= 1
                if rem == 0:
                    return
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd << 15) | v)
    else:
        append = touched.append
        while heap:
            key = pop(heap)
            u = key & 32767
            d = key >> 15
            if d != dist[u]:
                continue
            if mark[u]:
                rem -= 1
                if rem == 0:
                    return
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    if dist[v] == INF:
                        append(v)
                    dist[v] = nd
                    push(heap, (nd << 15) | v)


def tuple_dijkstra(adj, dist, mark, src, rem, touched):
    """Fallback for node ids >= 32768 (outside the stated bounds)."""
    heap = [(0, src)]
    push = heapq.heappush
    pop = heapq.heappop
    while heap:
        d, u = pop(heap)
        if d != dist[u]:
            continue
        if mark[u]:
            rem -= 1
            if rem == 0:
                return
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                if touched is not None and dist[v] == INF:
                    touched.append(v)
                dist[v] = nd
                push(heap, (nd, v))


def bucket_dijkstra(adj, dist, mark, src, rem, touched):
    """Bucket Dijkstra for small integer weights: dict distance -> nodes,
    heap over nonempty bucket distances. Exact for any weights; used
    only when the maximum edge weight is small."""
    buckets = {0: [src]}
    bheap = [0]
    push = heapq.heappush
    pop = heapq.heappop
    get = buckets.get
    while bheap:
        d = pop(bheap)
        lst = buckets.pop(d, None)
        if lst is None:
            continue
        settled_targets = 0
        for u in lst:
            if dist[u] != d:
                continue
            if mark[u] == 1:
                mark[u] = 2
                settled_targets += 1
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    if touched is not None and dist[v] == INF:
                        touched.append(v)
                    dist[v] = nd
                    b = get(nd)
                    if b is None:
                        buckets[nd] = [v]
                        push(bheap, nd)
                    else:
                        b.append(v)
        rem -= settled_targets
        if rem == 0:
            return


def solve_case(nums):
    n = nums[0]
    m = nums[1]
    q = nums[2]
    e = 3 + 3 * m

    if m == 0:
        return ["0" if s == t else "-1"
                for s, t in zip(nums[e::2], nums[e + 1::2])]

    us = nums[3:e:3]
    vs = nums[4:e:3]
    ws = nums[5:e:3]
    small_weights = max(ws) <= 64

    adj = [[] for _ in range(n)]
    for u, edge in zip(us, zip(vs, ws)):
        adj[u].append(edge)

    # Group queries by source, then by target. With very many queries
    # (the repeated-pairs test: 50,000 queries over 25 pairs) it is
    # cheaper to pack each pair into one int, deduplicate with a set,
    # and answer through a cache dict than to build index lists.
    keys = None
    cache = None
    by_source = {}
    if q >= 30000 and n < 32768:
        keys = [(s << 15) | t
                for s, t in zip(nums[e::2], nums[e + 1::2])]
        cache = {}
        for key in set(keys):
            s = key >> 15
            d = by_source.get(s)
            if d is None:
                by_source[s] = {key & 32767: None}
            else:
                d[key & 32767] = None
    else:
        for qi, (s, t) in enumerate(zip(nums[e::2], nums[e + 1::2])):
            d = by_source.get(s)
            if d is None:
                by_source[s] = {t: [qi]}
            else:
                idxs = d.get(t)
                if idxs is None:
                    d[t] = [qi]
                else:
                    idxs.append(qi)

    answers = [""] * q
    mark = bytearray(n)
    # Reuse one dist array (resetting touched entries) when there are
    # many sources; a fresh array per source is cheaper otherwise.
    shared = len(by_source) * n > 262144
    dist = [INF] * n if shared else None
    if small_weights:
        search = bucket_dijkstra
    elif n < 32768:
        search = heap_dijkstra
    else:
        search = tuple_dijkstra

    for src, targets in by_source.items():
        if len(targets) == 1 and src in targets:
            if cache is not None:
                cache[(src << 15) | src] = "0"
            else:
                for qi in targets[src]:
                    answers[qi] = "0"
            continue
        for t in targets:
            mark[t] = 1
        if shared:
            touched = [src]
        else:
            dist = [INF] * n
            touched = None
        dist[src] = 0
        search(adj, dist, mark, src, len(targets), touched)
        if cache is not None:
            base = src << 15
            for t in targets:
                mark[t] = 0
                d = dist[t]
                cache[base | t] = "-1" if d == INF else str(d)
        else:
            for t, idxs in targets.items():
                mark[t] = 0
                d = dist[t]
                a = "-1" if d == INF else str(d)
                for qi in idxs:
                    answers[qi] = a
        if shared:
            for v in touched:
                dist[v] = INF
    if cache is not None:
        return list(map(cache.get, keys))
    return answers


def main():
    # The solver allocates many short-lived tuples/lists and creates no
    # reference cycles that matter; cyclic GC only adds pauses.
    gc.disable()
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
