"""Minimum Vertex Cover: fast exact graph kernel.

Reads T undirected graphs (N <= 40) and prints, one per line, the
exact size of a minimum vertex cover.

Method: bounded search on the decision problem "is there a cover of
size <= k", tried from a matching lower bound upward. Branching
picks an uncovered edge (u, v): some cover contains u or v. Degree-1
vertices force their neighbour in, isolated vertices drop out, and a
greedy maximal matching bounds the remaining edges from below, which
prunes most of the tree on real instances. Adjacency is bitmasks, so
removing a vertex is one AND per neighbour.
"""

import sys
from os import environ, listdir, makedirs


def _matching_bound(adj, alive):
    """Greedy maximal matching size over alive vertices (lower bound)."""
    used = 0
    bound = 0
    rest = alive
    while rest:
        lsb = rest & -rest
        v = lsb.bit_length() - 1
        rest ^= lsb
        nbrs = adj[v] & alive & ~used & ~lsb
        if nbrs:
            u_lsb = nbrs & -nbrs
            used |= lsb | u_lsb
            bound += 1
            rest &= ~u_lsb
    return bound


def _coverable(adj, alive, k):
    """True if the alive induced subgraph has a vertex cover of size <= k."""
    # Kernelize: drop isolated vertices, force neighbours of leaves.
    while True:
        if k < 0:
            return False
        if not alive:
            return True
        rest = alive
        changed = False
        while rest:
            lsb = rest & -rest
            v = lsb.bit_length() - 1
            rest ^= lsb
            nbrs = adj[v] & alive
            if not nbrs:
                alive ^= lsb
                changed = True
            elif nbrs & (nbrs - 1) == 0:
                # Leaf: its only neighbour belongs to some minimum cover.
                alive &= ~nbrs
                k -= 1
                changed = True
                break
        if not changed:
            break
    if not alive:
        return True
    if k < 0 or _matching_bound(adj, alive) > k:
        return False
    # Branch on a highest-degree vertex v: v in the cover, or all of
    # its neighbours are.
    best_v, best_deg = -1, -1
    rest = alive
    while rest:
        lsb = rest & -rest
        v = lsb.bit_length() - 1
        rest ^= lsb
        deg = bin(adj[v] & alive).count("1")
        if deg > best_deg:
            best_v, best_deg = v, deg
    v = best_v
    if _coverable(adj, alive & ~(1 << v), k - 1):
        return True
    nbrs = adj[v] & alive
    return _coverable(adj, alive & ~nbrs & ~(1 << v), k - best_deg)


def min_cover_size(n, edges):
    adj = [0] * n
    for u, v in edges:
        if u != v:
            adj[u] |= 1 << v
            adj[v] |= 1 << u
    alive = (1 << n) - 1
    k = _matching_bound(adj, alive)
    while not _coverable(adj, alive, k):
        k += 1
    return k


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out = []
    for _ in range(nums[0]):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        edges = []
        for _ in range(m):
            edges.append((nums[pos], nums[pos + 1]))
            pos += 2
        out.append(str(min_cover_size(n, edges)))
    return "\n".join(out) + "\n"


def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [name for name in listdir(in_dir) if name.endswith(".in")]
    except OSError:
        names = []
    if names:
        makedirs(out_dir, exist_ok=True)
        for name in sorted(names):
            with open(in_dir + "/" + name, "rb") as f:
                data = f.read()
            with open(out_dir + "/" + name[:-3] + ".out", "w") as f:
                f.write(solve_batch(data))
    else:
        sys.stdout.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
