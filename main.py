"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles and writes the solved grids.
In grading the batch is the single file in the input directory
(MAKEFUN_INPUT_DIR, default /input) and the answer goes to the matching
.out file in the output directory (MAKEFUN_OUTPUT_DIR, default /output).
Run by hand with no input file, it reads stdin and prints to stdout.

Method: bitmask domains per cell, queue-driven propagation of
  - row/column peer elimination for assigned cells,
  - inequality bounds (a < b caps a below b's maximum and floors b
    above a's minimum, so bounds travel through empty cells),
  - hidden singles in every row and column,
then MRV backtracking on the smallest remaining domain.
Standard library only, fully deterministic.
"""

import os
import sys

# LT[v]: bits for values strictly below v.  GT[v]: bits strictly above v.
LT = [(1 << v) - 2 if v > 1 else 0 for v in range(10)]
GT = [0x3FE ^ ((1 << (v + 1)) - 2) if v < 9 else 0 for v in range(10)]


def solve_one(n, givens, less, greater):
    """givens: list of n*n ints (0 = empty). less[i]: cells that must be
    greater than i; greater[i]: cells that must be smaller than i.
    Returns the solved list of n*n ints."""
    m = n * n
    full = (1 << (n + 1)) - 2

    # Longest inequality chains bound each cell before search starts:
    # a cell with a chain of p smaller cells below it is at least p+1,
    # and with q greater cells above it at most n-q.
    lo = [1] * m
    hi = [n] * m
    for _ in range(n):
        changed = False
        for i in range(m):
            li = lo[i] + 1
            for j in less[i]:
                if lo[j] < li:
                    lo[j] = li
                    changed = True
            hj = hi[i] - 1
            for j in greater[i]:
                if hi[j] > hj:
                    hi[j] = hj
                    changed = True
        if not changed:
            break

    dom = [0] * m
    for i in range(m):
        g = givens[i]
        if g:
            dom[i] = 1 << g
        else:
            dom[i] = full & ~((1 << lo[i]) - 2) & ((1 << (hi[i] + 1)) - 2)

    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + cc for cc in range(n) if cc != c]
            ps += [rr * n + c for rr in range(n) if rr != r]
            peers.append(ps)
    units = [[r * n + c for c in range(n)] for r in range(n)]
    units += [[r * n + c for r in range(n)] for c in range(n)]
    degree = [len(less[i]) + len(greater[i]) for i in range(m)]

    def propagate(dom, stack):
        """Shrink domains until fixpoint. Returns False on contradiction."""
        while True:
            while stack:
                i = stack.pop()
                di = dom[i]
                if not di:
                    return False
                if di & (di - 1) == 0:
                    for p in peers[i]:
                        if dom[p] & di:
                            dom[p] &= ~di
                            if not dom[p]:
                                return False
                            stack.append(p)
                cap = LT[di.bit_length() - 1]
                for j in greater[i]:
                    nd = dom[j] & cap
                    if nd != dom[j]:
                        if not nd:
                            return False
                        dom[j] = nd
                        stack.append(j)
                floor = GT[(di & -di).bit_length() - 1]
                for j in less[i]:
                    nd = dom[j] & floor
                    if nd != dom[j]:
                        if not nd:
                            return False
                        dom[j] = nd
                        stack.append(j)
            # Hidden singles: a value that fits in one cell of a row or
            # column must go there.
            progressed = False
            for unit in units:
                once = 0
                twice = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                if once != full:
                    return False
                singles = once & ~twice
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for i in unit:
                        if dom[i] & bit:
                            if dom[i] != bit:
                                dom[i] = bit
                                stack.append(i)
                                progressed = True
                            break
            if not progressed:
                return True

    def search(dom):
        # MRV: smallest domain > 1, ties broken by inequality degree.
        best = -1
        best_key = 1 << 30
        for i in range(m):
            d = dom[i]
            if d & (d - 1):
                key = d.bit_count() * 32 - degree[i]
                if key < best_key:
                    best_key = key
                    best = i
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            nd = dom[:]
            nd[best] = bit
            if propagate(nd, [best]):
                got = search(nd)
                if got is not None:
                    return got
        return None

    if not propagate(dom, list(range(m))):
        return None
    solved = search(dom)
    return [d.bit_length() - 1 for d in solved]


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out_lines = []
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        m = n * n
        givens = nums[pos:pos + m]
        pos += m
        less = [[] for _ in range(m)]
        greater = [[] for _ in range(m)]
        for _ in range(k):
            a = nums[pos] * n + nums[pos + 1]
            b = nums[pos + 2] * n + nums[pos + 3]
            pos += 4
            less[a].append(b)
            greater[b].append(a)
        grid = solve_one(n, givens, less, greater)
        for r in range(n):
            out_lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            answer = solve_batch(data)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write(answer)
    else:
        data = sys.stdin.buffer.read()
        if data.strip():
            sys.stdout.write(solve_batch(data))


if __name__ == "__main__":
    main()
