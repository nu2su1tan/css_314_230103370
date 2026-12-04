"""Grid and update rule shared by Task 2 (IPC) and Task 3 (SharedMemory)."""
import random

from common import machine_seed

STEPS = 500
BLOCK = 1 << 16


def initial_grid(n):
    return bytearray(random.Random(int(machine_seed(), 16)).randbytes(n))


def relax(src, dst, lo, hi):
    """Write cells [lo, hi) into dst[0:hi-lo]; src must be readable on [lo-1, hi+1)."""
    for a in range(lo, hi, BLOCK):
        b = min(a + BLOCK, hi)
        w = src[a - 1:b + 1]
        dst[a - lo:b - lo] = bytes([(l + c + c + r + (c & 1) * 2) >> 2
                                    for l, c, r in zip(w, w[1:], w[2:])])


def bounds(n, p):
    """Slices of the interior cells 1..n-2 (the two end cells stay fixed)."""
    return [(1 + (n - 2) * w // p, 1 + (n - 2) * (w + 1) // p) for w in range(p)]
