"""Task 2: 500-step stencil, slices and ghost cells pickled through Pool.map."""
import hashlib
import multiprocessing as mp

from common import Log, calibrate, since, snapshot, timed_trial
from stencil import STEPS, bounds, initial_grid, relax


def step_slice(piece):
    before = snapshot()
    out = bytearray(len(piece) - 2)
    relax(piece, out, 1, len(piece) - 1)
    return out, since(before)


def run(p, n):
    def body():
        grid = initial_grid(n)
        parts = bounds(n, p)
        tele = {}
        with mp.get_context("spawn").Pool(p) as pool:
            pids = sorted(w.pid for w in pool._pool)
            for _ in range(STEPS):
                results = pool.map(step_slice, [grid[lo - 1:hi + 1] for lo, hi in parts], chunksize=1)
                for (lo, hi), (out, t) in zip(parts, results):
                    grid[lo:hi] = out
                    acc = tele.setdefault(t["pid"], dict.fromkeys(t, 0))
                    for k, v in t.items():
                        acc[k] = v if k in ("pid", "ru_maxrss") else acc[k] + v
        sha = hashlib.sha256(grid).hexdigest()
        return sha, pids, list(tele.values()), {"N": n, "steps": STEPS,
                "approx_bytes_exchanged": STEPS * (2 * (n - 2) + 2 * p)}

    return timed_trial(body)


def main():
    log = Log("task2")
    n = calibrate(log, lambda k: run(1, k), 200_000, 280, 300, 325)
    for p in (1, 2, 4, 8):
        for trial in (1, 2, 3):
            log.write(run(p, n), p, "ipc", trial)


if __name__ == "__main__":
    main()
