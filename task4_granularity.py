"""Task 4: heavy-tailed Mandelbrot items under three chunk sizes."""
import hashlib
import multiprocessing as mp
import os
from array import array

from common import Log, calibrate, machine_seed, since, snapshot, timed_trial

COLS, ROWS = 200, 200
M = COLS * ROWS
MAX_ITER = 1000
RE0, RE1, IM0, IM1 = -2.0, 0.6, -0.15, 1.25  # asymmetric about the real axis
_start = None


def item(args):
    """Escape-time sum of k sample points inside grid cell i."""
    i, k, jitter = args
    row, col = divmod(i, COLS)
    dx, dy = (RE1 - RE0) / COLS, (IM1 - IM0) / ROWS
    total = 0
    for s in range(k):
        cr = RE0 + dx * (col + (jitter + s * 0.6180339887498949) % 1.0)
        ci = IM0 + dy * (row + (jitter + s * 0.7548776662466927) % 1.0)
        x = y = 0.0
        n = 0
        while n < MAX_ITER:
            x2, y2 = x * x, y * y
            if x2 + y2 > 4.0:
                break
            y = 2.0 * x * y + ci
            x = x2 - y2 + cr
            n += 1
        total += n
    return total


def init(barrier):
    global _start, _barrier
    _barrier = barrier
    _start = snapshot()


def report(_):
    tele = since(_start)
    _barrier.wait()  # each of the p workers reports exactly once
    return tele


def run(p, k, chunksize):
    jitter = int(machine_seed()[:12], 16) / 16**12
    jobs = [(i, k, jitter) for i in range(M)]

    def body():
        if p == 1:
            before = snapshot()
            out = [item(j) for j in jobs]
            tele, pids = [since(before)], [os.getpid()]
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(p, initializer=init, initargs=(ctx.Barrier(p),)) as pool:
                pids = sorted(w.pid for w in pool._pool)
                out = pool.map(item, jobs, chunksize=chunksize)
                tele = pool.map(report, range(p), chunksize=1)
        sha = hashlib.sha256(array("q", out).tobytes()).hexdigest()
        return sha, pids, tele, {"M": M, "samples_per_item": k, "chunksize": chunksize,
                                 "total_iterations": sum(out)}

    return timed_trial(body)


def main():
    log = Log("task4")
    k = calibrate(log, lambda s: run(1, s, M), 20, 225, 242, 260)
    for trial in (1, 2, 3, 4):
        log.write(run(1, k, M), 1, "serial", trial)
    for p in (4, 8):
        for mode, size in (("static", M // p), ("medium", M // (8 * p)), ("fine", 1)):
            log.write(run(p, k, size), p, mode, 1)


if __name__ == "__main__":
    main()
