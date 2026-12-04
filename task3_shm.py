"""Task 3: same stencil, double-buffered SharedMemory + Barrier(p)."""
import hashlib
import json
import multiprocessing as mp
import os
import time
from multiprocessing import shared_memory

from common import LOGDIR, Log, since, snapshot, timed_trial
from stencil import STEPS, bounds, initial_grid, relax


def worker(names, lo, hi, barrier, queue):
    blocks = [shared_memory.SharedMemory(name=x) for x in names]
    views = [b.buf for b in blocks]
    before = snapshot()
    waited = 0
    for step in range(STEPS):
        src, dst = views[step % 2], views[1 - step % 2]
        target = dst[lo:hi]
        relax(src, target, lo, hi)
        target.release()
        t = time.perf_counter_ns()
        barrier.wait()
        waited += time.perf_counter_ns() - t
    tele = since(before)
    tele["barrier_wait_ns"] = waited
    queue.put(tele)
    del src, dst, views
    for b in blocks:
        b.close()


def run(p, n):
    def body():
        grid = initial_grid(n)
        blocks = [shared_memory.SharedMemory(create=True, size=n) for _ in range(2)]
        try:
            for b in blocks:
                b.buf[:n] = grid
            ctx = mp.get_context("spawn")
            barrier, queue = ctx.Barrier(p), ctx.Queue()
            procs = [ctx.Process(target=worker,
                                 args=([b.name for b in blocks], lo, hi, barrier, queue))
                     for lo, hi in bounds(n, p)]
            for pr in procs:
                pr.start()
            tele = [queue.get() for _ in procs]
            for pr in procs:
                pr.join()
            sha = hashlib.sha256(blocks[STEPS % 2].buf[:n]).hexdigest()
        finally:
            for b in blocks:
                b.close()
                b.unlink()
        return sha, sorted(pr.pid for pr in procs), tele, {"N": n, "steps": STEPS}

    return timed_trial(body)


def main():
    with open(os.path.join(LOGDIR, "task2.jsonl")) as fh:
        ipc = [json.loads(x) for x in fh]
    ipc = [r for r in ipc if r["kind"] == "trial"]
    n = ipc[0]["N"]
    log = Log("task3")
    for p in (1, 2, 4, 8):
        for trial in (1, 2, 3):
            rec = log.write(run(p, n), p, "shm", trial)
            if rec["sha256"] != ipc[0]["sha256"]:
                raise SystemExit("SharedMemory grid differs from Task 2 grid")
    print("\nKarp-Flatt comparison (mean over trials)\n p |  e IPC (task2) |  e SHM (task3)")
    with open(log.path) as fh:
        shm = [json.loads(x) for x in fh]
    for p in (2, 4, 8):
        a, b = ([r["e"] for r in rows if r["p"] == p] for rows in (ipc, shm))
        print(f" {p} | {sum(a) / len(a):14.4f} | {sum(b) / len(b):14.4f}")


if __name__ == "__main__":
    main()
