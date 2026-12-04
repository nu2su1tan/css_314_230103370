"""Task 1: GIL-bound threads vs. isolated processes, Karp-Flatt analysis."""
import hashlib
import multiprocessing as mp
import os
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from common import Log, calibrate, machine_seed, since, snapshot, timed_trial

SEGMENT = 4000
SMALL_PRIMES = [q for q in range(3, 1000, 2) if all(q % d for d in range(3, int(q ** .5) + 1, 2))]


def unit(seed, i):
    """Proof-of-work chain + modular exponentiation + prime-gap sieve of one segment."""
    d = seed + i.to_bytes(8, "big")
    for _ in range(64):
        d = hashlib.sha256(d).digest()
    x = int.from_bytes(d, "big")
    mod = (1 << 255) - 19
    for _ in range(4):
        x = pow(x | 3, 65537 + (x & 0xFFFF), mod)
    start = (10**6 + (x % 10**6)) | 1  # odd start; flags[j] represents start + 2j
    flags = bytearray([1]) * SEGMENT
    for q in SMALL_PRIMES + list(range(1001, 1500, 2)):
        first = (-start * ((q + 1) // 2)) % q
        flags[first::q] = bytes(len(range(first, SEGMENT, q)))
    gap = last = 0
    for j in range(SEGMENT):
        if flags[j]:
            if last:
                gap = max(gap, 2 * (j - last))
            last = j
    return (x ^ int.from_bytes(d, "big")) & ((1 << 64) - 1), gap


def chunk(args):
    seed, lo, hi, thread = args
    before, cpu = snapshot(), __import__("time").thread_time_ns()
    total = xor = gap = 0
    for i in range(lo, hi):
        v, g = unit(seed, i)
        total = (total + v) & ((1 << 64) - 1)
        xor ^= v
        gap = max(gap, g)
    tele = since(before)
    tele["thread_time_ns"] = __import__("time").thread_time_ns() - cpu
    tele["native_thread_id"] = threading.get_native_id()
    return total, xor, gap, tele


def run(mode, p, n):
    seed = bytes.fromhex(machine_seed())
    jobs = [(seed, n * w // p, n * (w + 1) // p, mode == "thread") for w in range(p)]

    def body():
        if mode == "serial":
            parts = [chunk(jobs[0])]
        elif mode == "thread":
            with ThreadPoolExecutor(p) as ex:
                parts = list(ex.map(chunk, jobs))
        else:
            with ProcessPoolExecutor(p, mp_context=mp.get_context("spawn")) as ex:
                parts = list(ex.map(chunk, jobs))
        state = (sum(r[0] for r in parts) & ((1 << 64) - 1), 0, max(r[2] for r in parts))
        xor = 0
        for r in parts:
            xor ^= r[1]
        sha = hashlib.sha256(repr((n, state[0], xor, state[2])).encode()).hexdigest()
        tele = [r[3] for r in parts]
        return sha, sorted({t["pid"] for t in tele}), tele, {"N": n}

    return timed_trial(body)


def main():
    log = Log("task1")
    n = calibrate(log, lambda k: run("serial", 1, k), 20_000, 720, 790, 900)
    sub = max(8, n // 4)
    print(f"Full N={n}. Apple M2 has 4 performance + 4 efficiency cores, so sweeps use N/4={sub} "
          f"with a p=1 baseline measured on the same N/4.", flush=True)
    for trial in (1, 2, 3):
        log.write(run("serial", 1, sub), 1, "serial", trial, workload="N/4")
    for mode in ("thread", "process"):
        for p in (2, 4, 8):
            for trial in (1, 2, 3):
                log.write(run(mode, p, sub), p, mode, trial, workload="N/4")


if __name__ == "__main__":
    main()
