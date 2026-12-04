"""Task 2: memory bandwidth / cache contention under weak scaling."""
import hashlib
import random
from array import array

from common import WORKERS, Log, calibrate, machine_seed, pool_trial

SWEEPS = 40
MASK = (1 << 64) - 1


def kernel(worker_id, m):
    """40 pseudo-random-stride read-modify-write sweeps over a private array('Q')."""
    rng = random.Random(int(machine_seed(worker_id), 16))
    buf = array("Q", bytes(8)) * m
    acc = rng.getrandbits(64)
    for _ in range(SWEEPS):
        # stride is a large random value, wrapped by subtraction
        stride = rng.randrange(m // 3, 2 * m // 3) | 1
        idx = rng.randrange(m)
        for _ in range(m):
            v = (buf[idx] ^ acc) + 0x9E3779B97F4A7C15 & MASK
            buf[idx] = v
            acc = v >> 7
            idx += stride
            if idx >= m:
                idx -= m
    return worker_id, hashlib.sha256(memoryview(buf)).hexdigest(), acc, 8 * m


def reduce(parts):
    state = repr(sorted(parts))
    return hashlib.sha256(state.encode()).hexdigest(), {
        "total_buffer_bytes": sum(r[3] for r in parts), "sweeps": SWEEPS}


def run(p, m1):
    return pool_trial(p, kernel, [(w, m1) for w in range(p)], reduce)


def main():
    log = Log("task2")
    m1 = calibrate(log, lambda m: run(1, m), 1_000_000, 150, 140, 162)
    for p in WORKERS:
        for trial in range(1, 3):
            log.write("trial", dict(run(p, m1), size=m1, W_ratio=p), trial=trial)


if __name__ == "__main__":
    main()
