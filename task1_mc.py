"""Task 1: calibration + embarrassingly parallel quasi-Monte Carlo path integral."""
import hashlib
import math
import random

from common import WORKERS, Log, calibrate, machine_seed, pool_trial

STEPS = 32
GOLDEN = (math.sqrt(5) - 1) / 2


def kernel(worker_id, n):
    """Feynman-Kac estimate of E[exp(-int V(x+B_t) dt)], V(x)=x^2/2.
    The start point follows a randomly shifted golden-ratio (Weyl) sequence."""
    rng = random.Random(int(machine_seed(worker_id), 16))
    gauss, exp = rng.gauss, math.exp
    shift, dt = rng.random(), 1.0 / STEPS
    sq = math.sqrt(dt)
    total = total2 = 0.0
    for i in range(n):
        x = 2.0 * ((shift + i * GOLDEN) % 1.0) - 1.0
        action = 0.0
        for _ in range(STEPS):
            x += sq * gauss(0.0, 1.0)
            action += 0.5 * x * x * dt
        w = exp(-action)
        total += w
        total2 += w * w
    return worker_id, n, total, total2


def reduce(parts):
    n = sum(r[1] for r in parts)
    mean = math.fsum(r[2] for r in parts) / n
    var = math.fsum(r[3] for r in parts) / n - mean * mean
    state = repr([(r[0], r[1], r[2].hex(), r[3].hex()) for r in sorted(parts)])
    return hashlib.sha256(state.encode()).hexdigest(), {
        "estimate": mean, "stderr": math.sqrt(max(var, 0) / n), "samples": n}


def run(p, n1):
    return pool_trial(p, kernel, [(w, n1) for w in range(p)], reduce)


def main():
    log = Log("task1")
    n1 = calibrate(log, lambda n: run(1, n), 100_000, 195, 180, 210)
    for p in WORKERS:
        for trial in range(1, 4):
            log.write("trial", dict(run(p, n1), size=n1, W_ratio=p), trial=trial)


if __name__ == "__main__":
    main()
