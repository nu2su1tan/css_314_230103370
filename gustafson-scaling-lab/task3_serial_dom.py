"""Task 3: parallel candidate extraction + centralized serial merge/sort."""
import hashlib
import heapq

from common import SMOKE, WORKERS, Log, calibrate, machine_seed, pool_trial

# K1 is fixed (it sizes the serial phase); the per-record hash cost is calibrated.
K1 = max(1000, int(600_000 * SMOKE))


def kernel(worker_id, rounds):
    sha = hashlib.sha256
    seed = bytes.fromhex(machine_seed(worker_id))
    out = []
    for i in range(K1):
        d = seed + i.to_bytes(8, "big")
        for _ in range(rounds):
            d = sha(d).digest()
        if d[31] & 3:  # local filter: keep ~75 %
            out.append((int.from_bytes(d[:3], "big"),
                        int.from_bytes(d[3:11], "big"), worker_id, i))
    out.sort()
    return out


def reduce(lists):
    """Single-threaded deduplication, cross-correlation and merge-sort."""
    seen = {}
    for lst in lists:
        for rec in lst:
            seen.setdefault((rec[0], rec[1]), rec)
    buckets = {}
    for rec in seen.values():
        buckets.setdefault(rec[0], []).append(rec[2])
    collisions = cross = 0
    for owners in buckets.values():
        n = len(owners)
        if n > 1:
            collisions += n * (n - 1) // 2
            same = {}
            for w in owners:
                same[w] = same.get(w, 0) + 1
            cross += (n * n - sum(c * c for c in same.values())) // 2
    h = hashlib.sha256()
    total = 0
    prev = None
    for rec in heapq.merge(*lists):
        if rec[:2] != prev:
            h.update(b"%d:%d:%d:%d;" % rec)
            total += 1
            prev = rec[:2]
    h.update(b"%d:%d" % (collisions, cross))
    return h.hexdigest(), {"candidates_generated": K1 * len(lists),
                           "candidates_collected": sum(map(len, lists)),
                           "unique": total, "prefix_collisions": collisions,
                           "cross_worker_collisions": cross, "K1": K1}


def run(p, rounds):
    return pool_trial(p, kernel, [(w, rounds) for w in range(p)], reduce)


def main():
    log = Log("task3")
    rounds = calibrate(log, lambda r: run(1, r), 40, 150, 140, 162)
    for p in WORKERS:
        for trial in range(1, 3):
            log.write("trial", dict(run(p, rounds), size=rounds, W_ratio=p), trial=trial)


if __name__ == "__main__":
    main()
