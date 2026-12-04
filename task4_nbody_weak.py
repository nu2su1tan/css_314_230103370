"""Task 4: iso-work N-body, N(p)=round(sqrt(p)*N1): Pool.map IPC vs SharedMemory."""
import hashlib
import math
import multiprocessing as mp
import os
import pickle
import random
import resource
import time
from array import array
from multiprocessing import shared_memory

from common import SMOKE, WORKERS, Log, machine_seed, measured, now_utc, record, usage

STEPS = 25
DT = 1e-3
EPS2 = 1e-2


def initial_state(n):
    rng = random.Random(int(machine_seed("nbody"), 16))
    pos = [array("d", (rng.uniform(-1, 1) for _ in range(n))) for _ in range(3)]
    mass = array("d", (rng.uniform(0.5, 1.5) / n for _ in range(n)))
    vel = [array("d", bytes(8 * n)) for _ in range(3)]
    return pos, vel, mass


def advance(x, y, z, m, lo, hi, vx, vy, vz):
    """All-pairs forces on particles [lo, hi) against all N; one Euler step."""
    sqrt = math.sqrt
    nx, ny, nz = array("d"), array("d"), array("d")
    for k, i in enumerate(range(lo, hi)):
        xi, yi, zi = x[i], y[i], z[i]
        ax = ay = az = 0.0
        for xj, yj, zj, mj in zip(x, y, z, m):
            dx, dy, dz = xj - xi, yj - yi, zj - zi
            r2 = dx * dx + dy * dy + dz * dz + EPS2
            f = mj / (r2 * sqrt(r2))
            ax += f * dx
            ay += f * dy
            az += f * dz
        vx[k] += DT * ax
        vy[k] += DT * ay
        vz[k] += DT * az
        nx.append(xi + DT * vx[k])
        ny.append(yi + DT * vy[k])
        nz.append(zi + DT * vz[k])
    return nx, ny, nz


def bounds(n, p):
    return [(n * w // p, n * (w + 1) // p) for w in range(p)]


def digest(pos, vel):
    h = hashlib.sha256()
    for a in list(pos) + list(vel):
        h.update(a.tobytes())
    return h.hexdigest()


# ---------- (a) serialize full state through Pool.map every timestep ----------
def ipc_step(args):
    def work():
        x, y, z, m, lo, hi, vx, vy, vz = args
        return advance(x, y, z, m, lo, hi, vx, vy, vz), (vx, vy, vz)
    return measured(work)


def merge_tele(total, t):
    if total is None:
        return dict(t)
    for k, v in t.items():
        if k == "ru_maxrss":
            total[k] = max(total[k], v)
        elif k != "pid":
            total[k] += v
    return total


def run_ipc(p, n1):
    n = int(round(math.sqrt(p) * n1))
    parent0, children0 = usage(), usage(resource.RUSAGE_CHILDREN)
    started = now_utc()
    t0 = time.perf_counter_ns()
    pos, vel, mass = initial_state(n)
    pool = mp.get_context("spawn").Pool(p)
    pids = sorted(proc.pid for proc in pool._pool)
    pool.map(abs, range(p), chunksize=1)
    t1 = time.perf_counter_ns()
    tele, bytes_sent = {}, 0
    for step in range(STEPS):
        jobs = [(pos[0], pos[1], pos[2], mass, lo, hi,
                 vel[0][lo:hi], vel[1][lo:hi], vel[2][lo:hi]) for lo, hi in bounds(n, p)]
        if step == 0:
            bytes_sent = STEPS * sum(len(pickle.dumps(j, -1)) for j in jobs)
        results = pool.map(ipc_step, jobs, chunksize=1)
        pos = [array("d") for _ in range(3)]
        vel = [array("d") for _ in range(3)]
        for (new_pos, new_vel), t in results:
            for d in range(3):
                pos[d].extend(new_pos[d])
                vel[d].extend(new_vel[d])
            tele[t["pid"]] = merge_tele(tele.get(t["pid"]), t)
    t2 = time.perf_counter_ns()
    sha = digest(pos, vel)
    t3 = time.perf_counter_ns()
    pool.close()
    pool.join()
    t4 = time.perf_counter_ns()
    return record(p, started, (t0, t1, t2, t3, t4), pids, list(tele.values()), sha,
                  parent0, children0, {"N": n, "steps": STEPS, "approx_ipc_bytes_sent": bytes_sent})


# ---------- (b) SharedMemory double buffer synchronised by Barrier(p) ----------
def shm_worker(name, n, lo, hi, barrier, start, queue):
    shm = shared_memory.SharedMemory(name=name)
    view = shm.buf.cast("d")
    # layout: pos buffer 0 (x,y,z), pos buffer 1 (x,y,z), mass, final velocity (x,y,z)
    seg = [view[k * n:(k + 1) * n] for k in range(10)]

    def work():
        v = [array("d", bytes(8 * (hi - lo))) for _ in range(3)]
        for step in range(STEPS):
            src = 3 * (step % 2)
            dst = 3 - src
            new = advance(seg[src], seg[src + 1], seg[src + 2], seg[6], lo, hi, *v)
            for d in range(3):
                seg[dst + d][lo:hi] = new[d]
            barrier.wait()
        for d in range(3):
            seg[7 + d][lo:hi] = v[d]

    queue.put(("ready", os.getpid()))
    start.wait()
    _, tele = measured(work)
    queue.put(("done", tele))
    for s in seg:
        s.release()
    view.release()
    shm.close()


def run_shm(p, n1):
    n = int(round(math.sqrt(p) * n1))
    parent0, children0 = usage(), usage(resource.RUSAGE_CHILDREN)
    started = now_utc()
    t0 = time.perf_counter_ns()
    pos, vel, mass = initial_state(n)
    ctx = mp.get_context("spawn")
    shm = shared_memory.SharedMemory(create=True, size=8 * 10 * n)
    try:
        view = shm.buf.cast("d")
        for d in range(3):
            view[d * n:(d + 1) * n] = pos[d]
        view[6 * n:7 * n] = mass
        barrier, start, queue = ctx.Barrier(p), ctx.Event(), ctx.Queue()
        procs = [ctx.Process(target=shm_worker, args=(shm.name, n, lo, hi, barrier, start, queue))
                 for lo, hi in bounds(n, p)]
        for pr in procs:
            pr.start()
        pids = sorted(queue.get(timeout=120)[1] for _ in procs)
        t1 = time.perf_counter_ns()
        start.set()
        tele = [queue.get()[1] for _ in procs]
        t2 = time.perf_counter_ns()
        final = 3 * (STEPS % 2)
        out = [array("d", view[k * n:(k + 1) * n].tobytes())
               for k in (final, final + 1, final + 2, 7, 8, 9)]
        sha = digest(out[:3], out[3:])
        t3 = time.perf_counter_ns()
        for pr in procs:
            pr.join()
        t4 = time.perf_counter_ns()
        view.release()
    finally:
        shm.close()
        shm.unlink()
    return record(p, started, (t0, t1, t2, t3, t4), pids, tele, sha,
                  parent0, children0, {"N": n, "steps": STEPS, "shared_bytes": 8 * 10 * n})


def main():
    log = Log("task4")
    n1 = calibrate_n(log)
    for p in WORKERS:
        for mode, fn in (("ipc", run_ipc), ("shm", run_shm)):
            log.write("trial", dict(fn(p, n1), size=n1, W_ratio=p), mode, 1)


def calibrate_n(log):
    """Work grows as N^2, so rescale N by the square root of the time ratio."""
    target = 160 * SMOKE
    n = 1000
    for _ in range(7):
        rec = run_shm(1, n)
        log.write("calibration", dict(rec, size=n), "shm")
        if 150 * SMOKE <= rec["T_p"] <= 175 * SMOKE:
            return n
        n = max(16, int(n * math.sqrt(target / rec["T_parallel"])))
    raise SystemExit("calibration did not converge")


if __name__ == "__main__":
    main()
