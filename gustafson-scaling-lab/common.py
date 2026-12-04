"""Shared telemetry helpers (Python standard library only)."""
import datetime
import getpass
import hashlib
import json
import multiprocessing as mp
import os
import platform
import resource
import time
from concurrent.futures import ProcessPoolExecutor

WORKERS = (1, 2, 4, 8)
# GLAB_SMOKE < 1 shrinks every calibration target (quick self-test only).
SMOKE = float(os.environ.get("GLAB_SMOKE", "1"))
LOGDIR = os.environ.get("GLAB_LOGDIR", "logs")
_barrier = None


def machine_seed(worker_id):
    try:
        login = os.getlogin()
    except OSError:
        login = getpass.getuser()
    return hashlib.sha256(
        f"{os.uname().nodename}:{login}:{worker_id}".encode()).hexdigest()


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def usage(who=resource.RUSAGE_SELF):
    r = resource.getrusage(who)
    return {"ru_utime": r.ru_utime, "ru_stime": r.ru_stime,
            "ru_maxrss": r.ru_maxrss,  # bytes on macOS, KiB on Linux
            "ru_nvcsw": r.ru_nvcsw, "ru_nivcsw": r.ru_nivcsw}


def usage_delta(before):
    after = usage()
    return {k: (after[k] if k == "ru_maxrss" else after[k] - before[k]) for k in after}


def measured(fn, *args):
    """Run fn in a worker and attach that worker's kernel counters."""
    before, t0 = usage(), time.perf_counter_ns()
    result = fn(*args)
    tele = {"pid": os.getpid(), "wall_ns": time.perf_counter_ns() - t0}
    tele.update(usage_delta(before))
    return result, tele


def _init(barrier):
    global _barrier
    _barrier = barrier


def _ready(_):
    _barrier.wait()  # forces all p workers to exist before setup ends
    return os.getpid()


def pool_trial(p, fn, argslist, reducer):
    """One trial: setup (spawn p workers) / parallel / reduce."""
    parent0, children0 = usage(), usage(resource.RUSAGE_CHILDREN)
    started = now_utc()
    t0 = time.perf_counter_ns()
    ctx = mp.get_context("spawn")
    ex = ProcessPoolExecutor(max_workers=p, mp_context=ctx,
                             initializer=_init, initargs=(ctx.Barrier(p),))
    pids = list(ex.map(_ready, range(p)))
    t1 = time.perf_counter_ns()
    futures = [ex.submit(measured, fn, *a) for a in argslist]
    outputs = [f.result() for f in futures]
    t2 = time.perf_counter_ns()
    digest, extra = reducer([o[0] for o in outputs])
    t3 = time.perf_counter_ns()
    ex.shutdown()
    t4 = time.perf_counter_ns()
    return record(p, started, (t0, t1, t2, t3, t4), pids,
                  [o[1] for o in outputs], digest, parent0, children0, extra)


def record(p, started, marks, pids, workers, digest, parent0, children0, extra):
    t0, t1, t2, t3, t4 = marks
    setup, par, red = (t1 - t0) / 1e9, (t2 - t1) / 1e9, (t3 - t2) / 1e9
    tp = (t3 - t0) / 1e9
    children1 = usage(resource.RUSAGE_CHILDREN)
    rec = {"p": p, "started_utc": started, "finished_utc": now_utc(),
           "parent_pid": os.getpid(), "worker_pids": pids,
           "t0_perf_ns": t0, "t_end_perf_ns": t3,
           "T_setup": setup, "T_parallel": par, "T_reduce": red,
           "T_shutdown": (t4 - t3) / 1e9, "T_p": tp,
           "alpha_p": (setup + red) / tp,
           "parent_rusage": usage_delta(parent0),
           "children_rusage": {k: (children1[k] if k == "ru_maxrss"
                                   else children1[k] - children0[k]) for k in children1},
           "workers": workers, "sha256": digest,
           "host": {"machine": platform.machine(), "system": platform.release(),
                    "python": platform.python_version(), "cpus": os.cpu_count()}}
    rec.update(extra)
    return rec


class Log:
    def __init__(self, task):
        os.makedirs(LOGDIR, exist_ok=True)
        self.task = task
        self.path = os.path.join(LOGDIR, f"{task}.jsonl")
        open(self.path, "w").close()
        self.base = {}

    def write(self, kind, rec, mode="default", trial=0):
        rec = dict(rec, task=self.task, kind=kind, mode=mode, trial=trial)
        if kind == "trial":
            p = rec["p"]
            if p == 1:
                self.base.setdefault(mode, []).append(rec["T_p"])
            t1 = sum(self.base[mode]) / len(self.base[mode])
            rec["T_1_baseline"] = t1
            rec["E_weak"] = t1 / rec["T_p"]
            rec["S_scaled"] = p - rec["alpha_p"] * (p - 1)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        print(f"[{now_utc()}] {self.task} {kind:11s} {mode:7s} p={rec['p']} trial={trial} "
              f"T_p={rec['T_p']:.2f}s alpha={rec['alpha_p']:.5f} "
              f"E_weak={rec.get('E_weak', 1.0):.3f}", flush=True)
        return rec


def calibrate(log, run, size, target, lo, hi, mode="default"):
    """Find a base workload whose p=1 wall time lands in [lo, hi] seconds."""
    target, lo, hi = target * SMOKE, lo * SMOKE, hi * SMOKE
    probe = max(1, size)
    rec = run(probe)
    log.write("calibration", dict(rec, size=probe), mode)
    for _ in range(6):
        probe = max(1, int(probe * target / rec["T_parallel"]))
        rec = run(probe)
        log.write("calibration", dict(rec, size=probe), mode)
        if lo <= rec["T_p"] <= hi:
            return probe
    raise SystemExit("calibration did not converge")
