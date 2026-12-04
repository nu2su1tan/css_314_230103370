"""Shared telemetry and Karp-Flatt helpers (Python standard library only)."""
import datetime
import getpass
import hashlib
import json
import os
import resource
import time

# GLAB_SMOKE < 1 shrinks calibration targets for a quick self-test.
SMOKE = float(os.environ.get("GLAB_SMOKE", "1"))
LOGDIR = os.environ.get("GLAB_LOGDIR", "logs")


def machine_seed():
    try:
        login = os.getlogin()
    except OSError:
        login = getpass.getuser()
    return hashlib.sha256(f"{os.uname().nodename}:{login}".encode()).hexdigest()


def snapshot():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"perf_ns": time.perf_counter_ns(), "process_ns": time.process_time_ns(),
            "ru_utime": r.ru_utime, "ru_stime": r.ru_stime, "ru_maxrss": r.ru_maxrss,
            "ru_nvcsw": r.ru_nvcsw, "ru_nivcsw": r.ru_nivcsw}


def since(before):
    now = snapshot()
    out = {k: (now[k] if k == "ru_maxrss" else now[k] - before[k]) for k in now}
    out["pid"] = os.getpid()
    return out


def timed_trial(body):
    """body() -> (sha256, worker_pids, worker_telemetry, extra)."""
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    before = snapshot()
    sha, pids, workers, extra = body()
    parent = since(before)
    rec = {"started_utc": started,
           "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "parent_pid": os.getpid(), "worker_pids": pids,
           "t0_perf_ns": before["perf_ns"], "t_end_perf_ns": before["perf_ns"] + parent["perf_ns"],
           "T_p": parent["perf_ns"] / 1e9, "process_time_ns": parent["process_ns"],
           "parent_rusage": parent, "workers": workers, "sha256": sha,
           "cpus": os.cpu_count()}
    rec.update(extra)
    return rec


def karp_flatt(t1, tp, p):
    s = t1 / tp
    return s, s / p, (None if p == 1 else (1 / s - 1 / p) / (1 - 1 / p))


class Log:
    def __init__(self, task):
        os.makedirs(LOGDIR, exist_ok=True)
        self.task = task
        self.path = os.path.join(LOGDIR, task + ".jsonl")
        open(self.path, "w").close()
        self.base = {}

    def write(self, rec, p, mode, trial, kind="trial", workload="main"):
        rec = dict(rec, task=self.task, kind=kind, mode=mode, p=p, trial=trial, workload=workload)
        line = f"{self.task} {kind:11s} {mode:8s} p={p} trial={trial} T_p={rec['T_p']:.2f}s"
        if kind == "trial":
            if p == 1:
                self.base.setdefault(workload, []).append(rec["T_p"])
            t1 = sum(self.base[workload]) / len(self.base[workload])
            s, e_, e = karp_flatt(t1, rec["T_p"], p)
            rec.update(T_1=t1, S=s, E=e_, e=e)
            line += f" S={s:.3f} E={e_:.3f}" + ("" if e is None else f" e={e:.4f}")
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        print(f"[{rec['finished_utc']}] {line}", flush=True)
        return rec


def calibrate(log, run, size, lo, target, hi):
    """Rescale a linear workload size until the p=1 wall time lies in [lo, hi]."""
    lo, target, hi = lo * SMOKE, target * SMOKE, hi * SMOKE
    for _ in range(7):
        rec = run(size)
        log.write(dict(rec, size=size), 1, "calibrate", 0, "calibration")
        if lo <= rec["T_p"] <= hi:
            return size
        size = max(1, int(size * target / rec["T_p"]))
    raise SystemExit("calibration did not converge")
