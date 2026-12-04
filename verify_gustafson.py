"""Audit the four telemetry logs and print the weak-scaling summary table."""
import json
import os
import sys

from common import LOGDIR, SMOKE, WORKERS

REQUIRED = ("parent_pid", "worker_pids", "t0_perf_ns", "t_end_perf_ns", "T_setup",
            "T_parallel", "T_reduce", "T_p", "alpha_p", "parent_rusage", "workers", "sha256")
EXPECTED = {"task1": (("default",), 3), "task2": (("default",), 2),
            "task3": (("default",), 2), "task4": (("ipc", "shm"), 1)}
failures = []


def check(ok, label):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}")
    if not ok:
        failures.append(label)


def mean(xs):
    return sum(xs) / len(xs)


def main():
    total = calib = 0.0
    tables = {}
    for task, (modes, trials) in EXPECTED.items():
        path = os.path.join(LOGDIR, task + ".jsonl")
        if not os.path.exists(path):
            check(False, f"{path} exists")
            continue
        with open(path) as fh:
            rows = [json.loads(line) for line in fh]
        runs = [r for r in rows if r["kind"] == "trial"]
        total += sum(r["T_p"] for r in runs)
        calib += sum(r["T_p"] for r in rows if r["kind"] == "calibration")
        check(len(runs) == len(modes) * trials * len(WORKERS), f"{task}: {len(runs)} trials")
        check(all(k in r for r in rows for k in REQUIRED), f"{task}: required telemetry fields")
        check(all(len(set(r["worker_pids"])) == r["p"] and len(r["workers"]) == r["p"]
                  for r in rows), f"{task}: p distinct worker PIDs per run")
        check(all(abs((r["t_end_perf_ns"] - r["t0_perf_ns"]) / 1e9 - r["T_p"]) < 1e-6
                  for r in rows), f"{task}: T_p matches nanosecond timestamps")
        for p in WORKERS:
            hashes = {r["sha256"] for r in runs if r["p"] == p}
            what = "IPC and SharedMemory hashes identical" if task == "task4" else "trial hashes identical"
            check(len(hashes) == 1, f"{task} p={p}: {what} {sorted(hashes)[0][:16] if hashes else ''}")
        tables[task] = (modes, runs)
    print()
    line = "+-------+---------+---+--------+----------+----------+---------+----------+"
    print(line)
    print("| task  | mode    | p | W/W1   |  T_p (s) |  alpha_p |  E_weak | S_scaled |")
    print(line)
    for task, (modes, runs) in tables.items():
        for mode in modes:
            base = [r["T_p"] for r in runs if r["mode"] == mode and r["p"] == 1]
            for p in WORKERS:
                g = [r for r in runs if r["mode"] == mode and r["p"] == p]
                if not g or not base:
                    continue
                ratio = (g[0]["N"] / g[0]["size"]) ** 2 if task == "task4" else p
                a = mean([r["alpha_p"] for r in g])
                tp = mean([r["T_p"] for r in g])
                print(f"| {task} | {mode:7s} | {p} | {ratio:6.3f} | {tp:8.2f} | {a:8.5f} | "
                      f"{mean(base) / tp:7.3f} | {p - a * (p - 1):8.3f} |")
        print(line)
    print("T_p, alpha_p = mean over trials; alpha_p = (T_setup + T_reduce) / T_p")
    print("E_weak = mean T_1 / mean T_p; S_scaled = p - alpha_p * (p - 1)\n")
    print(f"Calibration runtime (not counted): {calib:.1f} s")
    check(total >= 5700 * SMOKE, f"cumulative trial runtime {total:.1f} s >= {5700 * SMOKE:.0f} s")
    print("\nRESULT:", "ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
