"""Parse the four logs, verify hashes and runtime, print the Karp-Flatt table."""
import json
import os
import sys

from common import LOGDIR, SMOKE, karp_flatt

EXPECTED = {"task1": 21, "task2": 12, "task3": 12, "task4": 10}
REQUIRED = ("parent_pid", "worker_pids", "t0_perf_ns", "t_end_perf_ns", "process_time_ns",
            "parent_rusage", "workers", "sha256")
failures = []


def check(ok, label):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}")
    if not ok:
        failures.append(label)


def mean(xs):
    return sum(xs) / len(xs)


def main():
    data, total, calib = {}, 0.0, 0.0
    for task, count in EXPECTED.items():
        path = os.path.join(LOGDIR, task + ".jsonl")
        if not os.path.exists(path):
            check(False, path + " exists")
            continue
        with open(path) as fh:
            rows = [json.loads(x) for x in fh]
        data[task] = [r for r in rows if r["kind"] == "trial"]
        total += sum(r["T_p"] for r in data[task])
        calib += sum(r["T_p"] for r in rows if r["kind"] == "calibration")
        check(len(data[task]) == count, f"{task}: {len(data[task])}/{count} timed trials")
        check(all(k in r for r in rows for k in REQUIRED), f"{task}: required telemetry fields")
        base = {r["sha256"] for r in data[task] if r["p"] == 1}
        check(len(base) == 1 and all(r["sha256"] in base for r in data[task]),
              f"{task}: every output hash equals the p=1 baseline {next(iter(base), '')[:16]}")
    if "task2" in data and "task3" in data:
        check({r["sha256"] for r in data["task2"]} == {r["sha256"] for r in data["task3"]},
              "task2 and task3 grids match bit-for-bit")
    line = "+-------+---------+---+----------+----------+--------+--------+---------+"
    print("\n" + line)
    print("| task  | mode    | p |  T_1 (s) |  T_p (s) |   S(p) |   E(p) |    e(p) |")
    print(line)
    for task, rows in data.items():
        t1 = mean([r["T_p"] for r in rows if r["p"] == 1])
        for mode, p in dict.fromkeys((r["mode"], r["p"]) for r in rows):
            tp = mean([r["T_p"] for r in rows if r["mode"] == mode and r["p"] == p])
            s, eff, e = karp_flatt(t1, tp, p)
            etext = "      -" if e is None else f"{e:7.4f}"
            print(f"| {task} | {mode:7s} | {p} | {t1:8.2f} | {tp:8.2f} | {s:6.3f} | {eff:6.3f} | {etext} |")
        print(line)
    print("T_p = mean over trials; e(p) = (1/S - 1/p) / (1 - 1/p)")
    print("task1 sweeps use workload N/4 with their own p=1 baseline.\n")
    print(f"Calibration runtime (not counted): {calib:.1f} s")
    check(total >= 7000 * SMOKE, f"cumulative trial runtime {total:.1f} s >= {7000 * SMOKE:.0f} s")
    print("\nRESULT:", "ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
