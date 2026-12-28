"""Sample the memory and CPU of a running campaign and of the system (macOS), to choose --workers.

    python scripts/monitor_run.py                       # watches eliminate_d5n9.py
    python scripts/monitor_run.py --match eliminate_convex.py --interval 5

Every --interval seconds it writes one CSV row (default tmp/monitor-<match>.csv): the number
of processes of the run (the matching processes and all their descendants), their total and
largest resident memory, their total CPU in percent of one core, the system-wide free memory
percentage of ``memory_pressure`` and the swap in use. It stops when the run has ended, or on
Ctrl-C, and prints the peaks; the peak of the largest process is the memory one worker needs.
"""

from __future__ import annotations

import argparse
import csv
import re
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["time", "processes", "total_rss_gb", "max_rss_gb", "cpu_percent",
          "system_free_percent", "swap_used_gb"]


def processes(match: str) -> list[tuple[int, float, float]]:
    """(pid, rss in GB, cpu percent) of the matching processes and their descendants."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss=,pcpu=,command="],
                         capture_output=True, text=True, check=True).stdout
    rows = {}
    for line in out.splitlines():
        pid, ppid, rss, cpu, command = line.split(None, 4)
        rows[int(pid)] = (int(ppid), int(rss) / 2**20, float(cpu), command)
    keep = {pid for pid, (_, _, _, command) in rows.items()
            if match in command and "monitor_run.py" not in command}
    grew = True
    while grew:
        children = {pid for pid, (ppid, *_) in rows.items() if ppid in keep} - keep
        keep |= children
        grew = bool(children)
    return [(pid, rows[pid][1], rows[pid][2]) for pid in sorted(keep)]


def system_free_percent() -> float | None:
    try:
        out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    found = re.search(r"free percentage:\s*([\d.]+)%", out)
    return float(found.group(1)) if found else None


def swap_used_gb() -> float | None:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    found = re.search(r"used = ([\d.]+)M", out)
    return float(found.group(1)) / 1024 if found else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--match", default="eliminate_d5n9.py",
                        help="substring of the command line of the run")
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    path = args.csv or ROOT / "tmp" / f"monitor-{Path(args.match).stem}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    peaks = {"processes": 0, "total_rss_gb": 0.0, "max_rss_gb": 0.0, "cpu_percent": 0.0,
             "swap_used_gb": 0.0}
    lowest_free = 100.0
    seen, idle = False, 0
    print(f"watching '{args.match}', writing {path}")
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        if fh.tell() == 0:
            writer.writeheader()
        try:
            while True:
                procs = processes(args.match)
                if not procs:
                    idle += 1
                    if seen and idle >= 2:
                        break
                    time.sleep(args.interval)
                    continue
                seen, idle = True, 0
                free, swap = system_free_percent(), swap_used_gb()
                row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "processes": len(procs),
                       "total_rss_gb": round(sum(r for _, r, _ in procs), 2),
                       "max_rss_gb": round(max(r for _, r, _ in procs), 2),
                       "cpu_percent": round(sum(c for _, _, c in procs), 1),
                       "system_free_percent": free,
                       "swap_used_gb": None if swap is None else round(swap, 2)}
                writer.writerow(row)
                fh.flush()
                for key in peaks:
                    if row[key] is not None:
                        peaks[key] = max(peaks[key], row[key])
                if free is not None:
                    lowest_free = min(lowest_free, free)
                print(f"[{row['time'][11:]}] {row['processes']} procs, "
                      f"{row['total_rss_gb']} GB total, {row['max_rss_gb']} GB largest, "
                      f"CPU {row['cpu_percent']}%, free {free}%, swap {row['swap_used_gb']} GB",
                      flush=True)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            pass
    print("peaks: " + ", ".join(f"{k} {v}" for k, v in peaks.items())
          + f", lowest system free {lowest_free}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
