#!/usr/bin/env python3
"""Run the fixed, one-worker-at-a-time M4b atlas scaling experiment.

Use --m2-env /path/to/.venv/m2 for existing read-only M2 installations.
The parent never imports a numerical engine. --retime-only replays the full
protocol against the published fingerprints in a separate output directory.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "m4b_atlas_worker.py"
RESULTS = ROOT / "results"
RUNS = RESULTS / "m4b_atlas_scaling_runs.csv"
STATS = RESULTS / "m4b_atlas_scaling_stats.json"
SIZES = (5000, 25000, 100000, 250000)
SEED = 17
GF, ORIGINAL, HSIC = "SMFVI_GF", "Original_SMFVI", "HSIC_oracle"
ENVIRONMENTS = {
    "MEFISTO": "mefisto",
    "SpaMosaic": "spamosaic",
    "SpatialGlue": "glue",
    "scVI": "scvi",
}
METHODS = (GF, ORIGINAL, *ENVIRONMENTS)
CAP, TIMEOUT = 8 * 2**30, 180
THREADS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "RAYON_NUM_THREADS",
)
COLUMNS = (
    "method",
    "n",
    "status",
    "wall_clock_sec",
    "peak_rss_gib",
    "loadavg_1m",
    "active_python_procs",
    "parallel_contention_detected",
    "process_wall_clock_sec",
    "watchdog_stop_sec",
    "pressure_peak",
    "swap_growth_5s_gib",
    "psutil_peak_gib",
    "ru_maxrss_self",
    "ru_maxrss_wait4",
    "rss_self_bytes",
    "nice",
    "threads",
    "interop_threads",
    "fixture_sec",
    "nnz",
    "input_sha256",
    "graph_chebyshev",
    "training",
    "inference_audit",
    "landmark_ph",
    "epochs",
    "spot_visits",
    "rff_hsic_steps",
    "c2nl_rows",
    "c2nl_max_abs_error",
    "landmarks",
    "h0_finite",
    "h1_finite",
    "guard",
    "required_gib",
    "reason",
)


def single_thread_env():
    for key in THREADS:
        os.environ[key] = "1"
    os.environ.update(
        OMP_THREAD_LIMIT="1",
        NUMEXPR_MAX_THREADS="1",
        MAX_JOBS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        MPLBACKEND="Agg",
        CUDA_VISIBLE_DEVICES="",
        TOKENIZERS_PARALLELISM="false",
        TQDM_DISABLE="1",
    )


def dense_requirement(method, n):
    """Provable lower bounds on simultaneous float64 storage, never substituted for RSS."""
    matrix = 8 * n * n
    if method == ORIGINAL:
        return 2 * matrix, "Dense Chebyshev distances and float64 radius adjacency"
    if method == "MEFISTO":
        return (
            6 * matrix,
            "mofapy2 Sigma_Node_sparse initializes Sigma[6,N,N] in float64",
        )
    if method == "SpatialGlue":
        return (
            2 * matrix,
            "SpatialGlue preprocess holds two dense float64 spatial adjacencies",
        )
    return 0, ""


def rss_gib(raw):
    # getrusage() and wait4() on macOS report bytes. Linux reports KiB.
    return raw / (2**30 if sys.platform == "darwin" else 2**20)


def mac_pressure():
    """Darwin's system-wide pressure flag. Avoid spawning a polling subprocess."""
    if sys.platform != "darwin":
        return 0
    value = ctypes.c_int()
    length = ctypes.c_size_t(ctypes.sizeof(value))
    error = ctypes.CDLL(None).sysctlbyname(
        b"kern.memorystatus_vm_pressure_level",
        ctypes.byref(value),
        ctypes.byref(length),
        None,
        0,
    )
    return 0 if error else value.value


def pressure_guard(level, growth):
    """An emergency host stop, recorded separately from the per-worker cap."""
    return level >= 4 or (level >= 2 and growth >= 256 * 2**20)


def other_python(previous, group=None):
    """Count active Python processes outside this worker group, excluding the controller."""
    current = {}
    active = 0
    for proc in psutil.process_iter(["pid", "name", "cpu_times"]):
        if proc.pid == os.getpid() or "python" not in (proc.info["name"] or "").lower():
            continue
        try:
            if group and os.getpgid(proc.pid) == group:
                continue
        except ProcessLookupError:
            continue
        times = proc.info["cpu_times"]
        if times is None:
            continue
        cpu = times.user + times.system
        current[proc.pid] = cpu
        if cpu - previous.get(proc.pid, cpu) >= 0.05:
            active += 1
    return current, active


def wait_for_idle(seconds):
    """Require consecutive quiet one-second samples. Never suspend another job."""
    if not seconds:
        return {}
    started = time.monotonic()
    previous, _ = other_python({})
    psutil.cpu_percent()
    quiet = []
    while len(quiet) < seconds:
        time.sleep(1)
        previous, active = other_python(previous)
        cpu = psutil.cpu_percent()
        load = os.getloadavg()[0]
        pressure = mac_pressure()
        if active or load >= (os.cpu_count() or 1) or cpu > 30 or pressure >= 4:
            quiet.clear()
        else:
            quiet.append(cpu)
    return dict(
        quiet_samples=seconds,
        wait_sec=time.monotonic() - started,
        max_prelaunch_cpu_percent=max(quiet),
        mean_prelaunch_cpu_percent=sum(quiet) / seconds,
    )


def supervise(command, method, folder):
    """Watch the entire process group and reap the kernel high-water mark even on timeout."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(
        HOME=str(folder),
        TMPDIR=str(folder),
        XDG_CACHE_HOME=str(folder / "cache"),
        NUMBA_CACHE_DIR=str(folder / "numba"),
        MPLCONFIGDIR=str(folder / "mpl"),
    )
    initial_load = os.getloadavg()[0]
    previous, active = other_python({})
    sampled = 0
    group_sampled = 0
    stop = None
    pressure = peak_pressure = mac_pressure()
    growth = peak_growth = 0
    swaps = deque([psutil.swap_memory().used], maxlen=6)
    timeout = None if method in (GF, HSIC) else TIMEOUT
    log = folder / "trial.log"
    state = folder / "state.json"
    state.unlink(missing_ok=True)
    with log.open("w") as stream:
        start = time.monotonic()
        child = subprocess.Popen(
            command,
            env=env,
            cwd=folder,
            stdout=stream,
            stderr=stream,
            start_new_session=True,
        )
        process = psutil.Process(child.pid)
        next_inventory = start + 1
        descendants = []
        try:
            while True:
                pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                if pid:
                    break
                now = time.monotonic()
                if now >= next_inventory:
                    pressure = mac_pressure()
                    peak_pressure = max(peak_pressure, pressure)
                    swaps.append(psutil.swap_memory().used)
                    growth = swaps[-1] - min(swaps)
                    peak_growth = max(peak_growth, growth)
                    previous, count = other_python(previous, child.pid)
                    active = max(active, count)
                    try:
                        descendants = process.children(recursive=True)
                    except psutil.NoSuchProcess:
                        descendants = []
                    next_inventory = now + 1
                try:
                    own = process.memory_info().rss
                    sampled = max(sampled, own)
                    group_sampled = max(
                        group_sampled,
                        own + sum(c.memory_info().rss for c in descendants),
                    )
                except psutil.NoSuchProcess:
                    pass
                if group_sampled >= CAP:
                    stop, guard, reason = (
                        "oom_guard",
                        "watchdog",
                        "8 GiB sampled group RSS",
                    )
                elif pressure_guard(pressure, growth):
                    stop, guard = "oom_guard", "host_pressure"
                    reason = f"macOS pressure {pressure}, recent host swap growth {growth / 2**20:.1f} MiB"
                elif timeout and time.monotonic() - start >= timeout:
                    stop, guard, reason = (
                        "timeout",
                        "watchdog",
                        "180 s process deadline",
                    )
                if stop:
                    signalled = time.monotonic()
                    os.killpg(child.pid, signal.SIGKILL)
                    pid, status, usage = os.wait4(child.pid, 0)
                    break
                remaining = timeout - (time.monotonic() - start) if timeout else 1
                time.sleep(max(0.0, min(0.02, remaining)))
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise
        child.returncode = os.waitstatus_to_exitcode(status)
        end = time.monotonic()
    record = json.loads(state.read_text()) if state.exists() else {}
    started = record.pop("started", start)
    record.setdefault("wall_clock_sec", (signalled if stop else end) - started)
    raw = max(usage.ru_maxrss, record.get("ru_maxrss_self", 0))
    sampled = max(sampled, record.get("rss_self_bytes", 0))
    record.update(
        process_wall_clock_sec=end - start,
        pressure_peak=peak_pressure,
        swap_growth_5s_gib=peak_growth / 2**30,
        peak_rss_gib=rss_gib(raw),
        psutil_peak_gib=sampled / 2**30,
        group_sampled_peak_gib=group_sampled / 2**30,
        ru_maxrss_wait4=usage.ru_maxrss,
        exit_code=child.returncode,
        loadavg_1m=initial_load,
        loadavg_end_1m=os.getloadavg()[0],
        active_python_procs=active,
        parallel_contention_detected=active > 0
        or initial_load >= (os.cpu_count() or 1),
    )
    if stop:
        record.update(
            status=stop, guard=guard, reason=reason, watchdog_stop_sec=signalled - start
        )
    elif child.returncode != 0 or "status" not in record:
        record.update(status="failed", reason=f"Worker exit {child.returncode}")
    if record["peak_rss_gib"] + 0.01 < record["psutil_peak_gib"]:
        raise RuntimeError("Kernel high-water mark below sampled resident memory")
    if record["status"] == "failed":
        print(log.read_text(errors="replace")[-2500:], flush=True)
    return record


def exponent(rows, key):
    points = [
        (math.log(r["n"]), math.log(r[key])) for r in rows if r["status"] == "completed"
    ]
    if len(points) < 2:
        return None
    x, y = zip(*points, strict=True)
    xm, ym = sum(x) / len(x), sum(y) / len(y)
    return sum((a - xm) * (b - ym) for a, b in points) / sum((a - xm) ** 2 for a in x)


def flatten(record):
    row = {key: record[key] for key in COLUMNS if key in record and key != "training"}
    for group in ("phase_seconds", "training", "ph"):
        row.update({k: v for k, v in record.get(group, {}).items() if k in COLUMNS})
    return row


def publish(trials, oracle, folder, prior, *, destination=None, audit=None):
    gf = [r for r in trials if r["method"] == GF]
    assert len(gf) == 4 and all(r["status"] == "completed" for r in gf)
    assert len(trials) == len(METHODS) * len(SIZES)
    for n in SIZES:
        fingerprints = {
            r["input_sha256"] for r in trials if r["n"] == n and "input_sha256" in r
        }
        if prior:
            fingerprints.update(
                r["input_sha256"]
                for r in prior["trials"]
                if r["n"] == n and "input_sha256" in r
            )
        if len(fingerprints) != 1:
            raise RuntimeError(
                f"Methods received different synthetic inputs at {n} spots"
            )
    if prior:
        if any("input_sha256" not in r for r in trials if r["status"] == "completed"):
            raise RuntimeError(
                "Completed --retime-only worker missing input fingerprint"
            )
        previous = {r["n"]: r for r in prior["trials"] if r["method"] == GF}
        if any(r["hyperparams"] != previous[r["n"]]["hyperparams"] for r in gf):
            raise RuntimeError("Changed model settings during --retime-only")
    fits = {}
    for name in METHODS:
        rows = [r for r in trials if r["method"] == name and r["status"] == "completed"]
        fits[name] = {
            "n_completed": len(rows),
            "alpha": exponent(rows, "wall_clock_sec"),
            "beta": exponent(rows, "peak_rss_gib"),
        }
    metadata = {
        "protocol": "M4b",
        "sizes": list(SIZES),
        "seed": SEED,
        "genes": 500,
        "proteins": 32,
        "batches": 4,
        "hardware": {
            "platform": sys.platform,
            "macos": platform.mac_ver()[0],
            "cpu": platform.machine(),
            "cores": os.cpu_count(),
            "physical_gib": psutil.virtual_memory().total / 2**30,
            "processor": (
                subprocess.check_output(
                    ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
                ).strip()
                if sys.platform == "darwin"
                else platform.processor()
            ),
        },
        "limits": {
            "peak_rss_gib": CAP / 2**30,
            "external_process_sec": TIMEOUT,
            "emergency_stop": "macOS critical pressure or warning with >=256 MiB host swap growth in 5 samples",
            "thread_count": 1,
            "nice": 10,
        },
        "timing": "Input preparation, fit and inference. GF includes the audit and landmark PH. "
        "Imports and synthetic generation count towards the separate process deadline.",
        "contention": "Peak concurrently active other Python process count, or launch load >= logical CPUs",
        "rss_unit": "bytes" if sys.platform == "darwin" else "KiB",
        "exponents": fits,
        "hsic": oracle["hsic"],
        "oracle_peak_rss_gib": oracle["peak_rss_gib"],
        "trials": trials,
    }
    if audit is not None:
        metadata["replay"] = audit
    with (folder / RUNS.name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(flatten(r) for r in trials)
    (folder / STATS.name).write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)
    for output in (RUNS, STATS):
        (folder / output.name).replace(
            output if destination is None else destination / output.name
        )
    print(json.dumps({"exponents": fits, "hsic": oracle["hsic"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m2-env", default=os.getenv("M4B_M2_ENV", ROOT / ".venv/m2"), type=Path
    )
    parser.add_argument(
        "--retime-only",
        action="store_true",
        help="Replay all measurements against the previous atlas fingerprints",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume this checkout's interrupted run, retrying failed workers",
    )
    parser.add_argument(
        "--idle-seconds",
        type=int,
        default=0,
        help="Wait for quiet before each worker and archive and repeat any contended attempts",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Directory for the new CSV and JSON"
    )
    args = parser.parse_args()
    if args.idle_seconds < 0:
        parser.error("--idle-seconds must be nonnegative")
    destination = args.output_dir or (
        RESULTS / "m4b_retime" if args.retime_only else ROOT / ".venv/m4b_fresh"
    )
    if destination.resolve() == RESULTS.resolve():
        parser.error("Refusing to replace the reference measurements")
    single_thread_env()
    m2 = args.m2_env.resolve()
    for name in ENVIRONMENTS.values():
        if not (m2 / name / "bin/python").is_file():
            parser.error(f"Missing M2 interpreter: {name}. Set --m2-env.")
    folder = ROOT / (
        ".venv/m4b_retime_trials" if args.retime_only else ".venv/m4b_trials"
    )
    if destination.resolve() == folder.resolve():
        parser.error("Choose an output directory outside the temporary trial directory")
    folder.mkdir(parents=True, exist_ok=True)
    prior = json.loads(STATS.read_text()) if args.retime_only else None
    cache = folder / "progress.json"
    code = hashlib.sha256()
    for path in (Path(__file__), WORKER, *sorted((ROOT / "src/smfvi_gf").glob("*.py"))):
        code.update(path.read_bytes())
    code.update((ROOT / "src/smfvi_ft/model_smfvi_gf.py").read_bytes())
    protocol = dict(
        code=code.hexdigest(),
        retime=args.retime_only,
        idle_seconds=args.idle_seconds,
        reference_sha256=hashlib.sha256(STATS.read_bytes()).hexdigest()
        if prior
        else None,
    )
    state = dict(protocol=protocol, runs={}, excluded_attempts=[])
    if args.resume:
        saved = json.loads(cache.read_text())
        if saved.get("protocol") != protocol:
            parser.error("Protocol changed. Start a fresh run.")
        state = saved

    def checkpoint():
        temp = cache.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2, allow_nan=False))
        temp.replace(cache)

    trials = []
    plan = [(m, n) for m in METHODS for n in SIZES]
    plan.insert(1, (HSIC, 5000))
    for method, n in plan:
        key = f"{method}_{n}"
        previous = state["runs"].get(key, {})
        if previous.get("status") == "completed" or (
            method not in (GF, HSIC)
            and previous.get("status") in ("oom_guard", "timeout")
        ):
            row = state["runs"][key]
        else:
            if previous:
                state["excluded_attempts"].append(state["runs"].pop(key))
                checkpoint()
            python = (
                m2 / ENVIRONMENTS[method] / "bin/python"
                if method in ENVIRONMENTS
                else sys.executable
            )
            command = [python, "-B", "-u", WORKER, method, str(n), folder]
            while True:
                print(f"Preparing {key}", flush=True)
                quiet = wait_for_idle(args.idle_seconds)
                print(f"Starting {key}", flush=True)
                launched = datetime.now(timezone.utc).isoformat()
                row = dict(
                    method=method,
                    n=n,
                    launched_utc=launched,
                    **quiet,
                    **supervise(command, method, folder),
                )
                if args.idle_seconds and row["parallel_contention_detected"]:
                    state["excluded_attempts"].append(row)
                    index = len(state["excluded_attempts"])
                    (folder / "trial.log").replace(
                        folder / f"{key}_contended_{index}.log"
                    )
                    checkpoint()
                    print(
                        f"{key} contended ({row['status']}), retained as attempt {index}",
                        flush=True,
                    )
                    continue
                (folder / "trial.log").replace(folder / f"{key}.log")
                state["runs"][key] = row
                checkpoint()
                break
        print(
            f"{key}: {row['status']}  {row['wall_clock_sec']:.3f}s  "
            f"{row['peak_rss_gib']:.3f} GiB  {row.get('reason', '')}",
            flush=True,
        )
        if method in (GF, HSIC) and row["status"] != "completed":
            raise RuntimeError(f"{key} did not complete")
        if method != HSIC:
            trials.append(row)
    oracle = state["runs"][f"{HSIC}_5000"]
    audit = dict(
        protocol=protocol,
        excluded_attempts=state["excluded_attempts"],
        oracle=oracle,
        worker_sha256=hashlib.sha256(WORKER.read_bytes()).hexdigest(),
        selection="First uncontended attempt per cell when idle gating is enabled. "
        "Retain pressure stops, allocation bounds and timeouts. "
        "Also record failed workers for diagnostics and explicit resume.",
    )
    publish(trials, oracle, folder, prior, destination=destination, audit=audit)


if __name__ == "__main__":
    main()
