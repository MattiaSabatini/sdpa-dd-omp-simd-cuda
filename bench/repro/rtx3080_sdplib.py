# SPDX-License-Identifier: GPL-3.0-or-later
# NEW FILE (GPLv3 or later), 2026-12-15: reproduce paired CPU/CUDA timings.
"""Paired CPU/GPU timings using only the public SDPLIB fixtures in the repo."""
import argparse
import csv
import hashlib
import lzma
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import time


def field(content, key):
    match = re.search(r"^\s*" + re.escape(key) + r"\s*=\s*(\S+)", content, re.M)
    if not match:
        raise RuntimeError(f"Missing field: {key}")
    return match[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("src"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--cores", default="0,2,4,6,8,10,12,14")
    parser.add_argument("--problems", nargs="+", choices=["theta4", "theta5", "theta6"], default=["theta4", "theta5", "theta6"])
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("--pairs must be at least 2")
    src, out = args.src.resolve(), args.out.resolve()
    solver = src / "sdpa_dd"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SDPA_", "OMP_"))}
    env.update(LC_ALL="C", OMP_NUM_THREADS=str(len(args.cores.split(","))),
               OMP_PLACES="cores", OMP_PROC_BIND="close", SDPA_STATE_DIGEST="1")
    # Refuse to time a silent CPU fallback as though it were a CUDA run.
    gpu_status = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if gpu_status.returncode:
        parser.exit(1, "Cannot start a GPU benchmark: " + gpu_status.stdout)
    check = subprocess.run([str(src / "dd_gpu_check"), "--require-gpu"], env=env,
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if "400 cases, 0 different" not in check.stdout:
        raise RuntimeError(check.stdout)
    out.mkdir()
    (out / "gpu-check.txt").write_text(gpu_status.stdout + check.stdout)
    (out / "config.txt").write_text(
        "Commit: " + subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True)
        + "Binary SHA256: " + hashlib.sha256(solver.read_bytes()).hexdigest() + "\n"
        + "Pinned CPUs: " + args.cores + "\n"
        + subprocess.check_output(["uname", "-sr"], text=True)
        + subprocess.check_output(["nvcc", "--version"], text=True))
    keys = ("phase.value", "Iteration", "stateDigest", "objValPrimal", "objValDual", "p.feas.error", "d.feas.error")
    modes = {"cpu": {"SDPA_GPU": "0"}, "auto": {}, "forced": {"SDPA_GPU": "1"}}
    rng = random.Random(3080)

    def run(problem, data, params, phase, mode, trace=False):
        prefix = out / f"{problem}-{phase}-{mode}"
        result = prefix.with_suffix(".out")
        log = prefix.with_suffix(".log")
        cmd = ["taskset", "-c", args.cores, str(solver), "-ds", str(data), "-p", str(params), "-o", str(result)]
        print("START", prefix.name, flush=True)
        with log.open("w") as stream:
            start = time.monotonic()
            call = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                  env={**env, **modes[mode], "SDPA_GPU_TRACE": str(int(trace))})
            wall = time.monotonic() - start
        if call.returncode not in (0, 3):
            raise RuntimeError(f"{prefix.name} exited {call.returncode}")
        state = tuple(field(result.read_text(), k) for k in keys)
        rows = [float(x) for x in re.findall(r"rows_on_gpu=([\d.]+)%", log.read_text())]
        if trace and mode == "forced" and not any(rows):
            raise RuntimeError("Forced GPU did not offload any rows")
        return wall, state, rows

    with (out / "paired.tsv").open("w", buffering=1) as raw, (out / "summary.tsv").open("w", buffering=1) as sm:
        writer = csv.writer(raw, delimiter="\t")
        writer.writerow(["problem", "scope", "round", "order", "mode", "wall_seconds", *keys])
        summary = csv.writer(sm, delimiter="\t")
        summary.writerow(["problem", "scope", "mode", "pairs", "cpu_median_s", "mode_median_s", "median_paired_saving_pct", "wins", "probe_gpu_peak_pct", "phase", "iterations", "digest"])
        for problem in args.problems:
            scope = "6_iterations" if problem == "theta6" else "full_solve"
            data = out / (problem + ".dat-s")
            with lzma.open(src / "SDPLIB" / "data" / (problem + ".dat-s.xz")) as comp, data.open("wb") as target:
                shutil.copyfileobj(comp, target)
            params = out / (problem + ".sdpa")
            lines = (src / "param.sdpa").read_text().splitlines()
            if scope == "6_iterations":
                lines[0] = "6 unsigned int maxIteration;"
            params.write_text("\n".join(lines) + "\n")
            warm_params = out / (problem + "-probe.sdpa")
            lines[0] = "6 unsigned int maxIteration;"
            warm_params.write_text("\n".join(lines) + "\n")
            probes = {mode: run(problem, data, warm_params, "probe", mode, trace=True) for mode in modes}
            if len({probe[1] for probe in probes.values()}) != 1:
                raise RuntimeError("Probe states differ")
            ref = None
            totals = {mode: [] for mode in modes}
            for idx in range(args.pairs):
                if idx % 3 == 0:
                    order = list(modes)
                    rng.shuffle(order)
                for position, mode in enumerate(order):
                    wall, state, _ = run(problem, data, params, f"pair{idx+1:02d}", mode)
                    if ref is None:
                        ref = state
                    if state != ref:
                        raise RuntimeError(f"Numerical mismatch in {problem}/{mode}: {state} vs {ref}")
                    totals[mode].append(wall)
                    writer.writerow([problem, scope, idx+1, position, mode, wall, *state])
                order = order[1:] + order[:1]
            for mode in ("auto", "forced"):
                savings = [100 * (1 - new / old) for old, new in zip(totals["cpu"], totals[mode])]
                summary.writerow([problem, scope, mode, args.pairs, statistics.median(totals["cpu"]),
                                  statistics.median(totals[mode]), statistics.median(savings),
                                  sum(v > 0 for v in savings), max(probes[mode][2], default=0), *ref[:3]])
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
