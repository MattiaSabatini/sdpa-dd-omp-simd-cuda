# Raw results

Measured on 2026-12-02 (timings) and 2026-12-03 (reproducibility batteries and F3 counts) on
an Intel Core i7-1065G7 (4 cores / 8 threads, AVX-512), Ubuntu under
WSL2, GCC 9.4. Every solver was built from source with its own default recipe:

- `c1` … `c8` = commits 1 to 8 of this repository, each built on its own; `c1` is sdpa-dd-omp
  `ba78286` plus the read-only digest (the reference);
- `c8fma` = commit 8 built with the FMA recipe (`--enable-qd-fma=gnu`, `-mfma`);
- `nakatamaho` = nakatamaho/sdpa-dd `6eaad8d`;
- `simd-avx512`, `simd-avx2` = commit 8 at its default level (AVX-512 on this CPU) and with
  `SDPA_SIMD=2`; `simd-fma-*` the same for `c8fma`; `simd-scalar` = commit 8 with `SDPA_SIMD=0`.

All problems are SDPLIB instances from `SDPLIB/data/`, solved with the bundled `param.sdpa`
(the 10-iteration runs cap it at 10 iterations).

| File | What it holds | Produced by |
|---|---|---|
| `ref.tsv` | Reproducibility battery of `c1`: problem, threads, repeat, iterations, phase, seconds, final-state digest | `bench/repro/repro_check.sh` |
| `simd-avx512.tsv`, `simd-avx2.tsv`, `simd-scalar.tsv`, `simd-fma-avx512.tsv`, `simd-fma-avx2.tsv` | The same battery for commit 8 on each path and build; all 13/13 give the same digests as `ref.tsv` | `bench/repro/repro_check.sh` |
| `intermediate/c2.tsv` … `intermediate/c7*.tsv` | Quick battery (`QUICK=1`: `control1`, `theta1`, `truss5`, `hinf1`, `qap5`) of commits 2 to 7; `-scalar` with `SDPA_SIMD=0`, `-avx2` with `SDPA_SIMD=2` | `bench/repro/repro_check.sh` |
| `f3_check.tsv` | Number of SIMD F3 entries that `SDPA_F3_CHECK=1` verified against the scalar `calF3`, per problem (commit 8, 2 threads): generic build on the eight-lane and the four-lane path, FMA build on the eight-lane path | `SDPA_F3_CHECK=1 ./sdpa_dd ...` |
| `per_commit.tsv` | 10-iteration runs of every commit on theta2 and truss8 at 1 and 4 threads, 4 interleaved rounds: round, build, problem, threads, seconds | shell loop (see the note below) |
| `avx512_vs_avx2.tsv` | Commit 8, the same binary at its default level (`gen-5`, `fma-5`) and with `SDPA_SIMD=2` (`gen-2`, `fma-2`), 10 iterations, 5 interleaved rounds: round, build-level, problem, threads, seconds, solver-reported "Make bMat" seconds, solver-reported Cholesky seconds | shell loop (see the note below) |
| `full_solves.tsv` | Full solves at 4 threads, 3 interleaved rounds: round, solver, problem, seconds, iterations, phase, digest (`none` for nakatamaho, which has no digest), full-precision primal objective | shell loop (see the note below) |

The timing loops were plain shell loops: each round runs every build once, in a fixed order,
and records the wall time. To reproduce comparable numbers on your machine, use
`bench/repro/speed_bench.sh`, which does the same with rotating order and prints minima and
medians.

`threading/` (2026-12-05, same machine, GCC 9.4) belongs to the threaded step-length eigenvalues:

| File | What it holds |
|---|---|
| `threading/phases.tsv` | Full solves at 4 threads, one per physical core, 15 interleaved rounds of the code before (`before`) and after (`after`) the threading: build, problem, round, total seconds, eigenvalue seconds, Cholesky seconds (SDPA's timers) |
| `threading/battery-generic-scalar.tsv`, `-avx2`, `-avx512`, `threading/battery-fma-avx2.tsv`, `-avx512` | Battery of the threaded code: generic build with `SDPA_SIMD=0`, `SDPA_SIMD=2` and at its default level, FMA build with `SDPA_SIMD=2` and at its default level; all 13/13 give the digests of `ref.tsv` |

`tiles/` (2026-12-06 and 2026-12-07, same machine, GCC 9.4) belongs to the register tiles in
the Cholesky update:

| File | What it holds |
|---|---|
| `tiles/phases.tsv` | Full solves at 4 threads, one binary run with `SDPA_GEMM_TILES=0` (`before`) and without it (`after`), in the order before, after, after, before per round: build, problem, round, total seconds, Cholesky seconds, `Make bMat` seconds (SDPA's timers), final-state digest |
| `tiles/battery-avx512.tsv`, `tiles/battery-avx2.tsv` | Battery of the code with the tiles, at its default level and with `SDPA_SIMD=2`; all 13/13 give the digests of `ref.tsv` |

`gpu/` (2026-12-07, same machine with its GeForce MX350, GCC 9.4, CUDA 12.6) belongs to the GPU
build of this repository:

| File | What it holds |
|---|---|
| `gpu/battery-gpu-off.tsv` | Battery of the GPU build with `SDPA_GPU=0` (CPU only); 13/13 give the digests of `ref.tsv` |
| `gpu/battery-gpu-half.tsv` | The same with `SDPA_GPU_MIN_N=1 SDPA_GPU_SHARE=0.5`: the GPU computes half of the rows of every trailing update, in every dense Cholesky factorisation of every problem; 13/13 |
| `gpu/battery-gpu-all.tsv` | The same with `SDPA_GPU_MIN_N=1 SDPA_GPU_SHARE=1`: the GPU computes all of them; 13/13 |
| `gpu/sweep.tsv` | Full solves (night of 2026-12-07) with the GPU off (`SDPA_GPU=0`) and forced on (`SDPA_GPU=1`, split by measured speed), one binary, 4 threads pinned to one core each, each round in the order off, on, on, off (3 rounds for theta3 and theta4, 2 for theta5, 1 for theta6): problem, Schur order m, round, gpu, wall seconds, Cholesky seconds, `Make bMat` seconds (SDPA's timers), mean percentage of the rows the GPU computed, GPU temperature at the start (°C), final-state digest. The digests are the same with the GPU off and on. theta3 stays below the work at which rows go to the GPU, so both of its modes run the same computation: their spread is this laptop's run-to-run noise |
| `gpu/sweep-windows-cpu.tsv` | Total CPU use of the Windows host, about once a minute during the sweep (the sweep alone uses about half): local time, percent |

### RTX 3080 paired benchmark

The [paired timings for `ee28923`](gpu/rtx3080-scaling.tsv) compare the
same CUDA binary with `SDPA_GPU=0` (CPU only) and with the variable unset
(hybrid). The [main table](../../../README.md#measured-on-a-geforce-rtx-3080)
shows runs to solver termination and two short retests. The table below
shows the **initial six-iteration sweep** on the same machine. Each cell is
the median of six paired savings, computed as
`100 × (1 − hybrid_wall_s / cpu_wall_s)`. Negative values favour the CPU.

| OpenMP threads | theta4 | theta5 | theta6 |
|---:|---:|---:|---:|
| 1 | 36.1% | 43.4% | 47.8% |
| 2 | 35.7% | 47.5% | 55.6% |
| 4 | 22.6% | 37.1% | 44.6% |
| 8 | −4.5% | 16.4% | 26.2% |
| 16 | 8.3% | 28.0% | 35.8% |
| 24 | −6.0% | 19.1% | 26.3% |

The two negative results persisted in 12 new pairs per thread count:
−5.5% at 8 threads and −7.2% at 24. Across both series, the CPU won
all 36 short theta4 pairs at those two thread counts. With the original
`param.sdpa` instead of the six-iteration cap, theta4 stopped after 60
iterations and the hybrid mode won all 12 pairs across the same two counts.
Savings compare modes **at the same thread count**. For example, on the
short theta6 run, two threads saved 55.6% but took 10.88 s in hybrid mode;
eight saved 26.2% and took only 5.21 s.

The TSV contains one row per pair. `initial` covers the sweep and the
eight-thread runs to termination. `repeat` covers the short theta4 retests
and the additional 24-thread run to termination. `first` gives the relative
order of the two modes; each ran first in half the pairs. The eight-thread
initial rounds also included other configurations, omitted from this
same-binary comparison. Each timing includes process startup and I/O.
Cholesky columns are the solver's `Cholesky bMat` timer. GPU tracing and
byte comparisons ran separately and were excluded from the timings.

### Reproducing the RTX 3080 measurements

Both series ran on 2026-12-15 with Linux 7.0.0-48, GCC 12.5, CUDA 12.4.131
and NVIDIA driver 580.196.07. The machine was a Core i9-13900 with a
10 GiB GeForce RTX 3080 (sm_86). Threads were pinned to distinct cores,
taking the first N logical CPU IDs from `0,2,4,6,8,10,12,14,16-31`
(eight performance cores followed by sixteen efficiency cores).

Build the solver and the GPU regression test as follows, using a CUDA
toolkit compatible with the host compiler. The benchmark build used
`gcc-12` and `g++-12`.

```bash
autoreconf -fi
CC=gcc-12 CXX=g++-12 CFLAGS="-g -O2 -mfma" CXXFLAGS="-g -O2 -mfma" \
  ./configure --enable-openmp=yes --enable-fp-contract=off --enable-qd-fma=gnu \
  --enable-cuda --with-cuda-gencode="-gencode arch=compute_86,code=sm_86"
make -j6
g++-12 -O2 -mfma -fopenmp -ffp-contract=off -I mplapack -I external/i/QD/include \
  tests/dd_gpu_check.cpp mplapack/dd_gpu.o -L external/i/QD/lib -lqd \
  $(sed -n 's/^CUDA_LIBS = //p' Makefile) -o dd_gpu_check
python3 bench/repro/rtx3080_sdplib.py --src . --out rtx3080-run
```

The script requires a usable GPU and checks the GPU kernel against the
scalar reference (400 cases, 0 differences on this machine). A separate
six-iteration probe in each mode captures the actual offload; tracing is
disabled for timings. The current script compares CPU-only (`SDPA_GPU=0`)
with the default hybrid mode and alternates their order.

The script above uses the original benchmark limits: it caps only theta6.
To reproduce an individual case from the new table, use the same build
and run the following from the repository root in a fresh shell. Select
`full` or `capped`, set the thread count and adjust the CPU IDs for your
machine. Run the two commands in reverse order on alternate pairs.

```bash
problem=theta4
scope=capped
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false
export LC_ALL=C SDPA_STATE_DIGEST=1
unset SDPA_GPU SDPA_GPU_SHARE SDPA_GPU_MIN_N SDPA_GPU_TRACE
cores=0,2,4,6,8,10,12,14
run_dir=$(mktemp -d)
xz -dc "SDPLIB/data/$problem.dat-s.xz" > "$run_dir/input.dat-s"
params=param.sdpa
if [ "$scope" = capped ]; then
  params="$run_dir/six.sdpa"
  sed '1s/^[0-9][0-9]*/6/' param.sdpa > "$params"
fi
/usr/bin/time -p env SDPA_GPU=0 taskset -c "$cores" ./sdpa_dd \
  -ds "$run_dir/input.dat-s" -p "$params" -o "$run_dir/cpu.out"
/usr/bin/time -p taskset -c "$cores" ./sdpa_dd \
  -ds "$run_dir/input.dat-s" -p "$params" -o "$run_dir/hybrid.out"
grep 'stateDigest' "$run_dir/cpu.out" "$run_dir/hybrid.out"
```

### Earlier RTX 3080 measurements

The [earlier timings](gpu/rtx3080-paired.tsv) used revision `c7cf681`
with eight pinned performance cores on the same system.
The TSV has six balanced rounds per problem with three modes: CPU-only,
the now-removed automatic cutoff, and explicit GPU participation
(`SDPA_GPU=1`, equivalent to the current hybrid mode).
Wall time includes starting the solver and reading the input. `theta4` and
`theta5` use the repository parameters unmodified, with no added iteration
cap; `theta6` changes only the iteration limit to six. In the TSV,
`full_solve` means a run to solver termination, not a certificate of
optimality: the uncapped runs ended with `pFEAS`.

All modes matched on the reported objectives and feasibility errors,
iteration count, phase, and final-state digest. On the automatic probes,
GPU work was seen in the first two factorizations for all three problems;
subsequent trace lines reported CPU-only because the GPU rate estimate
was 0.97×, 0.97× and 0.98× the CPU rate, respectively. These estimates are
from the diagnostic runs, not a separate timing of the device in isolation.

### CUDA revision comparison

The [paired measurements](gpu/rtx3080-revisions.tsv) compare clean
builds of `d482b85` (labelled `main`) and `11393fd` (labelled `branch`)
on the same i9-13900 and RTX 3080 using the compiler, flags and pinned
cores above. Both binaries ran separately, with four alternating pairs
per case. The default comparison uses each revision's own GPU policy;
the CPU-only comparison sets `SDPA_GPU=0` for both. Six-iteration probes
were excluded from timing, and tracing was disabled for the timed runs.

| Input and mode | Previous median | Updated median | Median paired saving |
|---|---:|---:|---:|
| theta4, default, 60 iterations | 10.226 s | 7.100 s | 30.6% |
| theta5, default, first 6 iterations | 3.367 s | 2.191 s | 35.1% |
| theta4, CPU only, first 6 iterations | 0.990 s | 0.803 s | 18.8% |

These are elapsed process times, not times to certified optimality.
All runs ended in `pFEAS`. The updated build was faster in all four pairs
for each case, and the reported objectives, feasibility errors, iteration
counts and final-state digests matched within each case.

Separate instrumented runs compared both DD words of every entry in
`X`, `y` and `Z` after each completed iteration, byte for byte. The two
revisions agreed with each other and with the updated CPU-only run on
theta4 (60 iterations), theta5 (50) and theta6 (6). The updated default
used the RTX 3080 in all three tests. With CUDA devices hidden, the
six-iteration theta4 probe matched the explicit CPU-only result.
The reproducibility battery with `SDPA_GPU_MIN_N=1 SDPA_GPU_SHARE=0.5`
also matched all 13 reference digests across 50 runs.
