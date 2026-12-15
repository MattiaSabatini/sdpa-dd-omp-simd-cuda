# sdpa-dd-omp-simd-cuda

[sdpa-dd-omp-simd](https://github.com/MattiaSabatini/sdpa-dd-omp-simd) with optional support for
NVIDIA GPUs. In a build configured with `--enable-cuda`, a CUDA GPU can share with the CPU the
largest dense Cholesky factorisations of each iteration, above all that of the Schur complement
matrix. **CUDA builds use the GPU by default** for eligible work. Set `SDPA_GPU=0` for CPU-only
execution. Which is faster depends on the CPU, GPU and problem size. The measured rates balance
the work between the CPU and GPU; they no longer disable GPU participation.
Built without `--enable-cuda`, or run on a machine without an NVIDIA GPU, it is
sdpa-dd-omp-simd. See [How the GPU support works](#how-the-gpu-support-works).

Like sdpa-dd-omp-simd, it is a faster build of the double-double SDP solver **sdpa-dd**. It
returns the same results as
[sdpa-dd-omp](https://github.com/Canonical111/sdpa-dd-omp), the reproducible OpenMP fork it is
built on: every final iterate is identical, at any thread count. sdpa-dd-omp, in turn, gives
the same optimal values as the original [nakatamaho/sdpa-dd](https://github.com/nakatamaho/sdpa-dd),
but not identical iterates: the original's threaded runs change from run to run in the last
digits.

On full solves of SDPLIB problems sdpa-dd-omp-simd is **2.2–3.0×** faster than sdpa-dd-omp on
CPUs with AVX2 and **2.6–3.6×** on CPUs with AVX-512, and up to **4.6×** with the FMA build. The
gain grows with problem size. The speed comes from SIMD (AVX2 and AVX-512) kernels for the two
regions that dominate dense problems: the Schur-complement assembly (formula F3) and the dense
Cholesky factorisation. Each vector lane repeats QD's scalar double-double operations on its own
element, so no rounding changes. This repository keeps all of that and adds the GPU on top.

The sibling repositories [sdpa-qd-omp-simd](https://github.com/MattiaSabatini/sdpa-qd-omp-simd)
and [sdpa-gmp-omp-inline](https://github.com/MattiaSabatini/sdpa-gmp-omp-inline) do the same as
sdpa-dd-omp-simd for the quad-double and the arbitrary-precision (GMP) solvers.

## Lineage

| | Repository | What it adds |
|---|---|---|
| 1 | [nakatamaho/sdpa-dd](https://github.com/nakatamaho/sdpa-dd) `6eaad8d` | SDPA in double-double arithmetic (QD library, ~32 significant digits) |
| 2 | [Canonical111/sdpa-dd-omp](https://github.com/Canonical111/sdpa-dd-omp) `ba78286` | Threads the dominant regions with results independent of the thread count; input, exit-status and robustness fixes. Its documentation is kept unchanged in [README.sdpa-dd-omp.md](README.sdpa-dd-omp.md), [INSTALL.md](INSTALL.md), [BENCHMARKS.md](BENCHMARKS.md) and [doc/technical.pdf](doc/technical.pdf). |
| 3 | [MattiaSabatini/sdpa-dd-omp-simd](https://github.com/MattiaSabatini/sdpa-dd-omp-simd/tree/35e6655) | CPU solver changes through `35e6655`, including the updates listed under [Changes](#changes) |
| 4 | **this repository** | Optional CUDA support (`--enable-cuda`) |

## How the GPU support works

### Which part runs on the GPU

On dense problems, each iteration of SDPA's interior-point method spends most of its time in two
steps, which the solver reports as `Make bMat` and `Cholesky bMat`:

1. **Make bMat** assembles the Schur complement matrix B, of order m (the number of constraints),
   from the problem data and the current iterate.
2. **Cholesky bMat** factorises B = L·Lᵀ. Its cost grows with m³, so it dominates as m grows: on
   the SDPLIB problems theta3 (m = 1106) to theta6 (m = 4375) it took from 68% to 92% of the
   solve time on the test laptop.

The GPU build sends only the second kind of work to the GPU: the dense Cholesky factorisations
computed by MPLAPACK's `Rpotrf`. That is the factorisation of B and, in problems whose X and Z
have dense blocks of order 1024 or more, the factorisations of those blocks. Everything else,
the assembly of B included, stays on the CPU, with the SIMD kernels of sdpa-dd-omp-simd. When B
is sparse enough for the sparse Cholesky route, the GPU is not used.

### One factorisation, step by step

`Rpotrf` factorises an n × n matrix in block columns of 64. At each step, with k columns already
finished and R rows below the current block:

| Part of the step | Work, in double-double multiply-adds | Where it runs |
|---|---|---|
| Update and factorise the 64 × 64 diagonal block (`Rsyrk`, `Rpotrf2`) | about 64·64·k/2 | CPU |
| Update the R rows below it: `C = C − A·Bᵀ`, with A the R × k finished part of those rows and B the 64 × k finished part of the block | R·64·k: the bulk of the work | **split by rows between CPU and GPU** |
| Solve the 64 columns of the panel against the new diagonal block (`Rtrsm`) | about R·64·32 | CPU |

The rows of the update do not depend on each other, so they can be divided freely: the GPU takes
the last g rows, the CPU the other R − g. The GPU's work is queued before the CPU starts on the
diagonal block, so the two sides work at the same time; the CPU waits for the GPU's rows before
the panel solve.

The GPU keeps its own copy of the whole matrix during the factorisation. For each step it
receives the rows it is to update and the 64 × k multipliers `T = −B`, formed on the host
together with a mask of the zero entries; when the step is done it sends those rows back. Each
finished panel is sent to it once, as soon as the panel solve has produced it, while the CPU goes
on. In all, the matrix crosses the PCIe bus about three times per factorisation. The copy takes
16·n² bytes of GPU memory: 0.3 GB for n = 4375, 1.6 GB for n = 10,000. If it does not fit, the
factorisation runs on the CPU.

### When the GPU is used

There are two modes in a CUDA build:

```bash
# Default: CPU + GPU on eligible work
/usr/bin/time -p ./sdpa_dd -ds problem.dat-s -p param.sdpa -o gpu.out
# CPU only, with the same binary and input
/usr/bin/time -p env SDPA_GPU=0 ./sdpa_dd -ds problem.dat-s -p param.sdpa -o cpu.out
```

Use the same thread count for both modes and compare the elapsed time over
several runs, alternating their order. A faster GPU, larger dense blocks or
more work per transfer can favour the hybrid mode; a fast CPU, small problems
or a shared laptop power budget can favour CPU-only execution.

The hybrid mode works as follows:

1. **Build.** Only a build configured with `--enable-cuda` contains the GPU code.
2. **Start of the run.** The GPU is used only if the CUDA runtime finds a device and `SDPA_GPU`
   is not `0`. Without a GPU, or without the NVIDIA driver, the binary runs on the CPU and prints
   nothing about it.
3. **Each factorisation.** Matrices of order below 1024 (`SDPA_GPU_MIN_N`) stay on the CPU: for
   them, transfers and kernel launches would cost more than the GPU could save. So does a matrix
   that does not fit in the GPU's memory.
4. **Each step.** A step whose update has fewer than a million multiply-adds (R·64·k < 10⁶) is
   done by the CPU alone.
5. **Measuring.** Until three steps have been measured, every step with enough work (at least
   10⁷ multiply-adds in half of its rows) gives half of its rows to each side. Both sides then
   work at the same time on rows of the same length, so their speeds in rows per second compare
   directly, and the CPU's speed already includes whatever the GPU costs it: on a laptop the two
   share one power and cooling budget. The ratio ρ = GPU speed / CPU speed is a running average,
   weighted by the work of each step, in which older steps fade out.
6. **Splitting.** Each step gives the GPU the number of rows that makes both sides
   finish together, counting the diagonal block, which only the CPU computes:
   g = (t_diag · v_cpu / W + R) · ρ / (1 + ρ), where t_diag is the time of the last diagonal
   block, v_cpu the CPU's speed in multiply-adds per second and W = 64·k the work per row. Fewer
   than 64 rows are not worth sending, except on one such step in eight, which keeps the
   measurement up to date; if fewer than 32 rows would stay on the CPU, the GPU takes them all.
   The measurement goes on for the whole run, so the split follows the GPU and the CPU as they
   heat up or slow down.
7. **Errors.** After a CUDA error the rows of that step are computed again on the CPU, from the
   host copy, which the GPU's rows have not yet overwritten, and the GPU is not used again.

For tuning, `SDPA_GPU_SHARE=f` overrides the measured split with a fixed
fraction of eligible rows. It does not override `SDPA_GPU=0`.

### Why the results do not change

Each element of the update is computed by exactly one side, from the same inputs, and both sides
compute it the same way:

- the multipliers `T = −B` and their zero mask are formed on the host, once, for both sides;
- the GPU kernel (`dd_madd` in [`mplapack/dd_gpu.cu`](mplapack/dd_gpu.cu)) runs the binary64
  operations of one CPU lane, in the same order of l = 0, 1, …, k−1, as the CPU's SIMD kernel
  and QD's scalar code do;
- the only fused operation is the exact error of the product of the two high words, an `fma` on
  the GPU as the `fmsub` of the CPU kernel; every other device operation is a `_rn` intrinsic,
  which the compiler never fuses or reorders, and the device code is compiled with
  `-fmad=false` as well;
- every finished panel is on the GPU before a later step reads it.

So the split only decides which side computes an element, and the final iterate, with its
`SDPA_STATE_DIGEST`, is the same for any split, and the same as without the GPU. How this was
checked: [Reproducibility](#reproducibility).

### Which GPUs help

A double-double multiply-add is made of about twenty binary64 (FP64) operations, so what counts
is the GPU's FP64 speed. Data-centre GPUs such as the NVIDIA V100, A100 and H100 run FP64 at half
their single-precision rate; consumer and laptop GPUs at 1/32 or 1/64 of it, which on many of
them is less than a multi-core CPU with AVX2 or AVX-512 delivers in this code. The hybrid update
can still benefit from overlapping CPU and GPU work, but CPU-only can be faster on some machines.

### Measured on a laptop GPU

On the test laptop (Intel Core i7-1065G7 with 4 cores, GeForce MX350, compute capability 6.1) the
GPU measured about 0.5–0.9 times the speed of the four CPU cores. In the hybrid mode
(`SDPA_GPU=1` at the time), from theta4 (m = 1949) to theta6 (m = 4375) it computed
30–52% of the rows. On theta4 and theta5 it cut the Cholesky time by 11–13%, but the phases that
run on the CPU alone slowed down, because CPU and GPU share the laptop's power and cooling, and
full solves were 7–8% faster (medians of runs started at the same temperature). That is less
than this laptop's run-to-run spread, and the single round of theta6 settled nothing
([raw rows](bench/repro/results/gpu/sweep.tsv)). theta3 (m = 1106) stays below the work at which
rows go to the GPU. The GPU support has not yet been measured on a data-centre GPU.

### Measured on a GeForce RTX 3080

On an Intel Core i9-13900 and a GeForce RTX 3080 (10 GiB), the default hybrid
mode saved **14.7–30.3%** on three SDPLIB problems run to solver termination
with eight threads. **Short runs can favour the CPU.** On theta4, the hybrid
mode lost every six-iteration comparison at 8 and 24 threads, but won every
comparison at 60 iterations.

| Problem | Threads | Iterations | CPU only | CPU + GPU | Paired time saved | Hybrid wins |
|---|---:|---:|---:|---:|---:|---:|
| theta4 | 8 | 60 | 8.435 s | 7.203 s | 14.7% | 6/6 |
| theta5 | 8 | 50 | 23.868 s | 18.024 s | 24.4% | 6/6 |
| theta6 | 8 | 55 | 72.009 s | 50.291 s | 30.3% | 6/6 |
| theta4 | 24 | 60 | 9.956 s | 8.909 s | 10.7% | 6/6 |
| theta4 | 8 | 6 (capped) | 0.817 s | 0.867 s | −5.5% | 0/12 |
| theta4 | 24 | 6 (capped) | 0.904 s | 0.963 s | −7.2% | 0/12 |

Both modes used the same CUDA binary (`ee28923`): `SDPA_GPU=0` versus the
default. Times are median wall times per process. Savings are the median
of the percentage saved in each pair, not the percentage difference between
the two medians. The capped rows are independent repeats of the initial
six-pair tests. Compare both modes on a representative run, not just its
first few iterations.

All three problems stopped at `pFEAS`, not a certified optimum. For each
problem and iteration limit, objectives, feasibility errors, iteration
counts and final-state digests matched. In separate checks, both words of
every double-double entry in `X`, `y` and `Z` matched byte for byte after
each completed iteration.

[Thread scaling and reproduction details](bench/repro/results/README.md#rtx-3080-paired-benchmark)
· [Individual paired timings](bench/repro/results/gpu/rtx3080-scaling.tsv)

## Installation

### Requirements

| Component | Debian/Ubuntu package | Tested versions | Notes |
|---|---|---|---|
| GCC (C and C++, with OpenMP) and GNU make | `build-essential` | GCC 9.4, 13.3 and 15.2 (15.2 on Ubuntu 26.04, CI); make 4.2.1 | Clang builds it too; the results were checked with GCC only |
| Autotools: autoconf, automake, libtool | `autoconf automake libtool` | autoconf 2.69, automake 1.16.1, libtool 2.4.6 (Ubuntu 20.04); Ubuntu 26.04's (CI) | This repository ships no `configure`; `autoreconf -fi` generates it |
| QD 2.3.23 | bundled | — | Built automatically by `configure` |
| SPOOLES 2.2 | bundled | — | Built automatically |
| xz, Python 3 (optional) | `xz-utils`, `python3` | xz 5.2.4, Python 3.8 | Only for the [reproducibility check](#reproducibility) |
| CUDA toolkit (optional) | NVIDIA's packages, or `cuda-nvcc` and `cuda-cudart-dev` from conda ([how](#build-with-gpu-support)) | CUDA 12.6 (local), 12.4 (CI) | Only for `--enable-cuda`; at run time an NVIDIA driver, and no toolkit, is needed to use the GPU |

### Quick install (Debian/Ubuntu)

```bash
sudo apt-get update
sudo apt-get install -y build-essential autoconf automake libtool
git clone https://github.com/MattiaSabatini/sdpa-dd-omp-simd-cuda.git
cd sdpa-dd-omp-simd-cuda
bash .claude/skills/install-sdpa-omp/scripts/install.sh
```

The script checks that every tool is there, runs `autoreconf`, configures with OpenMP, builds,
solves `example1` and checks that the OpenMP runtime is linked. It ends with `DONE`, or with
`FATAL` and the log of the step that failed. It makes the generic build described below; the
binary is `./sdpa_dd`. Options: `--cuda` adds GPU support (see
[Build with GPU support](#build-with-gpu-support)); `--prefix DIR` also copies the binary to
`DIR/bin`; `--serial` builds without OpenMP.

### The same build by hand

Generic binary, for any machine sdpa-dd-omp supports. On x86-64 it picks the AVX-512 or AVX2
kernels at run time when the CPU has them:

```bash
autoreconf -fi
./configure --enable-openmp=yes --enable-fp-contract=off
make -j"$(nproc)"
```

- `autoreconf -fi` generates `configure`. Run it again after every `git pull`.
- `--enable-openmp=yes` builds the threaded solver.
- `--enable-fp-contract=off` (already the default here) stops the compiler from fusing
  multiplications and additions in the double-double code. Some compilers do that by default
  (GCC 15 on Ubuntu 26.04 targets x86-64-v3); with `=fast` or `=default` the results would
  depend on the compiler.
- `make -j"$(nproc)"` compiles on all cores. It has nothing to do with the number of threads
  the solver uses (see [Usage](#usage)).

Fastest CPU build: **x86-64 with FMA only** (Intel Haswell 2013+, AMD Piledriver 2012+). On a CPU
without FMA it stops with an illegal-instruction error; it never gives a different answer. On
aarch64 use the generic build, which already uses FMA there.

```bash
autoreconf -fi
./configure --enable-openmp=yes --enable-fp-contract=off --enable-qd-fma=gnu \
            CXXFLAGS="-g -O2 -mfma" CFLAGS="-g -O2 -mfma"
make -j"$(nproc)"
```

`--enable-qd-fma=gnu` and `-mfma` let the bundled QD and the solver use the CPU's FMA
instruction where QD's algorithms call for one. If you override `CXXFLAGS` or `CFLAGS` in other
ways, see [custom compiler flags](doc/verification.md#custom-compiler-flags).

### Build with GPU support

With the CUDA toolkit installed, the install script does it in one line:

```bash
bash .claude/skills/install-sdpa-omp/scripts/install.sh --cuda
```

It finds `nvcc` (under `CUDA_HOME`, on `PATH` or in `/usr/local/cuda`), builds with
`--enable-cuda`, checks that the GPU code and the static CUDA runtime are in the binary and, if
the machine has a GPU, runs the GPU kernel test described below; it ends with `DONE`. Without the
toolkit it stops and says how to install it. One way, which needs no administrator rights, is
conda:

```bash
conda create -n cuda -c nvidia/label/cuda-12.6.3 cuda-nvcc cuda-cudart-dev
export CUDA_HOME="$(conda info --base)/envs/cuda"
```

By hand, the same build is:

```bash
autoreconf -fi
./configure --enable-openmp=yes --enable-cuda
make -j"$(nproc)"
```

- `nvcc` must be on `PATH`, or set `CUDA_HOME` to the toolkit's directory.
- The CUDA runtime is linked statically, so the binary also runs on a machine without a GPU or
  without the NVIDIA driver, on the CPU only, with the same results.
- The device code is built for compute capabilities 6.1 to 9.0, plus PTX for newer GPUs. To
  build for one GPU only, which compiles faster, pass for example
  `--with-cuda-gencode="-gencode arch=compute_86,code=sm_86"` (with the script, set
  `CUDA_GENCODE="-gencode arch=compute_86,code=sm_86"`).
- `--enable-cuda` needs `--enable-fp-contract=off`, the default. The
  [RTX 3080 benchmark](bench/repro/results/README.md#rtx-3080-paired-benchmark)
  also used the FMA build above.

To check that the GPU computes the same bits as the CPU on your machine:

```bash
g++ -O2 -fopenmp -ffp-contract=off -I mplapack -I external/i/QD/include \
    tests/dd_gpu_check.cpp mplapack/dd_gpu.o -L external/i/QD/lib -lqd \
    $(sed -n 's/^CUDA_LIBS = //p' Makefile) -o dd_gpu_check
./dd_gpu_check --require-gpu                        # ends with "400 cases, 0 different"
```

To verify GPU participation, run a problem with `SDPA_GPU_TRACE=1`: it
prints the share of rows computed by the GPU in each hybrid factorisation.

### Check the installation

```bash
./sdpa_dd -ds example1.dat-s -o example1.out -p param.sdpa
grep -E 'phase.value|objValPrimal' example1.out     # pdOPT and -4.1899999999999999e+01
ldd sdpa_dd | grep gomp                             # a libgomp line: OpenMP is linked
nm -C sdpa_dd | grep -c 'dd_simd::.*avx2'           # more than 0: the SIMD kernels are compiled in
nm -C sdpa_dd | grep -c 'Rpotrf_lower_gpu'          # GPU build only: more than 0
```

If the SIMD line prints 0, the build runs the scalar loops: the same results, without the
speed-up. Whether the CPU can use the kernels is decided at run time. To check that the results
are identical, see [Reproducibility](#reproducibility).

### macOS and other notes

- **macOS:** `brew install gcc autoconf automake libtool`, then the same script; it uses
  Homebrew's GCC, because Apple clang has no OpenMP. The script was verified on Apple Silicon
  for sdpa-dd-omp; the changes of this repository have not been run on macOS. The SIMD kernels
  are x86-64 only, so Apple Silicon runs the scalar loops; CUDA is not available there.
- [INSTALL.md](INSTALL.md) is sdpa-dd-omp's installation guide, kept unchanged, with
  troubleshooting and the choice of thread count. Its "short version" clones sdpa-dd-omp: to
  install this repository, clone it as above; the rest applies as written.

## Usage

```bash
OMP_NUM_THREADS=4 ./sdpa_dd -ds problem.dat-s -o problem.out -p param.sdpa
```

Input, output and parameter files are as for sdpa-dd-omp. Set `OMP_NUM_THREADS` to the number of
physical cores; more threads were slower in our tests. Optional environment variables:

| Variable | Effect |
|---|---|
| `SDPA_SIMD=0` | Use the original scalar loops (same results, slower) |
| `SDPA_SIMD=2` | Use AVX2 at most, even on an AVX-512 CPU |
| `SDPA_GEMM_TILES=0` | Compute the Cholesky trailing update one column at a time, without register tiles (same results, slower) |
| `SDPA_STATE_DIGEST=1` | Print a 64-bit hash of every bit of the final iterate, to compare runs and builds |
| `SDPA_F3_CHECK=1` | Recompute every SIMD-computed F3 entry with the scalar code and abort on any difference (slow; for testing) |
| `SDPA_GPU=0` | GPU build: never use the GPU |
| `SDPA_GPU=1` or unset | Use CPU and GPU for eligible work in a CUDA build |
| `SDPA_GPU_SHARE=f` | Give the GPU a fixed fraction `f` (0 to 1) of the rows of every step instead of the measured split |
| `SDPA_GPU_MIN_N=n` | Smallest matrix order whose Cholesky factorisation may use the GPU (default 1024) |
| `SDPA_GPU_DEVICE=i` | CUDA device to use (default 0) |
| `SDPA_GPU_TRACE=1` | One line per GPU-shared factorisation on stderr (`2`: one line per block step) |

## Changes

On top of sdpa-dd-omp `ba78286`; the source explains, next to each change, why it cannot alter a
result:

- `SDPA_STATE_DIGEST` and a reproducibility battery in [`bench/repro/`](bench/repro/).
- Bug fix: keep `-ffp-contract=off` when flags are overridden at make time; configure passes
  target flags such as `-mfma` to the bundled QD.
- Exact shortcut in `calF3` for ±1 constraint coefficients.
- AVX2 kernel for the double-double axpy in the Cholesky updates (`Rgemm`, `Rsyrk`).
- AVX2 kernels for the Cholesky panel solve (`Rtrsm`).
- Dense F3 Schur-complement entries computed four at a time with AVX2.
- AVX-512 versions of the Cholesky kernels.
- Dense F3 entries computed eight at a time with AVX-512.
- Step-length eigenvalues computed on several threads, one (side, block) pair per thread.
- Cholesky trailing update (`Rgemm`) computed by register tiles of 4 rows × 4 columns with AVX2.
- The CPU kernels from [the DD update](https://github.com/MattiaSabatini/sdpa-dd-omp-simd/tree/35e6655)
  group independent F3 entries by sparse length, vectorise contiguous lower-triangular
  forward substitution, pack four-column coefficient panels in the order they are read,
  and handle the last one to three rows inside the SIMD tile. These changes apply both
  in CPU-only solves and to work retained by the CPU during a shared solve. They do
  not change the CUDA arithmetic, the device-selection policy, or the build targets.
- The [four-column DD backward solve](https://github.com/MattiaSabatini/sdpa-dd-omp-simd/commit/7bb7871)
  vectorises independent column sums on the CPU without changing their accumulation order.
- Optional CUDA support for the dense Cholesky factorisations (`--enable-cuda`; see
  [How the GPU support works](#how-the-gpu-support-works)), with a test of the GPU kernel
  against QD's scalar statement ([`tests/dd_gpu_check.cpp`](tests/dd_gpu_check.cpp)) and a CI
  job for the GPU build.

CUDA support was introduced in `v7.1.3-omp.4-simd.2-cuda.1`; the later CPU
kernel updates require no changes to install commands or runtime settings.

All SIMD code is chosen at run time, so one binary runs on any x86-64 CPU. The accumulation
order is exactly that of sdpa-dd-omp; the parts threaded beyond it never split a sum.

## Results

**Default settings, previous vs updated solver.** On an i9-13900 with an RTX
3080, median wall time for `theta4` fell from **10.23 s to 7.10 s** over four
alternating pairs. Both revisions stopped at `pFEAS` after 60 iterations.
This compares the whole update, including CPU kernels and GPU policy, not
the GPU alone. See the [revision comparison](bench/repro/results/README.md#cuda-revision-comparison)
and the [same-binary CPU vs GPU comparison](#measured-on-a-geforce-rtx-3080).

**Earlier CPU kernel sync on the MX350.** These measurements predate the
backward solve and the new GPU default. The previous CUDA revision (`d482b85`)
and the port used the same compiler, bundled QD/FMA library, CUDA device code
and solver parameters. On WSL2 (Core i7-1065G7, GeForce MX350, CUDA 12.9),
the 763- and 318-variable NPA solves reached `pdOPT` in 35 and 18 iterations.
Both DD words of every entry of `X`, `y` and `Z` were compared byte for byte
after every iteration. The old and new binaries agreed with the GPU disabled,
with the old automatic dispatch, and with fixed GPU shares of 0.5 and 1 (minimum order
lowered to 1). The forced settings were confirmed to run device work. A separate
six-iteration `theta4` check also matched with the old automatic dispatch and actual
GPU work. The GPU kernel passed 400 scalar comparisons; the CPU edge-tile
test passed all 240 cases, including output padding.

On the 763-variable NPA instance (below the default GPU threshold), the
one-thread CPU run went from 7.66 to 7.32 s; at four threads the automatic
run was faster in both series. This does **not** establish a GPU speed-up.
With a fixed half share the updated solver won only six of twelve pairs.
On the 318-variable NPA the half-share medians were 0.568 and 0.552 s.
On the larger `theta4` check with the old automatic dispatch, the median was 17.4% slower
in the first series and 2.5% faster in the repeat; the updated binary won
only four of the twelve pairs overall. Check both modes on your own hardware.

[Paired solver wall times](bench/repro/results/gpu/cpu-sync-mx350.tsv)
exclude model construction, trace collection and warm-ups. Both binaries
used GCC 9.4, FMA and the same CUDA toolkit; each ran separately, pinned to
one hardware thread per core. The first series used four alternating pairs;
the additional series for the 763-variable default and half-share modes and
the six-iteration `theta4` check used eight balanced pairs each. In the data,
`off` disables the GPU, `auto` denotes the historical automatic mode, and `half` / `all`
request 50% / 100% of eligible update rows with `SDPA_GPU_MIN_N=1`.

Full solves on the CPU at 4 threads, median of 3 interleaved runs, Intel Core i7-1065G7
(AVX-512). The AVX2 rows are the same binary with `SDPA_SIMD=2`, which is what a CPU without
AVX-512 runs:

| Solver | theta2 (m = 498) | truss8 (m = 496) | theta3 (m = 1106) |
|---|---:|---:|---:|
| nakatamaho/sdpa-dd `6eaad8d` | 10.91 s | 15.68 s | 77.41 s |
| sdpa-dd-omp `ba78286` | 6.36 s | 9.63 s | 66.40 s |
| **sdpa-dd-omp-simd**, generic build, AVX2 | **2.45 s (2.60×)** | **4.36 s (2.21×)** | **22.51 s (2.95×)** |
| **sdpa-dd-omp-simd**, generic build, AVX-512 | **2.20 s (2.89×)** | **3.68 s (2.62×)** | **18.71 s (3.55×)** |
| **sdpa-dd-omp-simd**, FMA build, AVX-512 | **1.81 s (3.51×)** | **3.24 s (2.97×)** | **14.40 s (4.61×)** |

Speed-ups are relative to sdpa-dd-omp. nakatamaho/sdpa-dd is not reproducible when threaded: its
iteration count and final objective change from run to run. Details, the FMA build with AVX2, the
effect of each commit and the AVX-512 measurements: [doc/performance.md](doc/performance.md).

The table was measured before the step-length eigenvalues were threaded; that change gains a
further 1.03–1.29× on full solves at 4 threads
([measurements](doc/performance.md#threaded-step-length-eigenvalues)). The register tiles in the
Cholesky update gain another 1.05–1.06× on theta3 and theta4
([measurements](doc/performance.md#register-tiles-in-the-cholesky-update)). For the GPU, see
[Measured on a laptop GPU](#measured-on-a-laptop-gpu).

## Reproducibility

On 13 problems (11 from SDPLIB plus two fixtures), at 1, 2 and 4 threads with repeated runs, the
generic build on every SIMD path (scalar, AVX2, AVX-512) and the FMA build on AVX2 and AVX-512
give the same final-state digest as sdpa-dd-omp `ba78286`. `SDPA_F3_CHECK` compared the 80.2 million
SIMD-computed F3 entries of 11 SDPLIB problems with the scalar code, at both vector widths: no
difference. To check a build on your own machine:

```bash
bench/repro/repro_check.sh ./sdpa_dd mine.tsv
python3 bench/repro/compare_digests.py bench/repro/results/ref.tsv mine.tsv
```

With the GPU build on the GeForce MX350, the same battery gives the same digests with the GPU
off, with the GPU computing half of the rows of every trailing update and with the GPU computing
all of them (`SDPA_GPU_MIN_N=1`, so that every dense Cholesky factorisation uses it, however
small). [`tests/dd_gpu_check.cpp`](tests/dd_gpu_check.cpp) finds no difference between the GPU
kernel and QD's scalar statement in 400 cases, and in the timing sweep each problem gave one
digest with the GPU off and on. Raw rows: [`bench/repro/results/gpu/`](bench/repro/results/gpu/).

When you report results, record the commit of this repository and the build (generic or FMA,
with or without `--enable-cuda`). Because the results are the same, a run can be reproduced with
any of these builds, with or without a GPU, and with sdpa-dd-omp itself.

Why each change leaves the results unchanged, the full tables, platform support and limits:
[doc/verification.md](doc/verification.md).

## Licence

This is free software, distributed under the GNU General Public License, version 3 or (at your
option) any later version ([LICENSE](LICENSE)). It comes with **no warranty**; see the licence
texts.

| Component | Licence | Where |
|---|---|---|
| Files added by this repository and by sdpa-dd-omp-simd: `sdpa_f3simd.inc`, `mplapack/dd_simd.h`, `mplapack/dd_gpu.h`, `mplapack/dd_gpu.cu`, `mplapack/Rpotrf_gpu.cpp`, `tests/dd_simd_check.cpp`, `tests/dd_gpu_check.cpp`, `bench/repro/` | GNU GPL, version 3 or (at your option) any later version | [LICENSE](LICENSE) and each file's header |
| SDPA sources (`sdpa_*.cpp/.h`) and the other scripts in `bench/` and `tests/` | GNU GPL, version 2 or (at your option) any later version, which allows distribution under version 3 | [COPYING](COPYING) (text of version 2) and each file's header |
| MPLAPACK (`mplapack/`) | 2-clause BSD | each file's header |
| QD 2.3.23 (bundled source archive, built at configure time) | BSD-LBNL | `COPYING` inside `external/qd/download/qd-2.3.23.tar.gz` |
| SPOOLES 2.2 (bundled source archive) | public domain | inside `external/spooles/download/` |
| SDPLIB test problems (`SDPLIB/`): test data only, not linked into the solver | GNU GPL version 3 | [SDPLIB/LICENSE](SDPLIB/LICENSE) |
| CUDA runtime (`libcudart_static`), linked into the GPU build only | NVIDIA's own licence (CUDA Toolkit EULA) | not included in this repository, which distributes source code only |

A binary built with `--enable-cuda` contains NVIDIA's CUDA runtime, which is not free software.
Building and using such a binary is unrestricted; before distributing one, check that both the
GPL and NVIDIA's licence allow it.

As GPLv2 §2(a) requires, every source file changed here carries a dated notice naming its own
licence; sdpa-dd-omp's checker (`bash .github/check_notices.sh .`) enforces this in CI. Copyright
in the original code stays with the SDPA Project, Maho Nakata and the sdpa-dd-omp authors.
Changes to existing files are contributed under the licence of the file they are in.
