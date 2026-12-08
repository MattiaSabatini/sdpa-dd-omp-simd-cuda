---
name: install-sdpa-omp
description: Build, verify and install the sdpa-dd-omp / sdpa-gmp-omp / sdpa-qd-omp SDP solvers from source on Linux or macOS. Use when the user asks to install, build, compile or set up this solver (or its sibling forks), or when a build of it has failed.
---

# Installing the sdpa-*-omp solvers

These are OpenMP-threaded forks of the SDPA multiprecision SDP solvers. Every instruction
here was verified by execution on Ubuntu x86-64 and macOS Apple Silicon; the traps listed
below are real failures that were hit, not hypotheticals.

## Standard procedure

From the repository root:

```bash
bash .claude/skills/install-sdpa-omp/scripts/install.sh            # auto-detects the solver
bash .claude/skills/install-sdpa-omp/scripts/install.sh --prefix ~/.local   # also installs
bash .claude/skills/install-sdpa-omp/scripts/install.sh --serial   # no-OpenMP build
bash .claude/skills/install-sdpa-omp/scripts/install.sh --cuda     # sdpa-dd-omp-simd-cuda: GPU build
```

`--cuda` (only in sdpa-dd-omp-simd-cuda) needs the CUDA toolkit: `nvcc` on `PATH` or
`CUDA_HOME` set. Without one, the script stops and prints a conda command that installs it.
After the build it checks that the GPU code and the static CUDA runtime are in the binary and,
when a GPU is present, runs `tests/dd_gpu_check.cpp`, which must report no difference between
the GPU kernel and QD's scalar arithmetic. `CUDA_GENCODE="-gencode arch=compute_86,code=sm_86"`
builds for one GPU only, which compiles faster. The `--cuda` path was verified on Ubuntu 20.04
under WSL2 with CUDA 12.6 from conda, not on macOS, where CUDA does not exist.

(That path is where this skill is packaged inside each fork repository. If the skill was
loaded from somewhere else, run the `scripts/install.sh` that sits next to this SKILL.md.)

The script validates its arguments and required tools, auto-detects dd/gmp/qd from
`configure.ac` (and refuses a solver/repository mismatch), resolves the right compiler, applies
the SPOOLES rescue when needed, **verifies OpenMP linkage matches what was requested**, and
solves the bundled example, checking the objective (≈ −4.19e+01). It starts every build
from `make clean`, so switching between OpenMP and `--serial` (or changing compilers) in
the same checkout is safe. Logs go to a temporary directory (named in every FATAL
message); installer logs, the downloaded QD source and the QD build cache all stay outside
the solver checkout (QD is sha256-verified, cached under `~/.cache/sdpa-omp/` keyed by
architecture and GCC version), though autotools may refresh the tracked files listed under
"Facts" below. `DONE` is printed only after
every requested operation — including `--prefix` installation — has succeeded. Treat its
FATAL messages as authoritative — each names the trap it corresponds to.

To install a sibling solver, clone it first (they are separate repositories):
`git clone https://github.com/Canonical111/sdpa-{dd,gmp,qd}-omp.git`

## After installing

- Run with `OMP_NUM_THREADS=<physical cores>`; on a **two-socket** machine start at one socket's
  worth and measure before committing a long run, comparing one socket's physical-core count
  against the whole machine's with each run pinned to exactly the cores it should use. On Linux
  pin with `taskset -c <cores>` plus `OMP_PROC_BIND=true OMP_PLACES=cores`.
- **Hybrid CPUs: never count SMT threads, and benchmark P-only against P+E rather than assuming.**
  On this fork's own i9-13900K measurements (8P+16E) all 24 physical cores beat the 8 P-cores
  alone on the five-problem total, 71.9 s against 58.8 s — but that is one machine and one problem
  set, so measure yours. See BENCHMARKS.md for the per-problem columns.
- Verify a solve prints identical `Iteration =` and `objValPrimal` at 1 thread and N threads
  — these forks are trajectory-stable by design; upstream is not.
- BENCHMARKS.md in the repo has measured expectations per machine class.

## Troubleshooting (symptom → cause → action)

| symptom | cause | action |
|---|---|---|
| macOS: configure succeeds but binary has no gomp | `/usr/bin/gcc` is Apple clang: **silent serial build** | `brew install gcc`; the script refuses this state — never bypass that check |
| `c99: illegal option -- f` inside SPOOLES | upstream's `.POSIX:` Make.inc defaults CC to `c99` | script's SPOOLES rescue; if manual, also `mkdir -p external/i/SPOOLES/lib` before the `cp` |
| `storage size of 'TZ' isn't known` | strict toolchain hides `struct timezone` even under gcc | `-D_GNU_SOURCE` in SPOOLES CFLAGS (script does this) |
| link: `Graph_free`/`IV_entries` undefined | incomplete `spooles.a` from an earlier failed pass | delete SPOOLES `.o`s and rebuild it (script's rescue does) |
| qd: `config.sub ... failed` on arm64 | 2009 `config.guess` predates Apple Silicon | copy `config.guess`/`config.sub` from automake's share dir |
| qd macOS link: `operator<<(ostream&, qd_real)` undefined | Homebrew qd bottle is clang/libc++; g++ uses libstdc++ | build QD from source with the same GCC (script does; `QD_DIR` overrides) |
| qd: fixes vanish on retry | failed make re-untars SPOOLES over your edits | fix only after first failure, then `cp spooles.a libspooles.a` to satisfy the target |
| gmp macOS: GMP test-suite `Bus error: 10` | bundled GMP 6.2.1 predates arm64 | `--with-system-gmp` against `brew install gmp` (script does) |
| threaded run not faster | binary is serial, or threads unpinned/oversubscribed | check gomp linkage (qd is static: use `nm \| grep GOMP`, not ldd); pin cores |
| qd timings look worse with more threads *in old builds* | upstream's clock reported process CPU time | this fork fixes it; distrust any historical sdpa-qd self-reported timing |
| `--cuda`: `nvcc not found` | no CUDA toolkit on `PATH` | install one (the script prints a conda command) and set `CUDA_HOME` |
| `--cuda`: `libcudart_static.a not found` | toolkit without the static runtime | with conda, install `cuda-cudart-dev` (it brings `cuda-cudart-static`) |
| `--cuda`: GPU build never uses the GPU | the GPU measured slower than the CPU, or the matrices are below order 1024 | expected on most consumer GPUs; `SDPA_GPU_TRACE=1` shows the decision, `SDPA_GPU=1` forces the GPU |

## Facts worth knowing while assisting

- dd/gmp need `autoreconf -fi` (upstream ships no `configure`); qd tracks its `configure`.
  **In THIS repository (dd) `INSTALL` is tracked and `aclocal.m4` is not** — verified against
  `git ls-files`, not assumed from a sibling fork; check each fork's own tree before repeating
  this sentence there. So autoreconf's refresh of `INSTALL` is a working-tree change here,
  and on macOS the qd build replaces tracked `config.guess`/`config.sub`/`configure` with
  arm64-aware versions — the only working-tree changes a successful run leaves. Expected.
  If restoring them: first run `git diff` on each file and confirm its only changes are
  these generated refreshes — never blanket-restore, and never touch a file that also has
  pre-existing local edits; then `git checkout -- <file>` explicitly by name. Leave
  `aclocal.m4` and the qd config files alone before building again in the same tree.
- A serial build (`--serial`) is legitimate and CI-checked, not a failure mode.
- A `--cuda` build that runs on a machine without a GPU, or without the NVIDIA driver, runs on
  the CPU with the same results; that is by design (the CUDA runtime is linked statically).
- Expected example objective: dd/qd `-4.1899999999999999e+01`, gmp `-4.1900000000000000e+01`
  (gmp at its default 256-bit working precision).
- The three forks share design but not build systems; do not copy fixes across them blindly —
  SPOOLES lives at `external/spooles/work/internal` (dd, gmp) vs `spooles/build` (qd).
