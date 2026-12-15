# Verification

The claim of this repository is that it returns the same results as
[sdpa-dd-omp](https://github.com/Canonical111/sdpa-dd-omp) `ba78286`: every
final iterate (`xMat`, `yVec`, `zMat`, both doubles of every `dd_real`) is the same, at any thread
count, on every SIMD path. This page explains why each change cannot alter a result, how that was
checked, and how to check it on your own machine.

## Why each change leaves the results unchanged

No change alters the order in which anything is accumulated. Each SIMD lane repeats QD's scalar
sequence of operations on one independent element, and each thread added beyond sdpa-dd-omp
computes whole elements or whole blocks; nothing is summed across lanes or threads.

| # | Change | Why the result cannot change |
|---|---|---|
| 1 | `SDPA_STATE_DIGEST=1` prints a hash of every bit of the final iterate; `bench/repro/` holds the battery, the comparator and a timing harness | Read-only; the default output is unchanged |
| 2 | Keep `-ffp-contract=off` when `CXXFLAGS`/`CFLAGS` are overridden at make time (bug fix, see [below](#custom-compiler-flags)); configure passes target flags such as `-mfma` to the bundled QD | Restores the arithmetic the default build always had; the default build configures QD exactly as before |
| 3 | `calF3`: skip the `dd_real` product when a constraint coefficient is ±1 | For u = ±1, QD's product `u*z` equals `(u*z.hi + 0.0, u*z.lo + 0.0)` exactly, signed zeros included (derivation in the source) |
| 4 | AVX2 kernel for the `dd_real` axpy `C[i] += temp*A[i]` in `Rgemm` and `Rsyrk` | Each lane repeats QD's scalar operations; the only substitution is the exact product error by one `fmsub` instead of Dekker's split, which is exact too. The kernel is `noinline`, so its instructions stay under its own name and the CI guard can check them |
| 5 | AVX2 kernels for the Cholesky panel solve (`Rtrsm`): `B[i] -= temp*X[i]` and `B[i] = temp*B[i]` | As in 4, including QD's exact subtraction sequence |
| 6 | Dense F3 Schur-complement entries four at a time (`f3simd::avx2::calF3x4`) | Lanes are independent entries; each lane repeats `calF3` exactly |
| 7 | Eight-lane AVX-512 versions of the kernels of 4 and 5; the run-time dispatch becomes a level (scalar, AVX2, AVX-512) | Same lane-by-lane construction; only the vector width and the shuffles differ |
| 8 | Dense F3 entries eight at a time on AVX-512 CPUs (`f3simd::avx512::calF3x8`) | As in 6 |

Commit 9 adds a CI step that compares with the reference final states, and commit 10 this
documentation and the measured results; neither changes code.

A later commit threads a part that sdpa-dd-omp runs on one thread:

| Change | Why the result cannot change |
|---|---|
| Step-length eigenvalues: each (side, block) pair on its own thread (`StepLength::computeStepLength`) | Each block runs the serial operations of `Jal::getMinEigen` in workspaces of its own; the minimum over the blocks is taken afterwards in the original block order |

The [battery](#the-reproducibility-battery) was rerun on the threaded code: the same digests on
the generic build at every SIMD level and on the FMA build at AVX2 and AVX-512 (raw rows in
[`bench/repro/results/threading/`](../bench/repro/results/threading/)).

A later change computes the Cholesky trailing update (`Rgemm_NT_omp`) by register tiles:

| Change | Why the result cannot change |
|---|---|
| Register tiles of 4 rows × 4 columns kept in AVX2 registers for the whole `l` loop; `alpha*B` formed once per entry, with the same zero test on `B` | Every element of C receives `C += (alpha*B[j,l])*A[i,l]` for l = 0, 1, …, k−1, in that order, each by the lane operations of the axpy kernel of 4; only the loads and stores of C between two values of `l` are gone. Rows left over after the last whole tile use the scalar statement |

`SDPA_GEMM_TILES=0` keeps the column-by-column loop, so one binary can compare the two. The
battery gives the digests of `ref.tsv` with the tiles, at the default level and with
`SDPA_SIMD=2` (raw rows in [`bench/repro/results/tiles/`](../bench/repro/results/tiles/)).

The GPU build of this repository changes where the same update is computed, not what it
computes:

| Change | Why the result cannot change |
|---|---|
| The rows of each trailing update of `Rpotrf` (lower case) are split between the CPU and the GPU | Each element is computed by exactly one side, from the same inputs: `T = alpha*B` and its zero mask are formed on the host for both, and every finished panel is on the GPU before it is used. The GPU kernel (`dd_madd` in `mplapack/dd_gpu.cu`) runs the binary64 operations of one CPU lane in the same order of `l`, with the exact product error by one `fma`, as the CPU's `fmsub`, and every other operation as a `_rn` intrinsic, which the compiler never fuses (`-fmad=false` as well) |

The split is chosen at run time from measured speeds, so it can differ from run to run, but it
only decides which side computes an element: the result does not depend on it. The checks are
under [GPU checks](#gpu-checks).

The argument assumes that no binary64 product overflows, or underflows into the subnormal range.
That is far from the magnitudes an SDP produces, but it is an assumption.

## The reproducibility battery

[`bench/repro/repro_check.sh`](../bench/repro/repro_check.sh) runs 13 problems: 11 from SDPLIB
(`control1`, `control2`, `theta1`, `theta2`, `truss5`, `truss8`, `hinf1`, `qap5`, `arch0`,
`gpp100`, `mcp124-1`), the bundled `example1`, and sdpa-dd-omp's sparse-route `crossblock`
fixture. Each runs at 1, 2 and 4 threads, with one thread count repeated, and prints the
final-state digest.
[`compare_digests.py`](../bench/repro/compare_digests.py) then checks that each problem gave one
digest across threads and repeats, and that every digest equals the reference.

| Build | One digest per problem, across threads and repeats | Same digests as sdpa-dd-omp `ba78286` |
|---|:---:|:---:|
| sdpa-dd-omp `ba78286` + read-only digest (commit 1; reference) | 13/13 | — |
| commit 8, generic build, AVX-512 path (default on this CPU) | 13/13 | **13/13** |
| commit 8, generic build, `SDPA_SIMD=2` (AVX2 path) | 13/13 | **13/13** |
| commit 8, generic build, `SDPA_SIMD=0` (scalar loops) | 13/13 | **13/13** |
| commit 8, FMA build, AVX-512 path | 13/13 | **13/13** |
| commit 8, FMA build, `SDPA_SIMD=2` (AVX2 path) | 13/13 | **13/13** |

Every intermediate commit (2–7) was also built on its own and checked on the quick subset of the
battery (`control1`, `theta1`, `truss5`, `hinf1`, `qap5`), commits 4, 5, 6 and 7 also with the
scalar loops forced and commit 7 also on the AVX2 path; each matched the reference. Every commit
compiles without warnings and carries the licence notices that `check_notices.sh` requires. Raw
rows: `ref.tsv` and `simd-*.tsv` in [`bench/repro/results/`](../bench/repro/results/).

## GPU checks

Run on the test laptop's GeForce MX350 (compute capability 6.1, CUDA 12.6, driver 582.28), with
the GPU build of this repository:

- **Kernel test.** [`tests/dd_gpu_check.cpp`](../tests/dd_gpu_check.cpp) sends matrices of
  operands drawn as in the SIMD kernel test (zeros, signed zeros, exact cancellations,
  infinities, NaN) to the GPU, runs the trailing update on random blocks (every block width from
  1 to 64, k from 0 to n − jb, zero entries of B skipped) and requires the bits of QD's scalar
  `C += T*A` on the whole matrix: 400 cases, no difference. A reference written as
  `C = C + T*A`, which QD evaluates with a different order of additions, differed in 391 of the
  400 cases, so the test does see a change in the last bit.
- **Battery.** The [battery](#the-reproducibility-battery) gives the digests of `ref.tsv` on all
  13 problems with the GPU off, with the GPU computing half of the rows of every trailing update
  and with the GPU computing all of them. `SDPA_GPU_MIN_N=1` sends every dense Cholesky
  factorisation to the GPU, however small: the Schur complement matrix and the dense blocks of
  X and Z. By default only matrices of order 1024 or more go there.
- **Split by measured speed.** In the timing sweep described in the README (theta3 to theta6,
  36 full solves with the GPU off and forced on, the rows split by measured speed), each problem
  gave one digest in both modes.

| GPU build, MX350 | One digest per problem, across threads and repeats | Same digests as sdpa-dd-omp `ba78286` |
|---|:---:|:---:|
| `SDPA_GPU=0` (CPU only) | 13/13 | **13/13** |
| `SDPA_GPU_MIN_N=1 SDPA_GPU_SHARE=0.5` (half of the rows on the GPU) | 13/13 | **13/13** |
| `SDPA_GPU_MIN_N=1 SDPA_GPU_SHARE=1` (all rows on the GPU) | 13/13 | **13/13** |

Raw rows: [`bench/repro/results/gpu/`](../bench/repro/results/gpu/). Without a GPU or without
the NVIDIA driver, the GPU build runs on the CPU and gives the same digests; CI checks this on
every push.

## Entry-by-entry check of the F3 assembly

`SDPA_F3_CHECK=1` recomputes every SIMD-computed F3 entry with the scalar `calF3` and aborts on
the first differing bit. Over the 11 SDPLIB problems of the battery it verified **80.2 million**
entries, from 1,794 (`hinf1`) to 63.1 million (`truss8`), with no difference, three times: on the
eight-lane path of the generic build, on its four-lane path (`SDPA_SIMD=2`) and on the eight-lane
path of the FMA build ([`f3_check.tsv`](../bench/repro/results/f3_check.tsv)).

## Across machines and compilers

On a GitHub-hosted runner (AMD EPYC 9V74, Zen 4, AVX-512, Ubuntu with GCC 15.2 and glibc 2.43),
`truss5` gives the same digest (`94e6061aefb5163f`) as the laptop, and the `SDPA_F3_CHECK` runs
verify the same number of entries as on the laptop, with no difference. CI repeats both checks on
every push, together with `control1` and `theta1`, for the generic and the FMA build.

## Continuous integration

The relevant sdpa-dd-omp CI checks pass unchanged: the kernel accumulation-form invariant, 1
thread against 8 threads on `example1`, `overflow_guards`, `omp_datasharing` and the
licence-notice checker. Five steps are added:

- **Make-time flag override.** A build with overridden `CXXFLAGS` must contain no fused
  multiply-add instructions in the double-double code outside the intended `fmsub` of the SIMD
  kernels, and must give the same `truss5` digest as the default build.
- **SIMD kernel test.** `tests/dd_simd_check.cpp` runs the Cholesky kernels of
  `mplapack/dd_simd.h` on 60,000 cases per path (every length 0..49, with zeros, signed
  zeros, exact cancellations, infinities and NaN), plus 4,000 cases of the register tile on
  the AVX2 and AVX-512 paths (every k in 1..40 and tile width 1..4, with zero entries of B
  skipped), and requires the bits of QD's scalar
  statements, at the runner's widest path, with `SDPA_SIMD=2` and with `SDPA_SIMD=0`, against
  the bundled QD of the default build and of the FMA build.
- **SIMD F3 check.** `qap5` and `mcp124-1` run with `SDPA_F3_CHECK=1`, at the runner's widest
  path (AVX-512 on the runners seen so far) and with `SDPA_SIMD=2`.
- **Reference final states.** `control1`, `theta1` and `truss5`, on the runner's widest path and
  on the scalar loops, must give the digests of `ref.tsv`, computed with sdpa-dd-omp on the
  laptop. This runs on the default build and on the FMA build (`--enable-qd-fma=gnu`, `-mfma`),
  whose bundled QD must have FMA turned on.
- **GPU build.** A job builds with `--enable-cuda` in NVIDIA's CUDA image. Runners have no GPU,
  so it checks that the GPU path is in the binary, that the CUDA runtime is linked statically,
  that the binary reproduces the reference final states of `control1`, `theta1` and `truss5`
  without a GPU (also with `SDPA_GPU=1`), and that `tests/dd_gpu_check.cpp` builds and reports
  the missing device. The GPU arithmetic itself is checked on a machine with a GPU, as described
  under [GPU checks](#gpu-checks).

## Platform support

The solver builds wherever sdpa-dd-omp builds (Linux and macOS, x86-64 and aarch64; on Windows
use WSL2) and returns the same results everywhere. The speed-ups that apply depend on the CPU:

| | x86-64 with AVX2 + FMA (Intel Haswell 2013+, AMD Excavator 2015+ / Zen) | x86-64 without AVX2 or FMA | aarch64 (Apple Silicon, Graviton, Raspberry Pi) |
|---|:---:|:---:|:---:|
| ±1 shortcut in F3 | ✅ | ✅ | ✅ |
| AVX2 kernels (Cholesky, F3), chosen at run time | ✅ | — scalar loops run | — not compiled; scalar loops run |
| AVX-512 kernels (Cholesky, F3), chosen at run time | ✅ on CPUs with AVX-512F (e.g. Intel Ice Lake, Xeon since Skylake-SP; AMD Zen 4+); AVX2 otherwise | — | — |
| QD hardware FMA | ✅ with the FMA build | ❌ do not use the FMA build | ✅ already on by default in sdpa-dd-omp; do **not** pass `-mfma` |
| Same results as sdpa-dd-omp | ✅ | ✅ | ✅ |

**What has been run.** The batteries and timings come from one Intel laptop with AVX-512, which
ran all three paths (scalar, AVX2 via `SDPA_SIMD=2`, AVX-512). CI runs the F3 check and the
reference final states on every push; on the runners seen so far (AMD EPYC 9V74, Zen 4) that
exercises the AVX-512, AVX2 and scalar paths. A CPU without AVX-512, a CPU without AVX2, macOS and aarch64 have
**not** run these changes. The GPU build has run on a laptop GeForce MX350
(compute capability 6.1) and a desktop GeForce RTX 3080 (compute capability 8.6;
see the [benchmarks](../bench/repro/results/README.md#rtx-3080-paired-benchmark)).
The argument above does not depend on the vendor, but if you publish
results computed on another platform, run [the verification](#verify-a-build-yourself) there
first.

**Compilers.** The SIMD code uses GCC/Clang extensions (`__attribute__((target))`,
`__builtin_cpu_supports`); under any other compiler it is compiled out. Clang ignores the
kernels' `optimize("fp-contract=off")` attribute with a warning, so under Clang the guarantee
rests on the project-wide `-ffp-contract=off`, which configure always sets. Only GCC (9.4, 13.3,
15.2) has been tested.

## Custom compiler flags

Double-double arithmetic is only correct if the compiler never fuses a multiply and an add on its
own, so the build passes `-ffp-contract=off`. In sdpa-dd-omp `ba78286` that flag was lost when
flags were overridden at make time (`make CXXFLAGS=...`). On a compiler whose default target has
FMA (for example GCC 15 on Ubuntu, configured for `-march=x86-64-v3`) the solver then computed
differently and less accurately: SDPLIB `truss5` stopped at iteration 42 with a failed Cholesky
factorisation. Commit 2 keeps the flag for the solver and for the bundled QD whenever
`CXXFLAGS`/`CFLAGS` are overridden, and CI checks it on every push. If you pass
`-ffp-contract=fast` explicitly you get what you asked for, and the results are no longer
guaranteed. The default `./configure && make` build of `ba78286` is not affected.
nakatamaho/sdpa-dd sets no such flag at all, so on these compilers even its default build is
exposed (not tested here).

## Verify a build yourself

```bash
bench/repro/repro_check.sh ./sdpa_dd mine.tsv
python3 bench/repro/compare_digests.py bench/repro/results/ref.tsv mine.tsv
```

`ALL CHECKS PASSED` means that each problem gave one digest across threads and repeats, and that
every digest equals the reference. To add your own problems, use
`EXTRA="file.dat-s:param.sdpa:4,4,1"`. Digests depend on the input and the parameter file, so
compare only runs that used the same ones.

To compare the SIMD paths on your machine, run the battery again with `SDPA_SIMD=0` (scalar) and
`SDPA_SIMD=2` (AVX2 at most), and compare the files with each other. To check the F3 assembly
entry by entry, run with `SDPA_F3_CHECK=1`. To test the Cholesky kernels alone, after `make`:

```bash
g++ -O2 -ffp-contract=off -I mplapack -I external/i/QD/include tests/dd_simd_check.cpp \
    -L external/i/QD/lib -lqd -o dd_simd_check
./dd_simd_check; SDPA_SIMD=2 ./dd_simd_check; SDPA_SIMD=0 ./dd_simd_check
```
