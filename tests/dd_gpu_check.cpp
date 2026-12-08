/* dd_gpu_check.cpp -- the GPU trailing update of mplapack/dd_gpu.cu against QD's scalar
   dd_real statement, bit for bit.  A test, not part of the solver build.

   Copyright (c) 2026 Mattia Sabatini.  Offered under the GNU General Public License version 3
   or later; see LICENSE. */
/* NEW FILE (GPLv3 or later), 2026-12-07, sdpa-dd-omp-simd-cuda: no upstream file corresponds to it.

   Build (after make, in a build configured with --enable-cuda; CUDA_LIBS as configure found
   them, for example -L/usr/local/cuda/lib64 -lcudart_static -ldl -lrt -lpthread):
     g++ -O2 -fopenmp -ffp-contract=off -I mplapack -I external/i/QD/include \
         tests/dd_gpu_check.cpp mplapack/dd_gpu.o -L external/i/QD/lib -lqd $CUDA_LIBS \
         -o dd_gpu_check
   -ffp-contract=off matters: the scalar statement below is the reference, and a compiler
   that targets FMA by default would otherwise fuse it.

   Each case fills an n x n matrix with operands drawn to reach the corner cases of QD's
   sloppy dd_real arithmetic (zero components, signed zeros, sums that cancel exactly, small
   integers, mixed magnitudes, infinities and NaN), sends it to the device as Rpotrf_gpu.cpp
   does, and lets the GPU compute

        C(r, c) += T(c, l) * A(r, l)    for l = 0, 1, ..., k-1 with mask(c, l) != 0

   for a random block of rows and columns: every block width from 1 to 64 (all four kernel
   widths and their partial blocks), k from 0 to n - jb, and about one zero entry of B in
   five.  The whole matrix read back must equal the scalar loop's result in every bit, the
   elements outside the block included, with one exception: IEEE 754 does not fix which NaN
   an operation on two NaNs returns, so any NaN matches any NaN.  A self-test first proves
   that a one-ulp change in the low component is detected.

   Without a usable CUDA device the program says so and exits with status 0, or 1 when run
   with --require-gpu.  Exit status 0 otherwise only if every case agrees. */
#include <qd/dd_real.h>
#include "dd_gpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937_64 rng(20261207);
static double U() { return std::uniform_real_distribution<double>(-1.0, 1.0)(rng); }
static long I(long a, long b) { return std::uniform_int_distribution<long>(a, b)(rng); }

static dd_real draw() {
    switch (I(0, 10)) {
    case 0: return dd_real(0.0);
    case 1: return dd_real(-0.0, -0.0);
    case 2: return dd_real((double)I(-9, 9));                               // low component zero
    case 3: return dd_real(U()) / dd_real((double)I(1, 9));                  // full double-double
    case 4: return sqrt(dd_real(std::fabs(U()) + 0.1)) * std::ldexp(1.0, (int)I(-40, 40));
    case 5: return dd_real(U(), U() * 1e-17);
    case 6: return dd_real(std::ldexp(1.0, (int)I(-5, 5)), std::ldexp(-1.0, (int)I(-60, -54)));
    case 7: return dd_real(U()) + dd_real(U()) * 1e-20;
    case 8: return dd_real(U(), -0.0);
    case 9: return I(0, 40) == 0 ? dd_real(I(0, 1) ? HUGE_VAL : -HUGE_VAL) : dd_real(U() * 3.0);
    default: return I(0, 60) == 0 ? dd_real(std::nan(""), 0.0) : dd_real(U()) * dd_real(U());
    }
}

static long cases = 0, failures = 0;
static bool quiet = false;

static bool same(const dd_real &a, const dd_real &b) {
    for (int c = 0; c < 2; ++c) {
        if (std::isnan(a.x[c]) && std::isnan(b.x[c])) continue;
        if (std::memcmp(&a.x[c], &b.x[c], sizeof(double)) != 0) return false;
    }
    return true;
}

static void check(const char *what, long m, const std::vector<dd_real> &got, const std::vector<dd_real> &want) {
    ++cases;
    for (long i = 0; i < m; i++) {
        if (same(got[i], want[i])) continue;
        if (++failures <= 10 && !quiet)
            std::fprintf(stderr, "DIFF %s case %ld element %ld: GPU (%a %a) scalar (%a %a)\n", what, cases, i,
                         got[i].x[0], got[i].x[1], want[i].x[0], want[i].x[1]);
        return;
    }
}

int main(int argc, char **argv) {
    const bool require = argc > 1 && std::strcmp(argv[1], "--require-gpu") == 0;
    // Self-test: the comparison must see a one-ulp change in the low component.
    {
        std::vector<dd_real> a(1, dd_real(1.0, 1e-17)), b = a;
        b[0].x[1] = std::nextafter(b[0].x[1], 1.0);
        const long before = failures;
        quiet = true;
        check("self-test", 1, a, b);
        quiet = false;
        if (failures != before + 1) { std::fprintf(stderr, "FAIL: self-test not detected\n"); return 1; }
        failures = before;
        cases = 0;
        std::printf("self-test: a one-ulp change in the low component is detected\n");
    }
    const long NMAX = 320, NB = 64;
    if (!dd_gpu::available() || !dd_gpu::reserve(NMAX, NB)) {
        std::printf("no usable CUDA device: nothing compared\n");
        return require ? 1 : 0;
    }
    std::printf("device: %s\n", dd_gpu::device_name());

    for (int rep = 0; rep < 400; ++rep) {
        const long n = I(NB + 1, NMAX);
        const long jb = 1 + rep % NB;                       // every block width
        const long k = I(0, n - jb), c0 = k;                // as in Rpotrf: C starts after A
        const long r0 = I(0, n - 1), g = I(1, n - r0);
        std::vector<dd_real> H(n * n);
        for (auto &x : H) x = draw();
        double *T = dd_gpu::t_buffer();
        unsigned char *M = dd_gpu::mask_buffer();
        std::vector<dd_real> Tv(jb * k);
        for (long l = 0; l < k; l++)
            for (long c = 0; c < jb; c++) {
                const dd_real t = draw();
                Tv[c + l * jb] = t;
                T[2 * (c + l * jb)] = t.x[0];
                T[2 * (c + l * jb) + 1] = t.x[1];
                M[c + l * jb] = I(0, 4) != 0;
            }
        // cancellation on purpose: C(r, c) = -(T(c, 0) * A(r, 0)) in some elements
        if (k > 0)
            for (long c = 0; c < jb; c++)
                for (long r = r0; r < r0 + g; r++)
                    if (I(0, 7) == 0) H[r + (c0 + c) * n] = -(Tv[c] * H[r]);
        // send the matrix in panels of at most NB columns, as Rpotrf_gpu.cpp does
        for (long c = 0; c < n; c += NB)
            dd_gpu::upload(reinterpret_cast<const double *>(H.data()), n, 0, n, c, std::min(NB, n - c), 1);
        dd_gpu::begin();
        dd_gpu::gemm_nt(r0, g, c0, (int)jb, k);
        dd_gpu::download(r0, r0 + g, c0, jb);
        std::vector<dd_real> got = H;
        double seconds = 0;
        if (!dd_gpu::finish(reinterpret_cast<double *>(got.data()), n, &seconds)) {
            std::fprintf(stderr, "FAIL: CUDA error\n");
            return 1;
        }
        std::vector<dd_real> want = H;
        for (long c = 0; c < jb; c++)
            for (long l = 0; l < k; l++)
                if (M[c + l * jb])
                    for (long r = r0; r < r0 + g; r++)
                        want[r + (c0 + c) * n] += Tv[c + l * jb] * H[r + l * n];
        check("gemm_nt", n * n, got, want);
    }
    std::printf("%ld cases, %ld different\n", cases, failures);
    return failures != 0;
}
