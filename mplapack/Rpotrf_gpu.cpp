/* -------------------------------------------------------------

This file is part of sdpa-dd-omp-simd-cuda.
Copyright (C) 2026 Mattia Sabatini

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

------------------------------------------------------------- */
/* NEW FILE (GPLv3 or later), 2026-12-06, sdpa-dd-omp-simd-cuda: no upstream file corresponds to it. */
/* Blocked Cholesky factorization (lower case) with the trailing update shared between the
   CPU and a CUDA device.

   The steps are those of the lower branch of Rpotrf, with the same calls in the same
   order: Rsyrk_omp and Rpotrf2 on the diagonal block, the Rgemm update of the rows below
   it, Rtrsm_omp on those rows.  Only the Rgemm update is split: its rows are independent,
   and every element goes through the same operations in the same order whether the CPU
   (Rgemm_NT_omp) or the GPU (dd_gpu.cu) computes it.  So the result does not depend on how
   the rows are split, and the split can follow the measured speed of the two sides.

   While the GPU works on its rows, the CPU factorizes the diagonal block and computes the
   remaining rows.  The finished panels are sent to the device as they are produced, so the
   matrix crosses the bus about three times per factorization in total.

   Environment variables:
     SDPA_GPU=0           do not use the GPU
     SDPA_GPU=1           use the GPU even when it measures slower than the CPU
     SDPA_GPU_MIN_N=n     smallest matrix for which the GPU is tried (default 1024)
     SDPA_GPU_SHARE=f     fixed fraction of the rows for the GPU, 0 <= f <= 1 (default:
                          chosen from the measured speeds)
     SDPA_GPU_MIN_RATIO=r without SDPA_GPU_SHARE, the GPU is used only if it measures at
                          least r times the speed of the CPU (default 1)
     SDPA_GPU_TRACE=1     one line per factorization on stderr (2: one line per step) */
#include <mpblas_dd.h>
#include <mplapack_dd.h>

#include "dd_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#ifdef _OPENMP
#include <omp.h>
static double now() { return omp_get_wtime(); }
#else
#include <chrono>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#endif

namespace {

/* How the rows are split.  ratio is the speed of the GPU relative to the CPU on the update
   (rows per second over rows per second), measured on the steps where both work at the same
   time: then they have the same k, so the same work per row, and the CPU speed already
   includes whatever the GPU costs it (on a laptop the two share one power budget).  The
   steps are weighted by their work, with older steps fading out.  cpuRate (dd updates per
   second) converts the time of the diagonal block, which only the CPU does, into rows. */
double ratio = -1, ratioWeight = 0;
double cpuRate = 0;
double diagTime = 0;  // Rsyrk_omp + Rpotrf2 + host work for the GPU, last step
long smallSteps = 0;
long measuredSteps = 0;

double envDouble(const char *name, double fallback) {
    const char *e = std::getenv(name);
    return e != nullptr ? std::atof(e) : fallback;
}

// SDPA_GPU=1 uses the GPU even when it is slower than the CPU.
double minimumRatio() {
    const char *e = std::getenv("SDPA_GPU");
    if (e != nullptr && e[0] == '1')
        return 0.0;
    return envDouble("SDPA_GPU_MIN_RATIO", 1.0);
}

void learn(long g, long m, long jb, long k, double gpuSeconds, double cpuSeconds) {
    const double W = (double)jb * k;
    const bool cpuMeasured = m > 0 && cpuSeconds > 1e-4 && m * W >= 1e6;
    if (cpuMeasured) {
        const double r = m * W / cpuSeconds;
        cpuRate = cpuRate > 0 ? 0.7 * cpuRate + 0.3 * r : r;
    }
    // Only steps with enough GPU work count: on small ones fixed costs dominate.
    if (g > 0 && g * W >= 1e7 && gpuSeconds > 1e-4 && cpuRate > 0) {
        const double rho = (g * W / gpuSeconds) / (cpuMeasured ? m * W / cpuSeconds : cpuRate);
        const double w = (g + m) * W, f = 0.9;
        ratio = ratio < 0 ? rho : (f * ratioWeight * ratio + w * rho) / (f * ratioWeight + w);
        ratioWeight = f * ratioWeight + w;
        measuredSteps++;
    }
}

// Rows of the update [0, R) given to the GPU (the last g rows).
long gpuRows(long R, long jb, long k) {
    static const double share = envDouble("SDPA_GPU_SHARE", -1.0);
    if (share >= 0)
        return std::min(R, (long)std::llround(std::min(share, 1.0) * R));
    static const double minRatio = minimumRatio();
    if ((double)R * jb * k < 1e6)
        return 0;
    if (measuredSteps < 3 || cpuRate <= 0) {
        // Measure first: half of the rows on each side, on steps with enough work that
        // fixed costs and transfers do not dominate the GPU time.
        return (double)(R / 2) * jb * k >= 1e7 ? R / 2 : 0;
    }
    // A GPU slower than the CPU is not used: the gain would be small at best, and on a
    // laptop the GPU also takes power and cooling away from the CPU.
    if (ratio < minRatio)
        return 0;
    // CPU: diagTime + (R - g) * W / cpuRate;  GPU: g * W / (ratio * cpuRate).  Equal when:
    const double W = (double)jb * k;
    double g = (diagTime * cpuRate / W + R) * ratio / (1.0 + ratio);
    g = std::max(0.0, std::min((double)R, g));
    long rows = (long)g;
    if (rows < 64) {
        // a few rows now and then keep the measurement of the GPU up to date
        rows = (++smallSteps % 8 == 0) ? std::min(R, 64L) : 0;
    } else if (R - rows < 32) {
        rows = R;
    }
    return rows;
}

}  // namespace

/* Returns false when the GPU is not used for this matrix; the caller then runs the CPU
   code.  Otherwise the factorization is complete, info as Rpotrf sets it. */
bool Rpotrf_lower_gpu(mplapackint n, dd_real *a, mplapackint lda, mplapackint nb, mplapackint &info) {
    static const long minN = (long)envDouble("SDPA_GPU_MIN_N", 1024);
    static const int trace = (int)envDouble("SDPA_GPU_TRACE", 0);
    const double share = envDouble("SDPA_GPU_SHARE", -1.0);
    if (n < minN || share == 0.0)
        return false;
    // Once measured slower than the CPU, the GPU is left alone for the rest of the run.
    if (share < 0 && measuredSteps >= 3 && ratio < minimumRatio()) {
        if (trace)
            std::fprintf(stderr, "SDPA_GPU cholesky n=%ld cpu only: the GPU measured %.2f times the CPU speed\n", (long)n, ratio);
        return false;
    }
    if (!dd_gpu::available() || !dd_gpu::reserve(n, nb))
        return false;
    double *const A = reinterpret_cast<double *>(a);
    const dd_real one = 1.0;
    const dd_real alpha = -one;
    const double t0 = now();
    double gpuBusy = 0, rowsGpu = 0, rowsAll = 0;
    info = 0;
    for (mplapackint j = 0; j < n; j += nb) {
        const mplapackint jb = std::min(nb, n - j);
        const mplapackint k = j;
        const mplapackint R = n - j - jb;  // rows below the diagonal block
        long g = 0;
        if (R > 0 && k > 0 && dd_gpu::usable())
            g = gpuRows(R, jb, k);
        const double s0 = now();
        if (g > 0) {
            dd_gpu::begin();
            dd_gpu::upload(A, lda, n - g, n, j, jb, 0);
            // T(c, l) = alpha * B(c, l), the "temp" of Rgemm_NT_omp, and its zero test
            double *T = dd_gpu::t_buffer();
            unsigned char *M = dd_gpu::mask_buffer();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (mplapackint l = 0; l < k; l++) {
                for (mplapackint c = 0; c < jb; c++) {
                    const dd_real &b = a[(j + c) + l * lda];
                    const mplapackint idx = c + l * jb;
                    M[idx] = (b != 0.0);
                    const dd_real t = alpha * b;
                    T[2 * idx] = t.x[0];
                    T[2 * idx + 1] = t.x[1];
                }
            }
            dd_gpu::gemm_nt(n - g, g, j, (int)jb, k);
            dd_gpu::download(n - g, n, j, jb);
        }
        Rsyrk_omp("Lower", "No transpose", jb, k, -one, &a[j], lda, one, &a[j + j * lda], lda);
        Rpotrf2("Lower", jb, &a[j + j * lda], lda, info);
        const double s1 = now();
        if (info != 0) {
            dd_gpu::sync();
            info += j;
            return true;
        }
        if (R > 0) {
            const mplapackint m = R - g;
            if (m > 0)
                Rgemm("No transpose", "Transpose", m, jb, k, -one, &a[j + jb], lda, &a[j], lda, one, &a[(j + jb) + j * lda], lda);
            const double s2 = now();
            double sec = 0;
            if (g > 0) {
                if (dd_gpu::finish(A, lda, &sec)) {
                    gpuBusy += sec;
                    rowsGpu += g;
                } else {
                    g = 0;
                    sec = 0;
                    // CUDA error: these rows are still unchanged on the host
                    Rgemm("No transpose", "Transpose", R - m, jb, k, -one, &a[j + jb + m], lda, &a[j], lda, one, &a[(j + jb + m) + j * lda], lda);
                }
            }
            if (trace >= 2)
                std::fprintf(stderr, "SDPA_GPU step k=%ld rows=%ld gpu_rows=%ld diag=%.5f cpu=%.5f gpu=%.5f wait=%.5f\n", (long)k, (long)R, g, s1 - s0, s2 - s1, sec, now() - s2);
            learn(g, m, jb, k, sec, s2 - s1);
            diagTime = s1 - s0;
            rowsAll += R;
            Rtrsm_omp("Right", "Lower", "Transpose", "Non-unit", R, jb, one, &a[j + j * lda], lda, &a[(j + jb) + j * lda], lda);
            if (dd_gpu::usable())
                dd_gpu::upload(A, lda, j + jb, n, j, jb, 1);
        }
    }
    dd_gpu::sync();
    if (trace)
        std::fprintf(stderr, "SDPA_GPU cholesky n=%ld time=%.3fs gpu=%.3fs rows_on_gpu=%.1f%% device=%s\n", (long)n, now() - t0, gpuBusy, rowsAll > 0 ? 100.0 * rowsGpu / rowsAll : 0.0, dd_gpu::device_name());
    return true;
}
