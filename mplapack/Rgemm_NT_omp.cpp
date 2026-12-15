/*
 * Copyright (c) 2008-2010
 *	Nakata, Maho
 * 	All rights reserved.
 *
 * $Id: Rgemm_NT.cpp,v 1.1 2010/12/28 06:13:53 nakatamaho Exp $
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 *
 */
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-07-31: restored netlib dgemm zero-skip. See git log. */
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-07-31: OpenMP gated on work, width and nesting. See git log. */
/* Modified 2026-12-11: pack each four-column coefficient panel in consumption order. */
#include <mpblas_dd.h>
/* MODIFIED from upstream (BSD 2-clause), 2026-11-30, sdpa-dd-omp-simd: innermost axpy loop replaced by dd_simd::axpy, which gives the same results (see dd_simd.h). */
#include "dd_simd.h"
#include "mplapack_omp_tuning.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <cstdlib>
#include <vector>

#if DD_SIMD_HAVE_AVX2
/* MODIFIED from upstream (BSD 2-clause), 2026-12-06: the main loop below, computed by
   register tiles of 4 rows x 4 columns (dd_simd::gemm_nt_tile_avx2).  Every element of C gets
   the same operations in the same order as in the loop below -- the same temp = alpha * B,
   the same zero test, the axpy statement for l = 0, 1, ..., k-1 -- so the result is the same;
   only the order in which DIFFERENT elements are visited changes. */
/* MODIFIED from upstream (BSD 2-clause), 2026-12-11: process a partial row
   tile in the same team, packing valid rows into a bounded scratch block. */
static void Rgemm_NT_tiled(mplapackint m, mplapackint n, mplapackint k, const dd_real &alpha, const dd_real *A, mplapackint lda, const dd_real *B, mplapackint ldb, dd_real *C, mplapackint ldc) {
    // Keep the four column coefficients used together contiguous across
    // successive k steps, including padding on the final narrow panel.
    const size_t panels = ((size_t)n + 3) / 4;
    std::vector<double> T(8 * panels * k);
    std::vector<unsigned char> M(4 * panels * k);
    const long tiles = m / 4;
#ifdef _OPENMP
#pragma omp parallel if ((double)m * (double)n * (double)k >= MPLAPACK_OMP_MIN_GEMM_WORK && m >= 64 && !omp_in_parallel())
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (mplapackint l = 0; l < k; l++) {
            for (mplapackint c = 0; c < n; c++) {
                const dd_real &b = B[c + l * ldb];
                const size_t offset = ((size_t)(c / 4) * k + l) * 4 + c % 4;
                M[offset] = (b != 0.0);
                const dd_real t = alpha * b;
                T[2 * offset] = t.x[0];
                T[2 * offset + 1] = t.x[1];
            }
        }
        std::vector<double> Ap(8 * (size_t)k);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (long it = 0; it < tiles + (m % 4 != 0); it++) {
            const long i0 = 4 * it;
            if (it == tiles) {
                // Reuse the same arithmetic on the last one to three rows.
                // Duplicate the last valid row in unused lanes; never read padding.
                const int rows = (int)(m - i0);
                for (mplapackint l = 0; l < k; ++l)
                    for (int r = 0; r < 4; ++r) {
                        const dd_real &v = A[i0 + std::min(r, rows - 1) + l * lda];
                        Ap[8*l+r] = v.x[0];
                        Ap[8*l+4+r] = v.x[1];
                    }
                for (mplapackint c0 = 0; c0 < n; c0 += 4) {
                    dd_real scratch[16];
                    const int cols = (int)std::min((mplapackint)4, n-c0);
                    for (int c = 0; c < cols; ++c)
                        for (int r = 0; r < 4; ++r)
                            scratch[4*c+r] = C[i0+std::min(r,rows-1)+(c0+c)*ldc];
                    dd_simd::gemm_nt_tile_avx2(k, Ap.data(), T.data()+2*(size_t)c0*k,
                        M.data()+(size_t)c0*k, 4, scratch, 4, cols);
                    for (int c = 0; c < cols; ++c)
                        for (int r = 0; r < rows; ++r)
                            C[i0+r+(c0+c)*ldc] = scratch[4*c+r];
                }
                continue;
            }
            for (mplapackint l = 0; l < k; l++) {
                for (int r = 0; r < 4; r++) {
                    Ap[8 * l + r] = A[i0 + r + l * lda].x[0];
                    Ap[8 * l + 4 + r] = A[i0 + r + l * lda].x[1];
                }
            }
            for (mplapackint c0 = 0; c0 < n; c0 += 4)
                dd_simd::gemm_nt_tile_avx2(k, Ap.data(), T.data() + 2 * (size_t)c0 * k, M.data() + (size_t)c0 * k, 4, C + i0 + c0 * ldc, ldc, (int)std::min((mplapackint)4, n - c0));
        }
    }
}
#endif

void Rgemm_NT_omp(mplapackint m, mplapackint n, mplapackint k, dd_real alpha, dd_real *A, mplapackint lda, dd_real *B, mplapackint ldb, dd_real beta, dd_real *C, mplapackint ldc) {
    // Form  C := alpha*A*B' + beta*C.
    mplapackint i, j, l;
    dd_real temp;
    for (j = 0; j < n; j++) {
        if (beta == 0.0) {
            for (i = 0; i < m; i++) {
                C[i + j * ldc] = 0.0;
            }
        } else if (beta != 1.0) {
            for (i = 0; i < m; i++) {
                C[i + j * ldc] = beta * C[i + j * ldc];
            }
        }
    }
// main loop
#if DD_SIMD_HAVE_AVX2
    // Tiles pay off once the l loop is long enough to amortise packing A and forming T.
    // SDPA_GEMM_TILES=0 keeps the loop below (same results, for comparisons).
    static const bool tiles = !(std::getenv("SDPA_GEMM_TILES") != NULL && std::getenv("SDPA_GEMM_TILES")[0] == '0');
    if (tiles && m >= 64 && n >= 4 && k >= 128 && dd_simd::enabled()) {
        Rgemm_NT_tiled(m, n, k, alpha, A, lda, B, ldb, C, ldc);
        return;
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for private(i, j, l, temp) if ((double)m * (double)n * (double)k >= MPLAPACK_OMP_MIN_GEMM_WORK && n >= MPLAPACK_OMP_MIN_GEMM_WIDTH && !omp_in_parallel()) num_threads(omp_get_max_threads() < (int)n ? omp_get_max_threads() : (int)n)
#endif
    for (j = 0; j < n; j++) {
        for (l = 0; l < k; l++) {
            if (B[j + l * ldb] != 0.0) {
                temp = alpha * B[j + l * ldb];
                dd_simd::axpy(m, temp, &A[l * lda], &C[j * ldc]);
            }
        }
    }
    return;
}
