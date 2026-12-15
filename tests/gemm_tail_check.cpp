/* Regression test for partial Cholesky update tiles.
   Distributed under the GNU General Public License version 3 or later; see LICENSE. */
/* NEW FILE (GPLv3 or later), 2026-12-11: compare the production update with its scalar reference. */
#include <mpblas_dd.h>
#include <cstdio>
#include <cstring>
#include <vector>

extern void Rgemm_NT_omp(mplapackint, mplapackint, mplapackint, dd_real, dd_real *, mplapackint, dd_real *, mplapackint, dd_real, dd_real *, mplapackint);

static dd_real value(size_t i) {
    if (i % 11 == 0) return dd_real(-0.0);
    if (i % 13 == 0) return dd_real(0.0);
    return dd_real((int)(i % 29) - 14) / dd_real(11 + (int)(i % 5));
}

int main() {
    size_t elements = 0;
    int cases = 0;
    for (mplapackint m : {64,65,66,67,68,69,70,71,127,129})
        for (mplapackint n : {4,5,6,7,8,17})
            for (mplapackint k : {128,137})
                for (int pad : {0,1}) {
                    const mplapackint lda = m + 3*pad, ldb = n + 2*pad, ldc = m + 5*pad;
                    std::vector<dd_real> a(lda*k), b(ldb*k), c(ldc*n);
                    for (size_t i = 0; i < a.size(); ++i) a[i] = value(i+7);
                    for (size_t i = 0; i < b.size(); ++i) b[i] = value(2*i+1);
                    for (size_t i = 0; i < c.size(); ++i) c[i] = value(i+11);
                    std::vector<dd_real> ref = c;
                    const dd_real alpha = pad ? dd_real(2)/dd_real(3) : dd_real(-1);
                    const dd_real beta = pad ? dd_real(0) : dd_real(1);
                    for (mplapackint j = 0; j < n; ++j) {
                        if (beta == 0.0)
                            for (mplapackint i = 0; i < m; ++i) ref[i+j*ldc] = 0.0;
                        for (mplapackint l = 0; l < k; ++l) {
                            if (b[j+l*ldb] == 0.0) continue;
                            const dd_real v = alpha * b[j+l*ldb];
                            for (mplapackint i = 0; i < m; ++i)
                                ref[i+j*ldc] += v*a[i+l*lda];
                        }
                    }
                    Rgemm_NT_omp(m,n,k,alpha,a.data(),lda,b.data(),ldb,beta,c.data(),ldc);
                    if (std::memcmp(c.data(),ref.data(),c.size()*sizeof(dd_real))) {
                        std::fprintf(stderr,"Mismatch m=%ld n=%ld k=%ld pad=%d\n",
                                     (long)m,(long)n,(long)k,pad);
                        return 1;
                    }
                    ++cases;
                    elements += c.size();
                }
    std::printf("%d cases, %zu elements including padding: bit-identical\n", cases, elements);
}
