bin_PROGRAMS = sdpa_dd

if SYSTEM_MPLAPACK
sdpa_dd_SOURCES = sdpa_chordal.cpp sdpa_dataset.cpp sdpa_io.cpp \
sdpa_jordan.cpp sdpa_linear.cpp sdpa_main.cpp sdpa_newton.cpp sdpa_parts.cpp \
sdpa_struct.cpp sdpa_tool.cpp sdpa_chordal.h sdpa_dataset.h sdpa_algebra.h \
sdpa_include.h sdpa_io.h sdpa_jordan.h sdpa_linear.h sdpa_newton.h \
sdpa_parts.h sdpa_right.h sdpa_struct.h sdpa_tool.h
else
sdpa_dd_SOURCES = sdpa_chordal.cpp sdpa_dataset.cpp sdpa_io.cpp \
sdpa_jordan.cpp sdpa_linear.cpp sdpa_main.cpp sdpa_newton.cpp sdpa_parts.cpp \
sdpa_struct.cpp sdpa_tool.cpp sdpa_chordal.h sdpa_dataset.h sdpa_algebra.h \
sdpa_include.h sdpa_io.h sdpa_jordan.h sdpa_linear.h sdpa_newton.h \
sdpa_parts.h sdpa_right.h sdpa_struct.h sdpa_tool.h \
mplapack/Rtrsm.cpp mplapack/Rsyrk.cpp\
mplapack/Rtrmm.cpp mplapack/Rtrsv.cpp mplapack/iMlaenv.cpp\
mplapack/Rlamch.cpp mplapack/Rlascl.cpp mplapack/Rsytrd.cpp mplapack/Rsterf.cpp\
mplapack/Rorgtr.cpp mplapack/Rlatrd.cpp mplapack/Rsyr2k.cpp mplapack/Rsytd2.cpp \
mplapack/Rlanst.cpp mplapack/Rlae2.cpp mplapack/Rlapy2.cpp mplapack/Rlasrt.cpp \
mplapack/Rorgql.cpp mplapack/Rorgqr.cpp mplapack/Rsymv.cpp mplapack/Rlarfg.cpp \
mplapack/Rsyr2.cpp mplapack/Rlassq.cpp mplapack/Rorg2l.cpp mplapack/Rlarft.cpp \
mplapack/Rlarfb.cpp mplapack/Rorg2r.cpp mplapack/Rnrm2.cpp mplapack/Rlarf.cpp \
mplapack/Rger.cpp mplapack/Rpotf2.cpp mplapack/Rpotrf.cpp mplapack/Rpotrf2.cpp \
mplapack/iMparmq.cpp\
mplapack/iMladlr.cpp\
mplapack/iMladlc.cpp\
mplapack/iMieeeck.cpp\
mplapack/Mxerbla.cpp\
mplapack/Rcombssq.cpp mplapack/Risnan.cpp\
mplapack/Mlsame.cpp mplapack/Rscal.cpp mplapack/Rgemv.cpp \
mplapack/Rtrmv.cpp mplapack/Rsteqr.cpp mplapack/Rlaset.cpp mplapack/Rlaev2.cpp \
mplapack/Rlasr.cpp mplapack/Rlartg.cpp mplapack/Rswap.cpp mplapack/Rsyev.cpp\
mplapack/Rlansy.cpp mplapack/Rlaisnan.cpp\
mplapack/Raxpy.cpp\
mplapack/Raxpy_omp.cpp\
mplapack/Rcopy.cpp\
mplapack/Rcopy_omp.cpp\
mplapack/Rdot.cpp\
mplapack/Rdot_omp.cpp\
mplapack/Rgemm_omp.cpp\
mplapack/Rgemm_NN_omp.cpp\
mplapack/Rgemm_NT_omp.cpp\
mplapack/Rgemm_TN_omp.cpp\
mplapack/Rgemm_TT_omp.cpp\
mplapack/Rtrsm_omp.cpp\
mplapack/Rtrmm_omp.cpp\
mplapack/Rsyrk_omp.cpp\
mplapack/mplapack_omp_tuning.h\
mplapack/dd_simd.h\
mplapack/mpblas_dd.h\
mplapack/mplapack_config.h\
mplapack/mplapack_dd.h\
mplapack/mplapack_utils_dd.h
endif

AUTOMAKE_OPTIONS = subdir-objects

sdpa_dd_LDADD = $(pthread_lib) -L$(SPOOLES_LIBDIR) -lspooles -L$(QD_LIBDIR) -lqd -L$(MPLAPACK_LIBDIR)
# MODIFIED from upstream (GPLv2 2a notice), 2026-12-02, sdpa-dd-omp-simd: $(FPCONTRACT_FLAG)
# is also carried in the per-target flags. configure appends the pin to CXXFLAGS, but
# "make CXXFLAGS=..." REPLACES CXXFLAGS and silently drops it. On a toolchain whose default
# target has FMA (GCC 15 on Ubuntu defaults to -march=x86-64-v3) the compiler then fuses the
# compensation terms of the dd_real algorithms and the results change: truss5 failed at
# iteration 42 in exactly this way on the CI runner. automake places sdpa_dd_CXXFLAGS BEFORE
# the user's CXXFLAGS, so a user who asks for a different -ffp-contract explicitly still gets
# it; a user who merely sets other flags no longer loses the pin. When configure already put
# the pin in CXXFLAGS (the default build) it appears twice, and the object code is unchanged.
sdpa_dd_CXXFLAGS= $(OPENMP_CXXFLAGS) $(pthread_cflags) -I$(SPOOLES_INCLUDEDIR) -DUseMETIS=0 -I$(QD_INCLUDEDIR) $(OPENMPFLAGS) -I$(MPLAPACK_INCLUDEDIR) $(FPCONTRACT_FLAG)

# MODIFIED from upstream (GPLv2 2a notice), 2026-12-06, sdpa-dd-omp-simd-cuda: with --enable-cuda,
# build the GPU code (mplapack/dd_gpu.cu with nvcc, mplapack/Rpotrf_gpu.cpp) into the solver.
if ENABLE_CUDA
sdpa_dd_SOURCES += mplapack/Rpotrf_gpu.cpp mplapack/dd_gpu.h
sdpa_dd_CXXFLAGS += -DSDPA_HAVE_CUDA
sdpa_dd_LDADD += mplapack/dd_gpu.$(OBJEXT) $(CUDA_LIBS)
EXTRA_sdpa_dd_DEPENDENCIES = mplapack/dd_gpu.$(OBJEXT)
CLEANFILES = mplapack/dd_gpu.$(OBJEXT)
# -fmad=false: no contraction anywhere in the device code (the kernel also uses only the
# _rn intrinsics, which are never contracted).
mplapack/dd_gpu.$(OBJEXT): $(srcdir)/mplapack/dd_gpu.cu $(srcdir)/mplapack/dd_gpu.h
	@$(MKDIR_P) mplapack
	$(NVCC) -O3 -fmad=false -std=c++14 $(CUDA_GENCODE) -Xcompiler "-fPIC $(OPENMP_CXXFLAGS) -ffp-contract=off" -c $(srcdir)/mplapack/dd_gpu.cu -o $@
endif

SUBDIRS = external

EXTRA_DIST = \
mplapack/dd_gpu.cu \
example1.dat \
example1.dat-s \
example1.ini \
example1.ini-s \
example2.dat \
param.sdpa \
external/qd/download/*.tar.gz \
external/qd/Makefile.am \
external/qd/Makefile.in \
external/spooles/download/*.tgz \
external/spooles/patches/patch* \
external/spooles/Makefile.am \
external/spooles/Makefile.in
