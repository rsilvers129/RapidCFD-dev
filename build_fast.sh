#!/bin/bash
# Build rhoCentralIBFoamFast against the PRODUCTION RapidCFD libraries (never writes into RapidCFD-dev).
#   1. librcperfpool.so (caching cudaMalloc/cudaFree, g++) -> perfbin/lib
#   2. the solver (wmake/nvcc)                             -> perfbin/rhoCentralIBFoamFast
set -e
P=/mnt/RAID/chaos/RapidCFD-perf
A=$P/applications/solvers/compressible/rhoCentralIBFoamFast
export RCPERF_BIN=${RCPERF_BIN:-$P/perfbin}   # override to build a test binary elsewhere
mkdir -p $RCPERF_BIN/lib
g++ -O2 -shared -fPIC -I/usr/local/cuda-12.8/include -o $RCPERF_BIN/lib/librcperfpool.so \
    $A/poolAlloc/poolAlloc.cpp -ldl
set +e
export FOAM_INST_DIR=/mnt/RAID/chaos
export PATH=/usr/local/cuda-12.8/bin:$PATH
source /mnt/RAID/chaos/RapidCFD-dev/etc/bashrc >/dev/null 2>&1
cd $A && wmake "$@"
