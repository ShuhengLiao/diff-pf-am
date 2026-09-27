#!/usr/bin/env bash
# Build PETSc 3.25.5 in double precision for TAO. PF callbacks remain float32.
# First install the Python environment. Requires gcc, make, BLAS and LAPACK.
# Usage: bash build-petsc.sh /absolute/petsc-3.25.5 /absolute/install-prefix
# PETSc source: https://pypi.org/project/petsc/3.25.5/
# BLAS_LIB and LAPACK_LIB may point to the native libraries used in a recorded run.
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python -m pip install -r "$script_dir/native-build.txt"
source_dir=$(cd "$1" && pwd)
install_dir="$2"
case "$install_dir" in /*) ;; *) echo 'The install prefix must be absolute' >&2; exit 2 ;; esac
cd "$source_dir"
blas_args=()
if [[ -n "${BLAS_LIB:-}" && -n "${LAPACK_LIB:-}" ]]; then
    blas_args=("--with-blaslapack-lib=[$LAPACK_LIB,$BLAS_LIB]")
fi
python configure --prefix="$install_dir" --with-cc=gcc --with-cxx=0 --with-fc=0 \
    --with-mpi=0 --with-debugging=0 --with-precision=double --with-scalar-type=real \
    --with-shared-libraries=1 PETSC_ARCH=arch-cpu "${blas_args[@]}"
make PETSC_DIR="$source_dir" PETSC_ARCH=arch-cpu all
make PETSC_DIR="$source_dir" PETSC_ARCH=arch-cpu install
PETSC_DIR="$install_dir" PETSC_ARCH='' python -m pip install --no-build-isolation petsc4py==3.25.5
