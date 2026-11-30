#!/usr/bin/env bash
# The flang conformance build, run by .github/workflows/flang.yml: the library and every test program compiled by
# flang, serial (-DELISHA_NO_MPI) and without FFTW. gfortran and nvfortran accept extensions that flang rejects (#4:
# a structure constructor omitting a nonallocatable component, C7104); this catches them before ADAM's AMD modes do.
# Compile only: without an FFT library the spectral root and the tests through it fail by design (ELISHA_ERR_NO_FFT).
# The same script runs locally: FLANG_VARSET=  (empty) builds with amdflang, the fobos default.
set -euo pipefail
varset=${FLANG_VARSET-llvm-flang}
args=()
[[ -z "$varset" ]] || args=(--varset "$varset")
fobis fetch
fobis build --mode static-flang-serial "${args[@]}"
rm -rf obj/ mod/ # the tests mode rebuilds the library objects into the same directories
fobis build --mode tests-flang-serial "${args[@]}"
