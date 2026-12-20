# Parity, Status & Device Contracts

Pillar 4 collects ELISHA's deterministic algebraic, architectural, and hardware-parity contracts—assertions that hold to zero bits or machine round-off independent of mesh resolution.

## 1. Library Purity Contract

ELISHA's production libraries (`libelisha.a`, `libelisha.so`, `libelisha_serial.a`, and the OpenACC+cuFFT archive `lib/nvf/static-oac/libelisha.a`) compile `src/lib/` (and `src/device/` in `static-nvf-oac`) with `PENF` alone:

- `GIDEON` and `AMOS` are declared exclusively for test and V&V modes (`[dependencies]` + `$EXDIRS` in `fobos`, `[dev-dependencies]` in `fpm.toml`, excluded in `scripts/compute-coverage.sh`);
- `nm lib/gnu/static/libelisha.a | grep -ci amos` and `nm lib/gnu/static-serial/libelisha_serial.a | grep -ci amos` both evaluate to **`0`**.

## 2. Test Suite Inventory (25 Host/MPI/Serial + 4 Device Programs)

### Host, MPI, and Serial Suite (`src/tests/`, 25 programs)

| Program | Contract / Scope |
|---|---|
| `elisha_test_kinds` | Working precision contract (`R_P == R8P`, `I4P`, `I8P`) |
| `elisha_test_status` | All 36 named `ELISHA_ERR_*` status codes, `elisha_status_name`, `elisha_status_text` |
| `elisha_test_comm_mpi` | Communicator duplication, reductions, gathers/scatters, sparse `elisha_halo_plan` graph exchanges, and `-DELISHA_NO_MPI` serial stub |
| `elisha_test_keys` | 64-bit Morton block/cell keys and `elisha_hash_table` bitwise parity |
| `elisha_test_mesh_mpi` | `elisha_mesh_object` collective validation: level bounds, exact domain cover, 2:1 face balance, key limits |
| `elisha_test_setup_checks_mpi` | Pure setup refusal checks (`elisha_check_bc`, `_dg_order`, `_isolated`, `_periodicity`, `_reach`, `_path`, `_isolated_mesh`) |
| `elisha_test_fftw` | Deterministic 3-D FFTW r2c/c2r plan lifecycle |
| `elisha_test_spectral` | L0 eigenvalues `elisha_axis_eigenvalue`, wide-$D(G)$ stencils, 13-smooth padding `elisha_smooth_size` |
| `elisha_test_extension` | Odd, even, quarter-wave ($4n$), and ghost-centre ($2(n+1)$) axis extension maps |
| `elisha_test_gideon_d1` | Exact rational parity between `ELISHA_D1_COEF` and `GIDEON`'s `FD_D1_S1..S4` tables |
| `elisha_test_lattice_green` | 7-point lattice Green's function table + asymptotic expansion residual |
| `elisha_test_adam_parity_l0` | Bitwise L0 math parity against frozen reference routines |
| `elisha_test_spectral_solver_mpi` | Direct unit contracts on `elisha_spectral_solver_object` across slabs, extensions, and energies |
| `elisha_test_spectral_parity_mpi` | Bitwise multi-rank parity of `elisha_spectral_solver_object` against the frozen FFT reference |
| `elisha_test_adam_fft_oracle_mpi` | Extended multi-configuration FFT bitwise oracle sweep |
| `elisha_test_hierarchical_solver_mpi` | Unit contracts on `elisha_hierarchical_solver_object`, operator symmetry, and `vcycle_symmetry_defect` ($\le 10^{-12}$, $\sim 10^{-17}$ measured) |
| `elisha_test_stencil_mpi` | Bitwise equivalence between `ELISHA_OPERATOR_STENCIL` and `ELISHA_OPERATOR_CSR` |
| `elisha_test_hierarchical_parity_mpi` | Bitwise multi-rank parity of `elisha_hierarchical_solver_object` (`ELISHA_VCYCLE_ADAM`) against the frozen multigrid reference |
| `elisha_test_adam_mg_oracle_mpi` | Extended multi-configuration AMR multigrid bitwise oracle sweep |
| `elisha_test_solver_mpi` | Facade `elisha_solver_object` bitwise forwarding to spectral and hierarchical solvers, `diagnostics()`, `boundary_faces` |
| `elisha_test_facade_parity_mpi` | Bitwise parity of `elisha_solver_object` against the frozen facade reference |
| `elisha_sv_fft_mpi` | Internal physics driver: [SV-2](/verification/fft-poisson) (periodic) and [SV-6](/verification/isolated-solver) (isolated) |
| `elisha_sv_mg_mpi` | Internal physics driver: [SV-9, SV-12](/verification/multigrid-amr) (AMR) and [SV-13](/verification/james-step) (James step) |
| `elisha_sv_bc_mpi` | Internal physics driver: [Face kinds and wide $D(G)$](/verification/face-kinds) |
| `elisha_vv_amos_mpi` | External-oracle AMOS V&V driver: [AM1](/verification/amos/spectral-bcs) and [AM2](/verification/amos/amr-isolated) (16 checks, 5 CSVs) |

### OpenACC + cuFFT Device Suite (`src/tests/device/`, built in `tests-nvf-oac`)

| Program | GPU Contract Verified |
|---|---|
| `elisha_test_device_api_mpi` | Device-resident pointer API (`!$acc enter data`), host/device assembly modes, and cuFFT/OpenACC lifecycle |
| `elisha_test_device_parity_mpi` | 23 spectral and 2:1 AMR cases: bitwise parity against the frozen GPU reference + round-off parity against ELISHA's host solvers |
| `elisha_test_adam_device_oracle_mpi` | Extended multi-rank GPU-vs-CPU round-off calibration |
| `elisha_test_amos_device_mpi` | Full 16-check external-oracle AMOS V&V campaign executed on `elisha_spectral_solver_cufft_object` and `elisha_hierarchical_solver_oac_object` + head-to-head device-vs-host wide-$D(G)$ (`dg_order = 6`) parity |

## 3. Recorded Multi-Toolchain & GPU Gate Matrix

| Toolchain / Hardware | Mode(s) | Result | Key Invariant |
|---|---|---|---|
| `gfortran 16.2.0` + Open MPI 5.0.11 | `tests-gnu` (`np = 1, 2, 4`), `tests-gnu-debug`, `tests-gnu-serial`, `fpm test` | `25/25 passed` | `0` differing bits across `np = 1, 2, 4` slab transforms; clean `-fcheck=all` + IEEE traps |
| `nvfortran 26.9` + HPC-X MPI (CPU) | `tests-nvf` (`np = 2`), `tests-nvf-serial` | `25/25 passed` | Identical asymptotic orders and FCG iteration counts to GNU |
| `ifx 2026.2` + Intel MPI | `tests-intel` (`np = 2`), `tests-intel-argtemp` | `25/25 passed` | `check_argtemp.sh`: `0` library array-temporary sites |
| NVIDIA A30 (`cc80`, `medooza` job 1369211) | `tests-nvf-oac` (`np = 1, 2, 3`) | All `SV-*` host & `--device` legs passed | 13 spectral dumps within `8.93e-16` of host; 18 AMR FCG dumps within `6.42e-12` |
| NVIDIA GeForce RTX 4070 (`cc89`, WSL2) | `tests-nvf-oac` (`np = 1, 2`) | `29/29 passed` | `elisha_test_amos_device_mpi`: 17/17 checks, `|dev - host| phi = 3.47e-16`, `energy = 2.09e-16` |
