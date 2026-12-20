# AMOS External-Oracle Suite

ELISHA is a pure elliptic solver library (`src/lib/` depends on `PENF` alone; `libelisha.a` and `libelisha_serial.a` export zero `AMOS` or `GIDEON` symbols). In test and V&V builds (`fobos` `tests-*` and `fpm test`), ELISHA is cross-verified against two independent external libraries sharing zero source code with its FFT or multigrid implementations:

- **[AMOS](https://github.com/szaghi/AMOS)** (*Analytical, Manufactured and Orthogonal Solutions*): supplies 3-D periodic self-gravitating compressible Navier–Stokes / MHD potentials and accelerations (`amos_mms_ns_periodic_primitive`, `amos_mms_mhd_gravity_potential`), 3-D rectangular PEC-cavity compact-$C^5$ magnetostatic coils (`amos_em_pec_cavity_coil_abj`), and 3-D rotated ellipsoid geometry (`amos_levelset_ellipsoid`, `amos_em_frame_3d`);
- **[GIDEON](https://github.com/szaghi/GIDEON)**: supplies independent centred finite-difference gradient, divergence, and curl stencils (`gideon_fd_gradient_c2..c8`, `gideon_fd_divergence_c2..c8`, `gideon_fd_curl_c2..c4`) to verify derived gravitational accelerations $\mathbf{g} = -\nabla\phi$, magnetic flux densities $\mathbf{B} = \nabla\times\mathbf{A}$, and PRISM wide-$D(G)$ discrete operator closure.

## Campaign Matrix

| ID | Campaign | Solvers & Paths Exercised | Oracles & Operators | Page |
|---|---|---|---|---|
| **AM1a** | 3-D anisotropic periodic self-gravity & wide-$D(G)$ ($p = 0, 2, 4, 6, 8$) | `elisha_solver_object` (`ELISHA_PATH_AUTO` $\to$ spectral), `elisha_spectral_solver_object` (`global_potential` rank invariance) | `amos_mms_ns_periodic_primitive`, `amos_mms_mhd_gravity_potential`, `gideon_fd_gradient_c2..c8`, `gideon_fd_divergence_c2..c8` | [AM1 Spectral D(G) & PEC coil](/verification/amos/spectral-bcs) |
| **AM1b** | 3-D PEC-cavity volumetric coil across mixed `N/N` & `D/D` faces ($p = 0, 4$) | `elisha_solver_object` (`ELISHA_PATH_SPECTRAL` & 1-V-cycle `ELISHA_PATH_HIERARCHICAL`) | `amos_em_pec_cavity_coil_abj` (`AMOS_CAVITY_COIL_COMPACT_C5`), `gideon_fd_curl_c2..c4` | [AM1 Spectral D(G) & PEC coil](/verification/amos/spectral-bcs#am1b-3-d-pec-cavity-magnetostatic-coil-across-mixed-face-kinds) |
| **AM2a** | 2:1-balanced octree AMR inhomogeneous mixed BCs (`D`, `N`, `G`, `P`) | `elisha_solver_object` (`ELISHA_PATH_AUTO` $\to$ hierarchical, `boundary_faces`), `elisha_hierarchical_solver_object` (`symmetry_defect`) | `amos_mms_mhd_gravity_potential` ($\phi_{\text{sg}}$ on `D`/`G`, $-\partial_n\phi_{\text{sg}}$ on `N`) | [AM2 2:1 AMR, free space & GCI](/verification/amos/amr-isolated) |
| **AM2b** | 3-D free-space Gaussian star across all 3 unbounded algorithms | Spectral Hockney–Eastwood (`isolated=.true.`), 2:1 AMR James step (`isolated=.true.`), PRISM wide-$D(G)$ `ELISHA_BC_FREE_GHOSTS` (FFT vs `free_direct`) | Exact 3-D Gaussian potential $-\operatorname{erf}(r/(\sqrt{2}\sigma))/r$ & self-energy $-1/(\sqrt{\pi}\sigma)$ | [AM2 2:1 AMR, free space & GCI](/verification/amos/amr-isolated#am2b-3-d-free-space-gaussian-star-across-all-three-unbounded-paths) |
| **AM2c** | 4-grid ($16^3 \to 128^3$) non-tautological Roache $\mathrm{GCI}_{21}$ & coverage | Spectral Hockney–Eastwood free-space solver ($r = 2$, 4 levels) | `amos_levelset_ellipsoid` + `amos_em_frame_3d` (unknown closed form) & 3-D Gaussian star (exact coverage) | [AM2 2:1 AMR, free space & GCI](/verification/amos/amr-isolated#am2c-4-grid-roache-gci-solution-verification-and-coverage-audit) |

## Drivers & Multi-Backend Execution

| Program | Mode / Backend | What It Runs |
|---|---|---|
| [`src/tests/elisha_vv_amos_mpi.F90`](https://github.com/szaghi/ELISHA/blob/main/src/tests/elisha_vv_amos_mpi.F90) | Host MPI (`tests-gnu`, `tests-nvf`, `tests-intel`), serial (`tests-*-serial`, `fpm test`), and GPU (`tests-nvf-oac` with `--device`) | All 16 checks across `AM1a`–`AM2c`; writes 5 CSV artifacts when `ELISHA_VV_DIR` (or `--vv-dir`) is set |
| [`src/tests/device/elisha_test_amos_device_mpi.F90`](https://github.com/szaghi/ELISHA/blob/main/src/tests/device/elisha_test_amos_device_mpi.F90) | NVIDIA GPU OpenACC + cuFFT (`tests-nvf-oac`) | Runs all 16 `AMOS` checks directly on `elisha_spectral_solver_cufft_object` and `elisha_hierarchical_solver_oac_object` plus head-to-head device-vs-host parity (`3.47e-16` potential, `2.09e-16` energy on GeForce RTX 4070) |

```bash
# Host MPI run + CSV/table/figure regeneration
fobis build --mode tests-gnu
bash scripts/run_vv.sh --np 2

# Serial build (no MPI)
fobis build --mode tests-gnu-serial && ./exe/elisha_vv_amos_mpi

# OpenACC + cuFFT GPU build (cc89: RTX 4070; cc80: A30)
fobis build --mode tests-nvf-oac --varset cc89
mpirun -np 2 ./exe-oac/elisha_test_amos_device_mpi
mpirun -np 2 ./exe-oac/elisha_vv_amos_mpi --device
```
