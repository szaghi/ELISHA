# AM1 Spectral Wide-D(G) & PEC-Cavity Coil

| ID | Solver Paths | Drivers | Backends Verified | Figure |
|---|---|---|---|---|
| `AM1a`, `AM1b` | `elisha_solver_object` (`ELISHA_PATH_AUTO`, `ELISHA_PATH_SPECTRAL`, 1-V-cycle `ELISHA_PATH_HIERARCHICAL`), `elisha_spectral_solver_object` | `elisha_vv_amos_mpi`, `elisha_test_amos_device_mpi` | CPU MPI & serial (`gfortran 16.2`, `nvfortran 26.9`, `ifx 2026.2`); GPU OpenACC + cuFFT (`RTX 4070`) | yes |

![AM1: 3-D periodic self-gravity wide-D(G) convergence up to 8th order and 3-D PEC-cavity magnetostatic coil recovery](/verification/amos-spectral-bcs.png)

*Left: 3-D anisotropic periodic self-gravity $L_2$ potential error across compact 7-point $L_h$ and PRISM's wide $D(G)$ ($p = 2, 4, 6, 8$) from $16^3$ to $64^3$, alongside the $O(10^{-14})$ discrete closure $\mathbf{D}_8(\mathbf{G}_8\phi)$ evaluated independently by GIDEON. Right: 3-D rectangular PEC-cavity compact-$C^5$ volumetric current coil ($\nabla^2\mathbf{A} = -\mu_0\mathbf{J}$ under mixed `N/N` and `D/D` faces), recovering both $\mathbf{A}$ and $\mathbf{B} = \nabla\times\mathbf{A}$ at 2nd and 4th order.*

## AM1a: 3-D Anisotropic Periodic Self-Gravity & Wide-$D(G)$ ($p = 0, 2, 4, 6, 8$)

### Setup

- **Oracle:** `amos_mms_ns_periodic_primitive` (3-D compressible density $\rho(\mathbf{x}, t)$ with nonzero mean $\bar{\rho} = 1$) paired with `amos_mms_mhd_gravity_potential` ($\phi_{\text{sg}}, \mathbf{g}_{\text{sg}} = -\nabla\phi_{\text{sg}}$) satisfying
  $$\nabla^2 \phi_{\text{sg}} = 4\pi G_*\,(\rho - \bar{\rho})$$
  on the anisotropic periodic box $[0, 1.0]\times [0, 1.5]\times [0, 2.0]$ at $t = 0.15$, $\text{amp} = 0.18$, $G_* = 0.85$.
- **Meshes & ghosts:** $2^3, 4^3, 8^3$ blocks of $8^3$ cells ($16^3, 32^3, 64^3$ cells) with `ngc = 8` ghost layers so that all 8 ghost planes filled by the distributed slab scatter are exercised directly by GIDEON's stencil composition $\mathbf{D}_p(\mathbf{G}_p\phi_h)$ without extra halo exchanges.
- **Assertions:**
  1. Continuum potential order $\hat{p}_\phi$ and GIDEON gravitational-acceleration order $\hat{p}_{\mathbf{g}}$ ($-\mathbf{G}_p\phi_h \to \mathbf{g}_{\text{sg}}$) match the formal design orders $p \in \{2, 2, 4, 6, 8\}$;
  2. Discrete algebraic closure $\lVert \mathbf{D}_p(\mathbf{G}_p\phi_h) - 4\pi G_*(\rho - 1)\rVert_\infty / \lVert 4\pi G_*(\rho - 1)\rVert_\infty \le 10^{-11}$ (measured $\le 1.23\times 10^{-13}$);
  3. Multi-rank distributed slab transform array (`global_potential` at `np = 2, 4`) matches rank 0 solving alone (`MPI_COMM_SELF`) bit for bit (`0` differing bits across every operator order).

### Measured Results

<!--@include: ../_tables/amos-spectral-dg.md-->

## AM1b: 3-D PEC-Cavity Magnetostatic Coil Across Mixed Face Kinds

### Setup

- **Oracle:** `amos_em_pec_cavity_coil_abj` (`AMOS_CAVITY_COIL_COMPACT_C5`) on the anisotropic 3-D perfectly conducting cavity $[0, 1.0]\times [0, 1.2]\times [0, 1.4]$ with an off-centre compactly supported $C^5$ cosine-bell current ring ($\Delta\mathbf{x}_0 = (0.06, -0.05, 0.04)$, half-widths $(0.36 L_x, 0.36 L_y, 0.38 L_z)$, $\mu_0 = 1.25$).
- **Mixed homogeneous face BCs:** The exact modal Green's vector potential $\mathbf{A} = (A_x, A_y, 0)$ satisfies $\nabla^2 \mathbf{A} = -\mu_0 \mathbf{J}$ with distinct homogeneous reflection rules per component:
  - $A_x$: `bc = [N/N, D/D, D/D]` ($\partial_x A_x = 0$ on $x \in \{0, L_x\}$, $A_x = 0$ on $y$ and $z$ PEC walls);
  - $A_y$: `bc = [D/D, N/N, D/D]` ($A_y = 0$ on $x$ and $z$ PEC walls, $\partial_y A_y = 0$ on $y \in \{0, L_y\}$).
- **Meshes & cross-checks:** $16^3, 24^3, 32^3$ cells ($2^3, 3^3, 4^3$ blocks of $8^3$ cells, `ngc = 4`) solved with `dg_order = 0` (compact 7-pt) and `dg_order = 4` (wide $D(G)$). Magnetic flux density $\mathbf{B}_h = \nabla_h \times \mathbf{A}_h$ is reconstructed from the returned interior and ghost cells via `gideon_fd_curl_c2` and `gideon_fd_curl_c4`. On `dg_order = 0`, `ELISHA_PATH_HIERARCHICAL` is also run on the same mixed-BC meshes to verify 1-V-cycle uniform-grid equivalence with the spectral extension solver.

### Measured Results

<!--@include: ../_tables/amos-pec-coil.md-->
