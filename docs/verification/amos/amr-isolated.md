# AM2 2:1 AMR, Free-Space Star & Roache GCI

| ID | Solver Paths | Drivers | Backends Verified | Figure |
|---|---|---|---|---|
| `AM2a`, `AM2b`, `AM2c` | `elisha_solver_object` (2:1 AMR hierarchical FCG, Hockney–Eastwood isolated, 2:1 AMR James step, PRISM wide-$D(G)$ `ELISHA_BC_FREE_GHOSTS`) | `elisha_vv_amos_mpi`, `elisha_test_amos_device_mpi` | CPU MPI & serial (`gfortran 16.2`, `nvfortran 26.9`, `ifx 2026.2`); GPU OpenACC + cuFFT (`RTX 4070`) | yes |

![AM2: 2:1 octree AMR inhomogeneous BCs, free-space Gaussian star convergence, and 4-grid Roache GCI uncertainty quantification](/verification/amos-amr-isolated.png)

*Left: convergence of 2:1-balanced octree AMR solves with inhomogeneous mixed boundary faces (`D`, `N`, `G`, `P`) alongside all three free-space Poisson paths (spectral Hockney–Eastwood, 2:1 AMR James screening-charge step, and 4th-order PRISM wide-$D(G)$ free-space ghosts). Right: 4-grid ($16^3 \to 128^3$, $r = 2$) non-tautological Roache $\mathrm{GCI}_{21}$ discretization uncertainty bounds for a rotated triaxial $C^5$ ellipsoid (no closed-form functional) and exact coverage verification ($\mathrm{GCI}_{21}/\lvert E_{\text{true}}\rvert \ge 1.24\times$) on a 3-D Gaussian star.*

## AM2a: 2:1-Balanced Octree AMR Inhomogeneous Mixed Face Kinds

### Setup

- **Oracle & cropped non-periodic domains:** `amos_mms_ns_periodic_primitive` ($\rho - 1$) and `amos_mms_mhd_gravity_potential` ($\phi_{\text{sg}}, \mathbf{g}_{\text{sg}} = -\nabla\phi_{\text{sg}}$) evaluated on sub-domains cropped strictly inside the periodic wavelength so that **every non-periodic boundary face carries nontrivial inhomogeneous values or normal derivatives**:
  1. `amr_cropped_DN_ND_GG`: $[0.08, 0.92]\times [0.12, 1.38]\times [0.16, 1.84]$ with `bc = [D/N, N/D, G/G]` (inhomogeneous face-Dirichlet, face-Neumann on both ends of axes $x$ and $y$, and ghost-centre Dirichlet along $z$);
  2. `amr_mixed_PP_DN_GG`: $[0, 1.0]\times [0.15, 1.35]\times [0.20, 1.80]$ with `bc = [P/P, D/N, G/G]` (periodic along $x$, inhomogeneous quarter-wave Dirichlet/Neumann along $y$, inhomogeneous ghost-Dirichlet along $z$).
- **2:1 AMR hierarchy & boundary feed:** Base levels $l_0 \in \{1, 2, 3\}$ with the low octant $[0, L/2]^3$ refined to $l_0 + 1$ (`15 -> 120 -> 960` leaves), placing 2:1 coarse-fine seams directly across the inhomogeneous domain boundary faces. Boundary data are queried solely through the public facade contract `solver%boundary_faces(kinds, dir, x, stat)` and populated analytically from `amos_mms_mhd_gravity_potential` without finite differences.

### Measured Results

<!--@include: ../_tables/amos-amr-bcs.md-->

## AM2b: 3-D Free-Space Gaussian Star Across All Three Unbounded Paths

### Setup

- **Analytical free-space truth:** Spherically symmetric unit-mass 3-D Gaussian cloud on $[-1.25, 1.25]^3$ ($\sigma = 0.18$, boundary density $< 3.4\times 10^{-11}\,\rho(0)$):
  $$\rho(r) = \frac{1}{(2\pi\sigma^2)^{3/2}}\,\exp\!\left(-\frac{r^2}{2\sigma^2}\right), \qquad \nabla^2\phi = 4\pi\rho, \qquad \phi_{\text{exact}}(r) = -\frac{\operatorname{erf}\!\bigl(r/(\sqrt{2}\sigma)\bigr)}{r},$$
  with exact integrated self-energy $\int_{\mathbb{R}^3} \rho\,\phi\,dV = -1/(\sqrt{\pi}\,\sigma)$ compared directly against `solve_packed(..., energy=e_num)`.
- **Three distinct free-space formulations:**
  1. **Spectral Hockney–Eastwood (`isolated=.true.`):** uniform $16^3, 32^3, 64^3$ lattices convolved with the exact 7-point lattice Green's function `elisha_lattice_green` on zero-padded 13-smooth arrays;
  2. **Hierarchical 2:1 AMR James screening-charge step (`isolated=.true.`):** base levels $l_0 = 2, 3$ (`120` and `960` leaves) with the central star box $[-0.625, 0.625]^3$ refined to $64^3$ and $128^3$ effective resolution while boundary leaves remain on the coarse lattice;
  3. **PRISM wide-$D(G)$ free-space ghost slabs (`ELISHA_BC_FREE_GHOSTS`, `dg_order = 4`):** uniform $16^3, 24^3, 32^3$ lattices solved via parity-sublattice preconditioned CG, cross-checking the $O(N\log N)$ Hockney–Eastwood continuum ghost convolution against `free_direct=.true.` ($9.57\times 10^{-16}$ relative difference).

### Measured Results

<!--@include: ../_tables/amos-isolated-gaussian.md-->

## AM2c: 4-Grid Roache GCI Solution Verification and Coverage Audit

### Setup

- **Non-tautological Solution Verification (no closed-form functional):** A smooth compactly supported $C^5$ triaxial ellipsoid density cloud constructed from `amos_levelset_ellipsoid` ($a = 0.82, b = 0.68, c = 0.56$, centre $(0.04, -0.03, 0.02)$) rotated in 3-D by `amos_em_frame_3d` ($\alpha_{\text{rot}} = 0.42, \beta_{\text{rot}} = 0.31$) with an asymmetric dipolar modulation $(1 + 0.25 x' - 0.15 y')$ on $[-1.35, 1.35]^3$. Because no closed-form potential or gravitational binding energy exists for an asymmetric rotated triaxial $C^5$ body, both the binding energy $W_h = \tfrac{1}{2}\sum_c \rho_c \phi_c V_c$ and the off-axis potential probe $\phi_h(\mathbf{x}_p)$ at $\mathbf{x}_p = (-0.675, 0.3375, -0.3375)$ are evaluated across **four** $r = 2$ grids ($16^3, 32^3, 64^3, 128^3$) to extract $\hat{p}_{\text{sol}}$, $\mathrm{GCI}_{21,\text{rel}}$ ($F_s = 1.25$), and the non-tautological ratio $R_{\text{asym}} = 2^{p_{32}-p_{21}}$.
- **Companion coverage audit:** On the same 4-grid ladder ($16^3 \to 128^3$), the isolated 3-D Gaussian star ($\sigma = 0.22$) verifies that Roache's $\mathrm{GCI}_{21}$ conservatively bounds the true $128^3$ discretization error ($\mathrm{GCI}_{21} / \lvert E_4\rvert = 1.24\times$ on $W$ and $1.28\times$ on $\phi(\mathbf{x}_p)$).

### Measured Results

<!--@include: ../_tables/amos-roache-gci.md-->
