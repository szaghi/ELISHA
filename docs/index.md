---
layout: home

hero:
  name: ELISHA
  text: FFT and AMR multigrid Poisson solvers, two solvers behind one facade, on every rank and GPU
  tagline: "Elliptic Laplacian Inversion, Spectral and Hierarchical Algorithms: Poisson's equation on block-structured meshes, for HPC in modern Fortran: a direct FFT solver on uniform lattices that returns the discrete solution to round-off, and multigrid-preconditioned conjugate gradients on 2:1 AMR octrees. Elisha asked Elijah for a double portion of his spirit (2 Kings 2:9); ELISHA has two solvers."
  image:
    light: /logo.svg
    dark: /logo-dark.svg
    alt: ELISHA (Elliptic Laplacian Inversion, Spectral and Hierarchical Algorithms), two embers in a hearth
  actions:
    - theme: brand
      text: Quick start
      link: /guide/quickstart
    - theme: alt
      text: Tutorial
      link: /tutorial/
    - theme: alt
      text: Cookbook
      link: /cookbook/
    - theme: alt
      text: Reference
      link: /reference/
    - theme: alt
      text: API
      link: /api/
    - theme: alt
      text: V&V
      link: /verification/
    - theme: alt
      text: View on GitHub
      link: https://github.com/szaghi/ELISHA

features:
  - icon:
      light: /icons/light/fft-spectral.svg
      dark: /icons/dark/fft-spectral.svg
      width: 44
      height: 44
    title: Spectral, to round-off
    details: A direct FFT solver on uniform block lattices. It divides by the eigenvalues of the discrete Laplacian, not the continuum's, so the residual of what it returns is round-off; periodic, Dirichlet and Neumann faces by odd and even extensions, and PRISM's wide operator.
    link: /tutorial/01-box
    linkText: A periodic box
  - icon:
      light: /icons/light/amr-multigrid.svg
      dark: /icons/dark/amr-multigrid.svg
      width: 44
      height: 44
    title: Hierarchical, on 2:1 octrees
    details: Flexible conjugate gradients preconditioned by a multigrid V-cycle on 2:1-balanced octrees of blocks, the FFT solver at its root. The V-cycle is symmetric at the 2:1 seams; it converges where the reference implementation's non-symmetric one stalled, in 24 to 30% less time.
    link: /tutorial/04-amr
    linkText: Refine where it matters
  - icon:
      light: /icons/light/isolated.svg
      dark: /icons/dark/isolated.svg
      width: 44
      height: 44
    title: Stars in empty space
    details: Isolated boundaries, the potential going to zero at infinity. Hockney and Eastwood with the lattice Green's function on the spectral path, the James step on the hierarchical one; both paths agree to 1e-10 and match the analytic potential of a Gaussian star.
    link: /tutorial/03-isolated
    linkText: A star in empty space
  - icon:
      light: /icons/light/dirichlet-neumann.svg
      dark: /icons/dark/dirichlet-neumann.svg
      width: 44
      height: 44
    title: Refuses politely
    details: Six face kinds and inhomogeneous boundary values. A mesh that is not 2:1, faces that do not pair, a solve that does not converge come back as one of 36 named status codes with a message; the library never stops your program.
    link: /cookbook/faces
    linkText: Which faces go together
  - icon:
      light: /icons/light/gpu.svg
      dark: /icons/dark/gpu.svg
      width: 44
      height: 44
    title: Many ranks, many GPUs
    details: Any MPI communicator, or none (the serial build). FFTW on the host, cuFFT and OpenACC on NVIDIA GPUs, with the arrays on the device if you like. On an A30 the multigrid takes 17 to 37% less time than the reference GPU kernels, and solves a 3.9 M-cell AMR problem in half the time of 64 CPU cores.
    link: /tutorial/09-gpu
    linkText: On the GPU
  - icon:
      light: /icons/light/round-off.svg
      dark: /icons/dark/round-off.svg
      width: 44
      height: 44
    title: Verification you can rerun
    details: External 3-D analytical and manufactured AMOS oracles up to 8th-order wide D(G), 4-grid Roache GCI uncertainty quantification, bitwise parity against a frozen reference implementation on 1 to 4 ranks with gfortran, nvfortran and ifx, and cuFFT/OpenACC parity on NVIDIA A30 and RTX 4070 GPUs.
    link: /verification/
    linkText: V&V Ledger
---

<script setup>
import { withBase } from 'vitepress'
import { VPTeamMembers } from 'vitepress/theme-without-fonts'

const authors = [
  {
    avatar: 'https://github.com/szaghi.png',
    name: 'Stefano Zaghi',
    title: 'Chief Yak Shaver & Serial Library Resurrector',
    desc: "Wanted two solvers behind one facade, then made them agree to 1e-10 in free space so that the facade's choice would not matter.",
    links: [{ icon: 'github', link: 'https://github.com/szaghi' }],
  },
  {
    avatar: withBase('/avatars/claude.svg'),
    name: 'Claude',
    org: 'Anthropic',
    orgLink: 'https://claude.ai',
    title: 'Omniscient Code Oracle & Tireless Rubber Duck',
    desc: "AI pair programmer; fills the ghost layers so humans don't have to, found the V-cycle that was not symmetric, and has mentioned it ever since.",
  },
]
</script>

<div class="elisha-home">

## Quick start

<p class="elisha-lead">Build the library and run its tests, or pull ELISHA into your own project.</p>

::: code-group

```bash [Build and test]
git clone https://github.com/szaghi/ELISHA && cd ELISHA
fobis fetch                                               # PENF (plus GIDEON and AMOS, for the tests)
fobis build --mode static-gnu                             # lib/gnu/static/libelisha.a, MPI
fobis build --mode tests-gnu && bash scripts/run_tests.sh # the test programs, MPI ones on 2 ranks
```

```bash [One-line installer]
# the serial library, under ~/.local
curl -fsSL https://github.com/szaghi/ELISHA/releases/latest/download/install.sh | bash
```

```ini [FoBiS dependency]
# fobos of your project; then: fobis fetch && fobis build
[dependencies]
deps_dir = src/third_party
PENF     = https://github.com/szaghi/PENF :: branch=master   # ELISHA's own dependency: fobis fetch is not transitive
ELISHA   = https://github.com/szaghi/ELISHA :: branch=main
```

```toml [fpm dependency]
# fpm.toml of your project (the serial build: no MPI)
[dependencies]
ELISHA = { git = "https://github.com/szaghi/ELISHA", branch = "main" }
```

:::

<p class="elisha-lead">Describe your blocks, give the solver your communicator, solve. The path (spectral or
hierarchical) is chosen for the mesh:</p>

```fortran
use elisha
type(elisha_comm_object)   :: comm
type(elisha_mesh_object)   :: mesh
type(elisha_solver_object) :: solver

call comm%init(MPI_COMM_WORLD, stat, errmsg)                 ! ELISHA works on its own duplicate
call mesh%init(nijk, ngc, nblk0, dx0, emin, periodic, null, coords, stat, errmsg) ! this rank's blocks
call solver%setup(mesh, comm, stat, errmsg)                  ! one level: spectral; 2:1 AMR: hierarchical
call solver%solve_packed(mesh, f, factor, phi, stat, errmsg) ! L_h phi = factor (f - mean f), ghosts filled
```

<p class="elisha-lead">The <a href="./tutorial/">tutorial</a> goes from one periodic box to two embers orbiting on an
adaptive mesh and onto the GPU; the <a href="./cookbook/">cookbook</a> has short recipes for specific tasks; the
<a href="./reference/">reference</a> lists every argument, kind and status code.</p>

## Gallery

<p class="elisha-lead">Every figure is drawn from a run of ELISHA's own tutorial programs; each opens its chapter.</p>

<div class="elisha-casts">
<figure class="elisha-cast" style="--ar: 1.0">
<video class="light-only" autoplay loop muted playsinline poster="/tutorial/casts/t08-embers-light.png" aria-label="Two embers orbiting in free space on an adaptive mesh"><source src="/tutorial/casts/t08-embers-light.webm" type="video/webm"><source src="/tutorial/casts/t08-embers-light.mp4" type="video/mp4"></video>
<video class="dark-only" autoplay loop muted playsinline poster="/tutorial/casts/t08-embers-dark.png" aria-label="Two embers orbiting in free space on an adaptive mesh"><source src="/tutorial/casts/t08-embers-dark.webm" type="video/webm"><source src="/tutorial/casts/t08-embers-dark.mp4" type="video/mp4"></video>
<figcaption><a href="./tutorial/08-embers">Two embers in free space: the mesh refined around them at every step, one
isolated hierarchical solve per frame, the rings of the potential taking both in at the waist.</a></figcaption>
</figure>
<figure class="elisha-cast" style="--ar: 1.67">
<video class="light-only" autoplay loop muted playsinline poster="/tutorial/casts/t06-iterates-light.png" aria-label="The error of the FCG iterates of both V-cycles"><source src="/tutorial/casts/t06-iterates-light.webm" type="video/webm"><source src="/tutorial/casts/t06-iterates-light.mp4" type="video/mp4"></video>
<video class="dark-only" autoplay loop muted playsinline poster="/tutorial/casts/t06-iterates-dark.png" aria-label="The error of the FCG iterates of both V-cycles"><source src="/tutorial/casts/t06-iterates-dark.webm" type="video/webm"><source src="/tutorial/casts/t06-iterates-dark.mp4" type="video/mp4"></video>
<figcaption><a href="./tutorial/06-iterations">The error of each FCG iterate on an AMR mesh, log scale: the symmetric
V-cycle (left) reaches the tolerance in 12 iterations, the non-symmetric one (right) in 19.</a></figcaption>
</figure>
</div>

<div class="elisha-gallery">

[![A periodic box](/tutorial/t01-box.png)<strong>A periodic box</strong><span>the residual at round-off, the error second order</span>](/tutorial/01-box)

[![A star in empty space](/tutorial/t03-isolated.png)<strong>A star in empty space</strong><span>free space on both paths, against a lattice of images</span>](/tutorial/03-isolated)

[![Refine where it matters](/tutorial/t04-amr.png)<strong>Refine where it matters</strong><span>three levels, a quarter of the coarse error with 4% of the fine cells</span>](/tutorial/04-amr)

[![Faces](/tutorial/t02-faces.png)<strong>Faces</strong><span>what each kind writes into the ghost cell</span>](/tutorial/02-faces)

</div>

## Authors

</div>

<VPTeamMembers size="medium" :members="authors" />

<div class="elisha-home">

## License

<p class="elisha-lead">ELISHA is available under your choice of license.</p>

| License | SPDX | File |
|---|---|---|
| GNU General Public License v3 | `GPL-3.0-or-later` | [LICENSE.gpl3.md](https://github.com/szaghi/ELISHA/blob/main/LICENSE.gpl3.md) |
| BSD 2-Clause | `BSD-2-Clause` | [LICENSE.bsd-2.md](https://github.com/szaghi/ELISHA/blob/main/LICENSE.bsd-2.md) |
| BSD 3-Clause | `BSD-3-Clause` | [LICENSE.bsd-3.md](https://github.com/szaghi/ELISHA/blob/main/LICENSE.bsd-3.md) |
| MIT | `MIT` | [LICENSE.mit.md](https://github.com/szaghi/ELISHA/blob/main/LICENSE.mit.md) |

<p class="elisha-lead">© <a href="https://github.com/szaghi">Stefano Zaghi</a></p>

</div>
