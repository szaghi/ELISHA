# Methodology & Roache GCI

ELISHA separates its elliptic solver assessment into four orthogonal pillars following **ASME V&V 20-2009** and **Roache (1998)** so that external-oracle PDE accuracy, self-convergence uncertainty estimation, internal discrete-operator checks, and bitwise backend contracts are never conflated:

```mermaid
flowchart LR
  P1["Pillar 1: Executive Ledger\nObserved orders & GCI summary"] --> P2["Pillar 2: AMOS Oracles\nExternal 3-D PDE & Roache GCI"]
  P2 --> P3["Pillar 3: Internal Suite\nSV-2, SV-6, SV-9/12, SV-13, D(G)"]
  P3 --> P4["Pillar 4: Contracts & Regression\nLibrary purity, MPI bits, CPU=GPU"]
```

## 1. Code Verification (Reference Truth Known)

When an exact analytical or manufactured 3-D field $\phi_{\text{exact}}(\mathbf{x})$ is supplied by an independent external library ([AMOS](https://github.com/szaghi/AMOS)), ELISHA solves $\mathcal{L}_h \phi_h = \text{factor}\,f_h$ over a sequence of systematically refined 3-D block-structured meshes with spacing $h_k$ ($k = 1, \dots, M$, $r = h_{k-1}/h_k$) and measures both the volume-weighted $L_2$ and maximum $L_\infty$ norms:

$$E_{L_2}(h) = \left(\frac{\sum_c V_c\,\lvert\phi_h(\mathbf{x}_c) - \phi_{\text{exact}}(\mathbf{x}_c)\rvert^2}{\sum_c V_c\,\lvert\phi_{\text{exact}}(\mathbf{x}_c)\rvert^2}\right)^{1/2}, \qquad E_{L_\infty}(h) = \frac{\max_c \lvert\phi_h(\mathbf{x}_c) - \phi_{\text{exact}}(\mathbf{x}_c)\rvert}{\max_c \lvert\phi_{\text{exact}}(\mathbf{x}_c)\rvert}.$$

From the resolved asymptotic window (points satisfying $E(h_k) > 3\,U_{\text{floor}}$, where $U_{\text{floor}} = U_{\text{ref}} + U_{\text{ro}}$ accounts for oracle truncation and floating-point round-off), `docs/scripts/vv_metrics.py` reports:

1. **Ordinary least-squares observed order $\hat{p} \pm \sigma_p$:** log-log regression slope of $\ln E(h_k)$ against $\ln h_k$, with conservative uncertainty $\sigma_p = \max(\mathrm{SE}_{\mathrm{OLS}},\, \tfrac{1}{2}\lvert p_{M-1} - p_{M-2}\rvert)$ combining the regression standard error and half the spread of consecutive pair slopes.
2. **Asymptotic consistency ratio $R_{\text{asym}} = r_{\text{fine}}^{\,p_{M-2} - p_{M-1}}$:** approaches $1.000$ when successive mesh refinements sit inside the leading-order Taylor truncation regime.
3. **Independent discrete operator closure via GIDEON:** on uniform lattices, the solved potential $\phi_h$ (ghost layers included) is differentiated with [GIDEON](https://github.com/szaghi/GIDEON)'s centred finite-difference gradient $\mathbf{G}_p$, divergence $\mathbf{D}_p$, and curl $\nabla_h\times$ of matching order $p \in \{2, 4, 6, 8\}$, asserting both continuum convergence $-\mathbf{G}_p \phi_h \to \mathbf{g}_{\text{exact}}$ at order $p$ and discrete algebraic closure $\lVert \mathbf{D}_p(\mathbf{G}_p \phi_h) - \text{factor}\,(f_h - \bar{f}_h)\rVert_\infty \le 10^{-12}$.

## 2. Solution Verification (4-Grid Non-Tautological Roache $\mathrm{GCI}_{21}$)

For physical configurations whose exact functional $J_{\text{exact}}$ admits no closed-form expression—such as the self-gravitational binding energy $W = \tfrac{1}{2}\int \rho\phi\,dV$ and off-axis potential of a rotated triaxial $C^5$ ellipsoid ([AM2c](/verification/amos/amr-isolated#am2c-4-grid-roache-gci-solution-verification-and-coverage-audit))—discretization uncertainty must be estimated strictly from self-convergence across **four** systematically refined 3-D grids ($N_1 = 16^3$, $N_2 = 32^3$, $N_3 = 64^3$, $N_4 = 128^3$, constant refinement ratio $r = 2$).

> [!IMPORTANT]
> On only three grids, checking $\mathrm{GCI}_{21} / (r^{\hat{p}}\,\mathrm{GCI}_{32}) = 1$ with the same $\hat{p} = \ln\lvert\Delta_{32}/\Delta_{21}\rvert / \ln r$ is an algebraic identity ($\equiv 1$) that tests nothing. Four grids provide three differences—$\Delta_{43} = J_2 - J_1$, $\Delta_{32} = J_3 - J_2$, and $\Delta_{21} = J_4 - J_3$—and therefore two independent triplet orders:
> $$p_{32} = \frac{\ln(\lvert\Delta_{43}\rvert / \lvert\Delta_{32}\rvert)}{\ln r}, \qquad p_{21} = \frac{\ln(\lvert\Delta_{32}\rvert / \lvert\Delta_{21}\rvert)}{\ln r}.$$

From $(p_{32}, p_{21})$, ELISHA's harness reports:

- **Self-convergence order:** $\hat{p}_{\text{sol}} = \tfrac{1}{2}(p_{32} + p_{21}) \pm \lvert p_{21} - p_{32}\rvert / \sqrt{2}$;
- **Non-tautological asymptotic ratio:** $R_{\text{asym}} = r^{\,p_{32} - p_{21}} = (\lvert\Delta_{43}\rvert\,\lvert\Delta_{21}\rvert) / \lvert\Delta_{32}\rvert^2$, gated to lie near unity alongside strict sign monotonicity ($\Delta_{43}\Delta_{32} > 0$ and $\Delta_{32}\Delta_{21} > 0$);
- **Fine-grid Roache Grid Convergence Index ($F_s = 1.25$):**
  $$\mathrm{GCI}_{21} = \frac{F_s\,\lvert J_4 - J_3\rvert}{r^{p_{21}} - 1}, \qquad \mathrm{GCI}_{21,\text{rel}} = \frac{\mathrm{GCI}_{21}}{\lvert J_4\rvert}.$$
- **A posteriori exact coverage check:** on a companion 4-grid ($16^3 \to 128^3$) 3-D Gaussian star where $W_{\text{exact}} = -1/(2\sqrt{\pi}\sigma)$ and $\phi_{\text{exact}}(r) = -\operatorname{erf}(r/(\sqrt{2}\sigma))/r$ are known analytically, the suite asserts conservative epistemic coverage $\mathrm{GCI}_{21} / \lvert J_4 - J_{\text{exact}}\rvert \ge 1.0$.

## 3. Reproducing the V&V Campaign

Every table fragment in `docs/verification/_tables/amos-*.md` and every light/dark figure pair in `docs/public/verification/amos-*.png` is generated deterministically from CSV measurements emitted by `elisha_vv_amos_mpi`:

```bash
fobis fetch
bash scripts/run_vv.sh --np 2
```
